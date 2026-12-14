"""音频 IO（规格 T1 / FR-02 / FR-05）。

DuplexInput —— 仅采集（规格：io.py 只实现采集，输出不在此回调）：
    PortAudio 回调线程（T1）只做 copy + 入队，绝对禁止 DSP/阻塞 IO；
    in_q 满时"丢旧保新"并累加 xruns（NFR-05）。
    内置样本拼装缓冲：兼容个别 Host API 回调帧数 ≠ 480 的情况。

OutputSink —— 双路播放扇出（FR-05/07）：
    VoIP / Monitor 各一条 OutputStream，各挂一个 SPSC 无锁环形缓冲
    （T3 dispatcher 写 → PortAudio 播放回调读）。
    下溢（underrun）输出静音并计数，绝不抛异常崩溃。
"""
from __future__ import annotations

import logging
import threading

import numpy as np

from backend.config import BLOCK, CHANNELS, FS, LATENCY_HINT, SAMPLE_DTYPE

log = logging.getLogger(__name__)

_RING_CAP = 1 << 13  # 8192 样本 ≈ 170ms，抗调度抖动


class SPSCRing:
    """单生产者/单消费者无锁环形缓冲。

    CPython GIL 保证 head/tail 单赋值原子；读写顺序遵循
    "先写数据、后推 tail / 先读 tail、后取数据" 的发布语义。
    """

    __slots__ = ("data", "cap", "head", "tail", "overwrites", "underruns", "name")

    def __init__(self, name: str, cap: int = _RING_CAP) -> None:
        self.data = np.zeros(cap, dtype=np.float32)
        self.cap = cap
        self.head = 0  # 写位置（绝对样本计数）
        self.tail = 0  # 读位置（绝对样本计数）
        self.overwrites = 0
        self.underruns = 0
        self.name = name

    def write(self, blk: np.ndarray) -> None:
        n = blk.size
        used = self.head - self.tail
        if self.cap - used < n:
            # 满：丢旧保新（NFR-05），读指针前移腾出空间
            drop = n - (self.cap - used)
            self.tail += drop
            self.overwrites += 1
        pos = self.head % self.cap
        end = pos + n
        if end <= self.cap:
            self.data[pos:end] = blk
        else:
            f = self.cap - pos
            self.data[pos:] = blk[:f]
            self.data[: end - self.cap] = blk[f:]
        self.head += n

    def read_into(self, out: np.ndarray) -> None:
        """播放回调专用：填满 out；数据不足时补零并计 underrun。"""
        n = out.size
        avail = self.head - self.tail
        if avail <= 0:
            out[:] = 0.0
            self.underruns += 1
            return
        take = min(n, avail)
        pos = self.tail % self.cap
        end = pos + take
        if end <= self.cap:
            out[:take] = self.data[pos:end]
        else:
            f = self.cap - pos
            out[:f] = self.data[pos:]
            out[f:take] = self.data[: end - self.cap]
        if take < n:
            out[take:] = 0.0
            self.underruns += 1
        self.tail += take


class DuplexInput:
    """T1 采集流：仅把麦克风块 copy() 入队。"""

    def __init__(self, device: int, in_q, stats) -> None:
        self.device = device
        self.in_q = in_q
        self.stats = stats
        self._stream = None
        self._assemble = np.zeros(BLOCK, dtype=np.float32)  # 拼装缓冲（预分配）
        self._n = 0

    def _callback(self, indata, frames, time_info, status) -> None:  # noqa: ANN001
        if status:
            self.stats.xruns_in += 1  # PortAudio 输入溢出等状态标志
        src = 0
        while src < frames:
            k = min(frames - src, BLOCK - self._n)
            self._assemble[self._n : self._n + k] = indata[src : src + k, 0]
            self._n += k
            src += k
            if self._n == BLOCK:
                blk = self._assemble.copy()  # T1 唯一职责：copy + 入队
                self._n = 0
                try:
                    self.in_q.put_nowait(blk)
                except Exception:
                    # 队列满：丢旧保新（NFR-05）
                    try:
                        self.in_q.get_nowait()
                        self.in_q.put_nowait(blk)
                        self.stats.xruns_in += 1
                    except Exception:
                        pass

    def start(self) -> None:
        import sounddevice as sd  # noqa: PLC0415

        self._stream = sd.InputStream(
            samplerate=FS,
            blocksize=BLOCK,
            device=self.device,
            channels=CHANNELS,
            dtype=SAMPLE_DTYPE,
            latency=LATENCY_HINT,
            callback=self._callback,
        )
        self._stream.start()
        log.info("采集流已启动：device=%s fs=%s block=%s", self.device, FS, BLOCK)

    @property
    def latency(self) -> float:
        try:
            return float(self._stream.latency) if self._stream else 0.015
        except Exception:
            return 0.015

    def stop(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:  # noqa: BLE001
                log.warning("采集流关闭异常", exc_info=True)
            self._stream = None
            log.info("采集流已停止")


class OutputSink:
    """T3 写入的双路播放器：VoIP（虚拟声卡）+ Monitor（物理耳机）。"""

    def __init__(self) -> None:
        self.voip = SPSCRing("voip")
        self.monitor = SPSCRing("monitor")
        self._streams: list = []

    def _make_cb(self, ring: SPSCRing):
        def cb(outdata, frames, time_info, status) -> None:  # noqa: ANN001
            ring.read_into(outdata[:, 0])

        return cb

    def start(self, voip_device: int, monitor_device: int) -> tuple[float, float]:
        import sounddevice as sd  # noqa: PLC0415

        for dev, ring in ((voip_device, self.voip), (monitor_device, self.monitor)):
            stream = sd.OutputStream(
                samplerate=FS,
                blocksize=BLOCK,
                device=dev,
                channels=CHANNELS,
                dtype=SAMPLE_DTYPE,
                latency=LATENCY_HINT,
                callback=self._make_cb(ring),
            )
            stream.start()
            self._streams.append(stream)
            log.info("播放流已启动：%s → device=%s", ring.name, dev)
        return self.voip_latency, self.monitor_latency

    @property
    def voip_latency(self) -> float:
        try:
            return float(self._streams[0].latency) if self._streams else 0.015
        except Exception:
            return 0.015

    @property
    def monitor_latency(self) -> float:
        try:
            return float(self._streams[1].latency) if len(self._streams) > 1 else 0.015
        except Exception:
            return 0.015

    def stop(self) -> None:
        for s in self._streams:
            try:
                s.stop()
                s.close()
            except Exception:  # noqa: BLE001
                log.warning("播放流关闭异常", exc_info=True)
        self._streams.clear()
        log.info("播放流已全部停止")
