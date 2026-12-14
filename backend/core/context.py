"""AppContext —— 音频运行时生命周期编排（规格 FR-01 / §10）。

/start 校验三路设备（虚拟声卡缺失 → 明确 400，规格 §11），
按序启动：播放流 → T2/T3 线程 → 采集流；
/stop 逆序释放，幂等。全局唯一实例，线程锁防并发启动。
"""
from __future__ import annotations

import logging
import queue
import threading

from backend.audio import devices
from backend.audio.io import DuplexInput, OutputSink
from backend.config import (
    BLOCK,
    DRY_HISTORY_BLOCKS,
    DSP_ESTIMATE_MS,
    IN_Q_DEPTH,
    OUT_Q_DEPTH,
)
from backend.core.dispatcher import OutputDispatcher
from backend.core.engine import Engine, Stats
from backend.dsp.chain import DSPChain
from backend.dsp.dry_history import DryHistory
from backend.dsp.params import ParamBroker

log = logging.getLogger(__name__)


class AppContext:
    """进程级运行时：Web 线程(T4) 通过它启停音频栈与读写参数。"""

    def __init__(self) -> None:
        self.broker = ParamBroker()
        self.stats = Stats()
        self.running = False
        self._lock = threading.Lock()
        self._runtime: dict | None = None

    # ---------- 启动 ----------

    def start(self, input_device: int, voip_device: int, monitor_device: int) -> float:
        """启动四线程音频栈，返回预估端到端延迟 ms。非法配置抛 ValueError。"""
        with self._lock:
            if self.running:
                raise RuntimeError("Audio stack is already running; please POST /api/stop first")
            if not devices.list_devices().get("available"):
                raise ValueError(
                    "Audio subsystem unavailable, cannot start; " + devices.install_hint()
                )
            # 设备校验（虚拟声卡未安装/索引非法 → 明确 400 而非 500）
            devices.validate_device(input_device, "input")
            devices.validate_device(voip_device, "output")
            devices.validate_device(monitor_device, "output")

            in_q: queue.Queue = queue.Queue(maxsize=IN_Q_DEPTH)
            out_q: queue.Queue = queue.Queue(maxsize=OUT_Q_DEPTH)
            dry_hist = DryHistory(maxlen=DRY_HISTORY_BLOCKS)
            chain = DSPChain()
            stats = self.stats
            broker = self.broker

            engine = Engine(in_q, out_q, broker, stats, dry_hist, chain)
            dispatcher = OutputDispatcher(out_q, broker, stats, dry_hist, sink := OutputSink())
            duplex = DuplexInput(input_device, in_q, stats)

            try:
                out_lat = sink.start(voip_device, monitor_device)  # 先开播放
                engine.start()
                dispatcher.start()
                duplex.start()  # 最后开采集，保证引擎就位后再进数据
            except Exception as exc:
                self._teardown(duplex, sink, engine, dispatcher)
                # 设备不支持 48k/独占被占等 → 明确 400
                raise ValueError(f"Audio stream failed to start: {exc}") from exc

            self._runtime = {
                "in_q": in_q,
                "out_q": out_q,
                "dry_hist": dry_hist,
                "chain": chain,
                "engine": engine,
                "dispatcher": dispatcher,
                "duplex": duplex,
                "sink": sink,
            }
            self.running = True

            # 端到端延迟预算（规格 §9）：采集缓冲 + 队列排队 + DSP 流水线 + 播放缓冲
            latency_ms = round(
                duplex.latency * 1000.0          # 采集缓冲（≤15ms）
                + (IN_Q_DEPTH and 10.0)          # 稳态 1 块排队 ≈10ms
                + DSP_ESTIMATE_MS                # WSOLA+STFT 算法流水线
                + 0.3                            # 调度复制含限幅
                + max(out_lat) * 1000.0          # 播放缓冲（≤15ms）
                + BLOCK / 48000.0 * 1000.0,      # 采集块本身 10ms
                1,
            )
            log.info("音频栈启动完成：in=%s voip=%s monitor=%s 估计延迟=%.1fms",
                     input_device, voip_device, monitor_device, latency_ms)
            return latency_ms

    # ---------- 停止 ----------

    def stop(self) -> None:
        with self._lock:
            if not self.running or not self._runtime:
                return
            rt = self._runtime
            self._teardown(
                rt["duplex"], rt["sink"], rt["engine"], rt["dispatcher"]
            )
            # 清空残留队列
            for q in (rt["in_q"], rt["out_q"]):
                try:
                    while True:
                        q.get_nowait()
                except queue.Empty:
                    pass
            rt["dry_hist"].clear()
            self._runtime = None
            self.running = False
            self.stats.clip = False
            log.info("音频栈已停止")

    @staticmethod
    def _teardown(duplex, sink, engine, dispatcher) -> None:
        for closer in (duplex.stop, sink.stop, engine.stop, dispatcher.stop):
            try:
                closer()
            except Exception:  # noqa: BLE001
                log.warning("停止阶段异常", exc_info=True)
        for t in (engine, dispatcher):
            try:
                t.join(timeout=1.0)
            except Exception:  # noqa: BLE001
                pass

    # ---------- 遥测 ----------

    def telemetry_snapshot(self) -> dict:
        snap = self.stats.snapshot()
        snap["running"] = self.running
        return snap
