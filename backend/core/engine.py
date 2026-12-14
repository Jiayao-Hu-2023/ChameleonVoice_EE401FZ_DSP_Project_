"""T2 —— DSP 引擎线程（规格 4.1）。

死循环：in_q.get() → ParamBroker 快照 → DSPChain.process()
  ① 湿声 y → out_q（满则丢旧保新，xruns_out++）
  ② 原始干声 x → DryHistory
禁止直接操作物理设备。异常时输出静音块并记录日志，绝不崩溃。

Stats 为跨线程共享遥测对象：CPython GIL 保证单字段赋值原子，
T4（Web 线程）只读快照，无需加锁。
"""
from __future__ import annotations

import logging
import queue
import threading
import time

import numpy as np

from backend.config import BLOCK

log = logging.getLogger(__name__)


class Stats:
    """实时遥测聚合（T2/T3 写，T4 读）。"""

    __slots__ = (
        "rms",
        "out_rms",
        "f0",
        "voiced",
        "rtf",
        "beta",
        "clip",
        "xruns_in",
        "xruns_out",
        "overwrites",
        "underruns",
    )

    def __init__(self) -> None:
        self.rms = 0.0
        self.out_rms = 0.0
        self.f0 = 0.0
        self.voiced = False
        self.rtf = 0.0
        self.beta = 1.0
        self.clip = False
        self.xruns_in = 0    # T1 采集侧丢块
        self.xruns_out = 0   # T2 out_q 丢块
        self.overwrites = 0  # 播放环缓冲覆写
        self.underruns = 0   # 播放环缓冲下溢

    @property
    def xruns(self) -> int:
        """规格 §7 契约的 xruns：所有丢块/下溢/覆写总和。"""
        return self.xruns_in + self.xruns_out + self.overwrites + self.underruns

    def snapshot(self) -> dict:
        return {
            "rms": round(self.rms, 5),
            "out_rms": round(self.out_rms, 5),
            "f0": round(self.f0, 1),
            "voiced": bool(self.voiced),
            "rtf": round(self.rtf, 4),
            "beta": round(self.beta, 4),
            "clip": bool(self.clip),
            "xruns": int(self.xruns),
        }


class Engine(threading.Thread):
    """T2：DSP 引擎线程。"""

    def __init__(self, in_q: queue.Queue, out_q: queue.Queue, broker, stats: Stats,
                 dry_history, chain) -> None:
        super().__init__(name="T2-DSP-Engine", daemon=True)
        self.in_q = in_q
        self.out_q = out_q
        self.broker = broker
        self.stats = stats
        self.dry_history = dry_history
        self.chain = chain
        self._stop_evt = threading.Event()
        self._zero = np.zeros(BLOCK, dtype=np.float32)

    def run(self) -> None:
        log.info("Engine(T2) 启动")
        while not self._stop_evt.is_set():
            try:
                x = self.in_q.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                t0 = time.perf_counter()
                params = self.broker.get()          # 原子快照（FR-08）
                y, tm = self.chain.process(x, params)
                dt = time.perf_counter() - t0
                # RTF = 计算耗时 / 块时长(10ms)，EMA 平滑
                self.stats.rtf = 0.7 * self.stats.rtf + 0.3 * (dt / 0.01)
                self.stats.rms = tm["rms"]
                self.stats.out_rms = tm["out_rms"]
                self.stats.f0 = tm["f0"]
                self.stats.voiced = tm["voiced"]
                self.stats.beta = tm["beta"]
            except Exception:  # noqa: BLE001 —— 稳定性优先，绝不崩溃
                log.exception("DSP 处理异常，本块输出静音")
                y = self._zero

            # 干声入环形缓存（供 T3 干湿对齐混合）
            self.dry_history.push(x)

            # 湿声入输出队列：满则丢旧保新（NFR-05）
            try:
                self.out_q.put_nowait(y)
            except queue.Full:
                try:
                    self.out_q.get_nowait()
                    self.out_q.put_nowait(y)
                    self.stats.xruns_out += 1
                    log.debug("out_q 溢出，丢弃旧块（xruns_out=%d）", self.stats.xruns_out)
                except (queue.Full, queue.Empty):
                    pass
        log.info("Engine(T2) 退出")

    def stop(self) -> None:
        self._stop_evt.set()
