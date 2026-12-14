"""T3 —— 输出调度线程（规格 4.1 / 5.6）。

死循环：out_q.get() → 一块复制两份：
    VoIP 通道：  y_voip = tanh(G_voip·y)·norm_factor（内嵌软限幅，峰值 ≤ -3dBFS）
    监听通道：   y_mon  = G_mon·((1-λ)·x_aligned + λ·y)（干湿混合，独立增益）
写入 OutputSink 的两个 SPSC 环形缓冲，由 PortAudio 播放回调消费。
锁内零科学计算（本线程全程无锁）；热路径缓冲预分配复用。
"""
from __future__ import annotations

import logging
import queue
import threading

import numpy as np

from backend.config import BLOCK
from backend.dsp.effects import SoftLimiter

log = logging.getLogger(__name__)


def _db2lin(db: float) -> float:
    return 10.0 ** (db / 20.0)


class OutputDispatcher(threading.Thread):
    """T3：输出调度线程。"""

    def __init__(self, out_q: queue.Queue, broker, stats, dry_history, sink) -> None:
        super().__init__(name="T3-OutputDispatcher", daemon=True)
        self.out_q = out_q
        self.broker = broker
        self.stats = stats
        self.dry_history = dry_history
        self.sink = sink
        self.limiter = SoftLimiter()
        self._stop_evt = threading.Event()
        # 预分配混合缓冲（规格 §11：热路径禁止临时大对象）
        self._mix = np.zeros(BLOCK, dtype=np.float32)
        self._tmp = np.zeros(BLOCK, dtype=np.float32)

    def run(self) -> None:
        log.info("Dispatcher(T3) 启动")
        while not self._stop_evt.is_set():
            try:
                y = self.out_q.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                p = self.broker.get()
                dry = self.dry_history.pop_aligned()  # 延迟对齐干声（≈20ms）

                # ---- VoIP 通道：增益 + tanh 软限幅（FR-07）----
                z, clipping = self.limiter.process(y, _db2lin(p.voip_gain_db))
                self.stats.clip = clipping
                self.sink.voip.write(z)

                # ---- 监听通道：干湿混合 + 独立增益（FR-06/07）----
                lam = p.wet_ratio
                np.multiply(dry, 1.0 - lam, out=self._mix)
                np.multiply(y, lam, out=self._tmp)
                self._mix += self._tmp
                self._mix *= _db2lin(p.monitor_gain_db)
                np.clip(self._mix, -1.0, 1.0, out=self._mix)  # 防设备硬削波

                self.sink.monitor.write(self._mix)
                self.stats.out_rms = float(np.sqrt(
                    float(np.mean(self._mix.astype(np.float64) ** 2)) + 1e-12
                ))
            except Exception:  # noqa: BLE001 —— 调度异常不终止线程
                log.exception("Dispatcher 调度异常，跳过本块")
        log.info("Dispatcher(T3) 退出")

    def stop(self) -> None:
        self._stop_evt.set()
