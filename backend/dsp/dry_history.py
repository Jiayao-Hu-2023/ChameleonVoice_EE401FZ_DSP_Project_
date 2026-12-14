"""干声环形缓存（规格 4.2 / 5.6）。

Engine（T2）push 原始麦克风块，OutputDispatcher（T3）pop_aligned 取
"延迟 DRY_DELAY_BLOCKS 个块之前"的干声，用于本地监听干湿混合：
    y_monitor = (1-λ)·x_aligned + λ·y_wet

单生产者/单消费者 + CPython GIL，无需加锁；内部 deque(maxlen) 天然限幅，
队列积压时自动丢最旧块，绝不膨胀（NFR-05）。
"""
from __future__ import annotations

from collections import deque

import numpy as np

from backend.config import BLOCK, DRY_DELAY_BLOCKS, DRY_HISTORY_BLOCKS

_ZERO_BLOCK = None  # 惰性单例，避免 import 期分配


def _zero_block() -> np.ndarray:
    global _ZERO_BLOCK
    if _ZERO_BLOCK is None:
        _ZERO_BLOCK = np.zeros(BLOCK, dtype=np.float32)
    return _ZERO_BLOCK


class DryHistory:
    """带延迟对齐读取的干声环形缓存。"""

    def __init__(
        self,
        maxlen: int = DRY_HISTORY_BLOCKS,
        delay_blocks: int = DRY_DELAY_BLOCKS,
    ) -> None:
        self._dq: deque[np.ndarray] = deque(maxlen=maxlen)
        self._pending: deque[np.ndarray | None] = deque(maxlen=delay_blocks + 2)
        self.delay_blocks = delay_blocks

    # T2 调用：推入原始干声块
    def push(self, block: np.ndarray) -> None:
        self._dq.append(block)  # maxlen 满时自动丢最旧

    # T3 调用：每个湿声块配对调用一次，返回 delay_blocks 之前的干声
    def pop_aligned(self) -> np.ndarray:
        if self._dq:
            self._pending.append(self._dq.popleft())
        else:
            self._pending.append(None)  # 生产侧暂时无数据（启动/过载）
        if len(self._pending) > self.delay_blocks:
            blk = self._pending.popleft()
            return blk if blk is not None else _zero_block()
        return _zero_block()  # 启动期尚无对齐块 → 静音干声

    def clear(self) -> None:
        self._dq.clear()
        self._pending.clear()
