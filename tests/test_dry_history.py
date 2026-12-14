"""干声环形缓存对齐语义测试（规格 4.2 / 5.6 / FR-06）。"""
import numpy as np

from backend.dsp.dry_history import DryHistory


def _blk(v: float) -> np.ndarray:
    return np.full(480, v, dtype=np.float32)


def test_alignment_delay_semantics():
    dh = DryHistory(maxlen=10, delay_blocks=2)
    got = []
    for i in range(6):
        dh.push(_blk(float(i)))
        got.append(float(dh.pop_aligned()[0]))
    # 延迟 2 块：消费流第 i 次拿到第 i-2 块，启动期补静音
    assert got == [0.0, 0.0, 0.0, 1.0, 2.0, 3.0], got


def test_overrun_drops_oldest_no_growth():
    """生产远超消费：maxlen 自动丢旧、缓存不膨胀；延迟补齐后读到积压最旧块。"""
    dh = DryHistory(maxlen=4, delay_blocks=1)
    for i in range(50):                                # 只生产不消费
        dh.push(_blk(float(i)))                        # maxlen=4 自动丢旧
    vals = [float(dh.pop_aligned()[0]) for _ in range(6)]
    # 第 1 次消费处于 delay 补齐期(补静音)，随后依次读到缓存中最旧的 4 块
    assert vals[0] == 0.0
    assert vals[1:5] == [46.0, 47.0, 48.0, 49.0], vals
    assert len(dh._dq) <= 4


def test_starvation_returns_silence():
    dh = DryHistory(maxlen=10, delay_blocks=2)
    for _ in range(5):                                 # 无生产连续消费
        blk = dh.pop_aligned()
        assert blk.shape == (480,) and np.all(blk == 0.0)


def test_clear():
    dh = DryHistory()
    dh.push(_blk(1.0))
    dh.clear()
    assert dh.pop_aligned()[0] == 0.0
