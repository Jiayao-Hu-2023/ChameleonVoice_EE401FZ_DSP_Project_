"""音调搬移回灌测试（规格 5.3 / Phase 2）：

1s 谐波信号按块（480）回灌 PitchShifter：
  β=2  (+12 半音) → 220Hz → 440Hz
  β=0.5(-12 半音) → 220Hz → 110Hz
时长严格守恒（输出样本数 == 输入样本数）。
"""
import numpy as np

from backend.dsp.pitch_shift import PitchShifter
from conftest import BLOCK, dominant_freq, harmonic_tone, iter_blocks


def _run(x, beta):
    shifter = PitchShifter()
    out = np.concatenate([shifter.process(b, beta, search=True) for b in iter_blocks(x)])
    assert out.shape == x.shape, "时长必须守恒（流式 480→480）"
    return out


def test_pitch_up_12_semitones():
    x = harmonic_tone(220.0, 1.0, amp=0.2, n_harm=3)
    y = _run(x, beta=2.0)
    f = dominant_freq(y[8000:40000])            # 跳过启动瞬态
    assert abs(f - 440.0) < 440.0 * 0.03, f


def test_pitch_down_12_semitones():
    x = harmonic_tone(220.0, 1.0, amp=0.2, n_harm=3)
    y = _run(x, beta=0.5)
    f = dominant_freq(y[8000:40000])
    assert abs(f - 110.0) < 110.0 * 0.03, f


def test_pitch_up_minor_third():
    x = harmonic_tone(200.0, 1.0, amp=0.2, n_harm=3)
    y = _run(x, beta=2.0 ** (3.0 / 12.0))       # +3 半音 ≈ ×1.1892
    f = dominant_freq(y[8000:40000])
    assert abs(f - 200.0 * 2 ** (3 / 12)) < 6.0, f


def test_beta_change_hot_swap():
    """β 逐块热切换不崩溃、时长守恒（模拟滑杆实时拖动 / 机器人锁定）。"""
    x = harmonic_tone(180.0, 1.0, amp=0.2, n_harm=3)
    shifter = PitchShifter()
    rng = np.random.default_rng(3)
    outs = []
    for i, b in enumerate(iter_blocks(x)):
        beta = 1.0 if i < 20 else float(rng.uniform(0.5, 2.0))
        outs.append(shifter.process(b, beta, search=True))
    y = np.concatenate(outs)
    assert y.shape == x.shape and np.isfinite(y).all()
