"""YIN 基音检测单元测试（规格 5.2）。"""
import numpy as np

from backend.dsp.pitch import yin_f0
from conftest import FS, harmonic_tone


def _window(x):
    return x[-2048:]


def test_yin_150hz():
    x = harmonic_tone(150.0, 0.2, amp=0.2, n_harm=4)
    f0 = yin_f0(_window(x))
    assert abs(f0 - 150.0) < 150.0 * 0.03, f0


def test_yin_220hz():
    x = harmonic_tone(220.0, 0.2, amp=0.2, n_harm=4)
    f0 = yin_f0(_window(x))
    assert abs(f0 - 220.0) < 220.0 * 0.03, f0


def test_yin_female_range():
    x = harmonic_tone(310.0, 0.2, amp=0.15, n_harm=3)
    f0 = yin_f0(_window(x))
    assert abs(f0 - 310.0) < 310.0 * 0.03, f0


def test_yin_noise_unvoiced():
    rng = np.random.default_rng(42)
    x = (rng.standard_normal(4800) * 0.05).astype(np.float32)
    assert yin_f0(_window(x)) == 0.0            # 非周期信号 → 0


def test_yin_low_bound_60hz():
    x = harmonic_tone(60.0, 0.3, amp=0.2, n_harm=5)
    f0 = yin_f0(_window(x))
    assert abs(f0 - 60.0) < 60.0 * 0.05, f0     # 规格最低覆盖 60Hz


def test_yin_sampling_rate_parameter():
    x = harmonic_tone(200.0, 0.2, amp=0.2)
    assert abs(yin_f0(_window(x), fs=FS) - 200.0) < 6.0
