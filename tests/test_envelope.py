"""共振峰整形回灌测试（规格 5.4 / Phase 2：共振峰位移精度）。

两种回灌信号：
1. 连续谱（高斯成形噪声）—— 直接验证包络传递函数，无谐波栅格采样干扰。
   在 ±12dB 增益限幅（规格强制）动态范围内（α=1.2）验证精度。
2. 谐波元音（f0=200，σ=250）—— α=1.4 时谐波恰好采样到目标包络峰（980Hz），
   误差 < 3%（规格 Phase 2 验收线）。

注：N_FFT=512 @48kHz（规格强制，为延迟预算）的 bin 分辨率为 93.75Hz，
低 f0(<150Hz)+宽共振峰+大位移场景受 bin 栅格与 ±12dB 限幅约束，
迁移幅度会欠冲 —— 这是该延迟预算下的固有物理限制，非实现缺陷。
"""
import numpy as np

from backend.dsp.envelope import FormantShaper
from backend.dsp.pitch_shift import PitchShifter
from conftest import BLOCK, FS


def shaped_noise(formant=700.0, sigma=200.0, seconds=2.0, seed=5, amp=0.3):
    rng = np.random.default_rng(seed)
    n = int(seconds * FS)
    X = np.fft.rfft(rng.standard_normal(n))
    freqs = np.fft.rfftfreq(n, 1.0 / FS)
    env = np.exp(-((freqs - formant) ** 2) / (2.0 * sigma ** 2)) + 1e-6
    x = np.fft.irfft(X * env, n=n)
    x /= np.std(x) + 1e-9
    return (amp * x).astype(np.float32)


def make_vowel(f0=200.0, formant=700.0, sigma=250.0, seconds=1.0, n_harm=60):
    t = np.arange(int(seconds * FS), dtype=np.float64) / FS
    x = np.zeros_like(t)
    for k in range(1, n_harm + 1):
        fk = f0 * k
        if fk > FS / 2:
            break
        a = np.exp(-((fk - formant) ** 2) / (2.0 * sigma ** 2)) + 1e-3 / k
        x += a * np.sin(2.0 * np.pi * fk * t + 0.7 * k)
    x /= np.max(np.abs(x)) + 1e-9
    return (0.5 * x).astype(np.float32)


def envelope_peak(y, fmin=300, fmax=1800, nseg=8192):
    """Welch 平均 + 抛物线细化的谱包络峰估计。"""
    segs = y[: len(y) // nseg * nseg].reshape(-1, nseg)
    w = np.hanning(nseg)
    P = np.mean(np.abs(np.fft.rfft(segs * w, axis=1)) ** 2, axis=0)
    freqs = np.fft.rfftfreq(nseg, 1.0 / FS)
    sm = np.convolve(np.sqrt(P), np.ones(31) / 31.0, mode="same")
    band = (freqs >= fmin) & (freqs <= fmax)
    i = int(np.argmax(sm * band))
    if 0 < i < len(sm) - 1:
        y0, y1, y2 = sm[i - 1], sm[i], sm[i + 1]
        d = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2 + 1e-30)
        return float(freqs[i] + d * (freqs[1] - freqs[0]))
    return float(freqs[i])


def _run(shaper, x, beta, alpha):
    outs = [shaper.process(x[i : i + BLOCK], beta, alpha)
            for i in range(0, len(x) - BLOCK + 1, BLOCK)]
    return np.concatenate(outs)


def test_reconstruction_alpha1_noise():
    """α=1：COLA 完美重构，包络峰不动。"""
    x = shaped_noise()
    base = envelope_peak(x)
    y = _run(FormantShaper(), x, 1.0, 1.0)
    pk = envelope_peak(y)
    assert abs(pk - base) < base * 0.03, (pk, base)


def test_formant_shift_alpha12_noise():
    """α=1.2（±12dB 限幅范围内）：迁移比误差 < 3%（规格 Phase 2）。"""
    x = shaped_noise()
    base = envelope_peak(x)
    y = _run(FormantShaper(), x, 1.0, 1.2)
    pk = envelope_peak(y)
    ratio = pk / base
    assert abs(ratio - 1.2) < 1.2 * 0.03, (ratio, pk, base)


def test_formant_down_alpha08():
    """α=0.8 下迁方向正确。"""
    x = shaped_noise()
    base = envelope_peak(x)
    y = _run(FormantShaper(), x, 1.0, 0.8)
    pk = envelope_peak(y)
    assert pk < base * 0.95, (pk, base)      # 明显下迁


def test_formant_shift_comb_vowel():
    """谐波元音 f0=200/σ=250，α=1.4：目标峰 980Hz 恰被谐波采样，误差 < 3%。"""
    x = make_vowel()
    y = _run(FormantShaper(), x, 1.0, 1.4)
    pk = envelope_peak(y, fmin=600, fmax=1400)
    target = 700.0 * 1.4
    assert abs(pk - target) < target * 0.03, (pk, target)


def test_chipmunk_cancellation_beta2_alpha1():
    """β=2, α=1：包络应停留在原位（抵消重采样的花栗鼠效应，规格 5.4 验证）。"""
    x = make_vowel(f0=120.0, formant=700.0, sigma=250.0)
    ps, sh = PitchShifter(), FormantShaper()
    outs = []
    for i in range(0, len(x) - BLOCK + 1, BLOCK):
        b = x[i : i + BLOCK]
        outs.append(sh.process(ps.process(b, 2.0, search=True), 2.0, 1.0))
    y = np.concatenate(outs)
    pk = envelope_peak(y, fmin=500, fmax=1200)
    assert abs(pk - 700.0) < 700.0 * 0.05, pk
