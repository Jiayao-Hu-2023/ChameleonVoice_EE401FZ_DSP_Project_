"""FFT 向量化 YIN 基音检测（规格 5.2）。

差分函数精确形式（利用 cumsum，非近似）：
    d(τ) = Σ_{j=0}^{W-1-τ} (x[j] - x[j+τ])²
         = S(W-τ) + (S(W) - S(τ)) - 2·r(τ)
其中 S 为平方和前缀和，r(τ) = IFFT(|FFT(x)|²) 为线性自相关
（零填充至 ≥2W 消除循环卷绕）。

累积均值归一化：d'(τ) = d(τ) / ((1/τ)·Σ_{j=1..τ} d(j))
判决：在 [fs/fmax, fs/fmin] 内取第一个 d'(τ) < 0.15 的极小点，
二次抛物线插值细化 τ 后 f0 = fs/τ_f。
"""
from __future__ import annotations

import numpy as np

from backend.config import FS, YIN_FMAX, YIN_FMIN, YIN_THRESHOLD, YIN_WINDOW

# 缓存搜索范围（模块级常量，避免热路径重复计算）
_TAU_LO = max(2, int(np.ceil(FS / YIN_FMAX)))            # ≈48
_TAU_HI = min(YIN_WINDOW - 2, int(np.floor(FS / YIN_FMIN)))  # =800
_TAU = np.arange(1, YIN_WINDOW)                            # 候选 τ 数组


def yin_f0(
    window: np.ndarray,
    fs: int = FS,
    fmin: float = YIN_FMIN,
    fmax: float = YIN_FMAX,
    threshold: float = YIN_THRESHOLD,
) -> float:
    """对一段 (YIN_WINDOW,) 分析窗估计基音。返回 Hz；无周期峰返回 0.0。"""
    W = window.size
    x = window.astype(np.float64)
    x -= x.mean()

    nfft = 1 << (2 * W - 1).bit_length()  # 4096，线性自相关无循环混叠
    spec = np.fft.rfft(x, nfft)
    r = np.fft.irfft(spec * np.conj(spec), nfft)[:W]

    # 平方和前缀和：S[k] = Σ_{j<k} x[j]²
    S = np.empty(W + 1, dtype=np.float64)
    S[0] = 0.0
    np.cumsum(x * x, out=S[1:])

    tau = _TAU[: W - 1]
    d = S[W - tau] + (S[W] - S[tau]) - 2.0 * r[tau]

    running = np.cumsum(d)
    d_prime = d * tau / np.maximum(running, 1e-12)  # d'[k] 对应 τ=k+1

    lo = max(_TAU_LO, max(2, int(np.ceil(fs / fmax))))
    hi = min(_TAU_HI, int(np.floor(fs / fmin)))
    if hi <= lo:
        return 0.0

    seg = d_prime[lo - 1 : hi]
    below = np.flatnonzero(seg < threshold)
    if below.size == 0:
        return 0.0  # 无低于阈值的谷 → 判为非周期（清音/噪声）

    k = int(below[0])
    t = lo + k
    # 沿谷底下降至局部极小
    while t + 1 <= hi and d_prime[t] < d_prime[t - 1]:
        t += 1

    # 抛物线插值细化
    if 2 <= t <= d_prime.size - 1:
        y0, y1, y2 = d_prime[t - 2], d_prime[t - 1], d_prime[t]
        denom = y0 - 2.0 * y1 + y2
        shift = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0
        shift = float(np.clip(shift, -1.0, 1.0))
        tau_f = t + shift
    else:
        tau_f = float(t)

    return fs / tau_f
