"""效果器（规格 FR-03⑤ / 5.6）：气声注入、环形调制、搁架音色、VoIP 软限幅。

全部为流式有状态实现，热路径零 np.append / 列表推导。
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, lfilter, sosfilt

from backend.config import (
    BLOCK,
    BREATH_BAND_HZ,
    BREATH_DRIVE,
    FS,
    LF_SHELF_HZ,
    LIMITER_CEIL,
    LIMITER_RELEASE,
    RING_MOD_FREQ,
    TILT_SHELF_HZ,
)
_TWO_PI = 2.0 * np.pi


class BreathNoise:
    """气声：带通噪声按逐样本包络加权注入（仅有声块生效）。

    包络跟随（attack 5ms / release 80ms）使噪声在音节内强、字间自然衰减，
    避免固定块电平注入造成的"沙哑/老太婆"残留。
    """

    def __init__(self, fs: int = FS) -> None:
        self._sos = butter(4, list(BREATH_BAND_HZ), btype="bandpass", fs=fs, output="sos")
        self._zi = np.zeros((self._sos.shape[0], 2), dtype=np.float64)
        self._rng = np.random.default_rng(20260906)
        self._noise = np.zeros(BLOCK, dtype=np.float64)
        self._env = 0.0
        self._c_att = 1.0 - float(np.exp(-1.0 / (0.005 * fs)))   # 5ms 攻击
        self._c_rel = 1.0 - float(np.exp(-1.0 / (0.080 * fs)))   # 80ms 释放

    def process(self, x: np.ndarray, amount: float, voiced: bool) -> np.ndarray:
        if amount <= 0.0 or not voiced:
            return x
        self._rng.standard_normal(BLOCK, out=self._noise)  # 预分配复用
        n, self._zi = sosfilt(self._sos, self._noise, zi=self._zi)
        ax = np.abs(x.astype(np.float64))
        up = ax > self._env
        self._env += np.where(up, self._c_att * (ax - self._env),
                              self._c_rel * (ax - self._env))
        level = (BREATH_DRIVE * self._env).astype(np.float32)
        return (x + (amount * level) * n.astype(np.float32)).astype(np.float32)


class ShelfFilter:
    """RBJ cookbook 搁架滤波器（high-shelf / low-shelf），流式转置直接 II 型。

    用于音色亮度调整：high = 高频提亮（spectral tilt），low = 低频衰减
    （去男声共鸣）。增益为 0 时直通并清零状态；增益变化时重设计系数
    （每次变化仅一次三角函数计算，热路径无重设计）。
    """

    def __init__(self, kind: str, fs: int = FS, freq: float | None = None) -> None:
        assert kind in ("high", "low"), kind
        self.kind = kind
        self.fs = fs
        if freq is None:
            freq = TILT_SHELF_HZ if kind == "high" else LF_SHELF_HZ
        self.freq = float(freq)
        self._b = (1.0, 0.0, 0.0)
        self._a = (1.0, 0.0, 0.0)
        self._gain = 0.0
        self._zi = np.zeros(2, dtype=np.float64)

    def _design(self, gain_db: float) -> None:
        a_amp = 10.0 ** (gain_db / 40.0)
        w0 = _TWO_PI * self.freq / self.fs
        cw, sw = float(np.cos(w0)), float(np.sin(w0))
        alpha = sw * 0.5 * np.sqrt(2.0)          # S=1 的 cookbook 搁架
        sa = 2.0 * np.sqrt(a_amp) * alpha
        if self.kind == "high":
            b0 = a_amp * ((a_amp + 1) + (a_amp - 1) * cw + sa)
            b1 = -2 * a_amp * ((a_amp - 1) + (a_amp + 1) * cw)
            b2 = a_amp * ((a_amp + 1) + (a_amp - 1) * cw - sa)
            a0 = (a_amp + 1) - (a_amp - 1) * cw + sa
            a1 = 2 * ((a_amp - 1) - (a_amp + 1) * cw)
            a2 = (a_amp + 1) - (a_amp - 1) * cw - sa
        else:
            b0 = a_amp * ((a_amp + 1) - (a_amp - 1) * cw + sa)
            b1 = 2 * a_amp * ((a_amp - 1) - (a_amp + 1) * cw)
            b2 = a_amp * ((a_amp + 1) - (a_amp - 1) * cw - sa)
            a0 = (a_amp + 1) + (a_amp - 1) * cw + sa
            a1 = -2 * ((a_amp - 1) + (a_amp + 1) * cw)
            a2 = (a_amp + 1) + (a_amp - 1) * cw - sa
        self._b = (b0 / a0, b1 / a0, b2 / a0)
        self._a = (1.0, a1 / a0, a2 / a0)

    def process(self, x: np.ndarray, gain_db: float) -> np.ndarray:
        if abs(gain_db) < 0.01:                  # 直通：清状态保证开关无缝
            self._zi[:] = 0.0
            return x
        if gain_db != self._gain:
            self._design(gain_db)
            self._gain = gain_db
        y, self._zi = lfilter(self._b, self._a, x.astype(np.float64), zi=self._zi)
        return y.astype(np.float32)


class RingModulator:
    """环形调制：y = (1-d)·x + d·x·sin(2πf·t)，相位跨块连续。"""

    def __init__(self, fs: int = FS, freq: float = RING_MOD_FREQ) -> None:
        self._inc = _TWO_PI * freq / fs
        self._phase = 0.0

    def process(self, x: np.ndarray, depth: float) -> np.ndarray:
        n = x.size
        # 相位必须持续前进，深度为 0 时也要推进（保证开/关无缝）
        t = self._phase + self._inc * np.arange(n, dtype=np.float64)
        self._phase = float((t[-1] + self._inc) % _TWO_PI)
        if depth <= 0.0:
            return x
        carrier = np.sin(t)
        return ((1.0 - depth) * x + depth * x * carrier).astype(np.float32)


class SoftLimiter:
    """VoIP 通道软限幅（规格 5.6）：

        y = tanh(G·x) · norm_factor

    norm_factor 动态收敛确保块峰值 ≤ -3dBFS：攻击瞬时、释放缓慢，
    避免增益泵振。返回 (输出, 是否处于限幅状态) 供遥测 clip 字段使用。
    """

    def __init__(self) -> None:
        self.norm = 1.0

    def process(self, x: np.ndarray, gain_lin: float) -> tuple[np.ndarray, bool]:
        z = np.tanh(x.astype(np.float64) * gain_lin)
        peak = float(np.max(np.abs(z))) if z.size else 0.0
        if peak > LIMITER_CEIL:
            self.norm = LIMITER_CEIL / peak          # 瞬时压回
        else:
            self.norm = min(1.0, self.norm + LIMITER_RELEASE * (1.0 - self.norm))
        y = (z * self.norm).astype(np.float32)
        return y, self.norm < 0.999
