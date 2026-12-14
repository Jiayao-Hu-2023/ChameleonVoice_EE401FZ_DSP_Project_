"""预处理与 VAD（规格 5.1）。

- DCBlocker：一阶高通 y[n] = x[n] - x[n-1] + 0.9995·y[n-1]（scipy.lfilter 流式状态）
- energy_db：块能量 E = 10·log10(mean(x²))
- VAD：底噪自适应跟踪，E > 底噪 + 6dB 判有声；带 30ms hangover 防字尾切断
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, lfilter, sosfilt

from backend.config import (
    BLOCK,
    DC_BLOCKER_R,
    FS,
    HPF_CUTOFF_HZ,
    NOISE_GATE_ATTACK_MS,
    NOISE_GATE_MIN_GAIN,
    NOISE_GATE_RELEASE_MS,
    SILENT_RMS,
    VAD_FLOOR_ALPHA,
    VAD_FLOOR_INIT_DB,
    VAD_HANGOVER,
    VAD_MARGIN_DB,
)


class DCBlocker:
    """流式一阶直流阻断器。b=[1,-1], a=[1,-0.9995]。"""

    __slots__ = ("_b", "_a", "_zi")

    def __init__(self, r: float = DC_BLOCKER_R) -> None:
        self._b = np.array([1.0, -1.0], dtype=np.float64)
        self._a = np.array([1.0, -r], dtype=np.float64)
        self._zi = np.zeros(max(len(self._a), len(self._b)) - 1, dtype=np.float64)

    def process(self, x: np.ndarray) -> np.ndarray:
        y, self._zi = lfilter(self._b, self._a, x, zi=self._zi)
        return y.astype(np.float32)

    def reset(self) -> None:
        self._zi[:] = 0.0


class HighPass:
    """去除麦克风/空调轰鸣，保留语音主体频段。"""

    __slots__ = ("_sos", "_zi")

    def __init__(self, cutoff_hz: float = HPF_CUTOFF_HZ, fs: int = FS) -> None:
        self._sos = butter(2, cutoff_hz, btype="highpass", fs=fs, output="sos")
        self._zi = np.zeros((self._sos.shape[0], 2), dtype=np.float64)

    def process(self, x: np.ndarray) -> np.ndarray:
        y, self._zi = sosfilt(self._sos, x.astype(np.float64), zi=self._zi)
        return y.astype(np.float32)

    def reset(self) -> None:
        self._zi[:] = 0.0


class NoiseGate:
    """带攻击/释放平滑的 VAD 门控，降低停顿期间的底噪。"""

    __slots__ = ("_gain", "_min_gain", "_attack", "_release")

    def __init__(
        self,
        min_gain: float = NOISE_GATE_MIN_GAIN,
        attack_ms: float = NOISE_GATE_ATTACK_MS,
        release_ms: float = NOISE_GATE_RELEASE_MS,
        fs: int = FS,
    ) -> None:
        self._gain = 1.0
        self._min_gain = float(min_gain)
        block_s = BLOCK / fs
        self._attack = 1.0 - np.exp(-block_s / (attack_ms / 1000.0))
        self._release = 1.0 - np.exp(-block_s / (release_ms / 1000.0))

    def process(self, x: np.ndarray, open_gate: bool) -> np.ndarray:
        target = 1.0 if open_gate else self._min_gain
        coeff = self._attack if target > self._gain else self._release
        self._gain += coeff * (target - self._gain)
        return (x * np.float32(self._gain)).astype(np.float32, copy=False)


def energy_db(x: np.ndarray) -> float:
    """块能量 E = 10·log10(mean(x²))，单位 dBFS。"""
    xf = x.astype(np.float64)
    return 10.0 * float(np.log10(float(np.mean(xf * xf)) + 1e-12))


def rms_of(x: np.ndarray) -> float:
    xf = x.astype(np.float64)
    return float(np.sqrt(float(np.mean(xf * xf)) + 1e-12))


class VAD:
    """能量 VAD：底噪自适应 + 滞回保持。

    判决：E > floor + 6dB → 有声（规格 5.1）。
    底噪仅在有声音之外（E < floor + margin）时向 E 缓慢收敛，
    避免连续语音把底噪"顶"高造成漏检。
    """

    __slots__ = ("floor", "_hangover")

    def __init__(
        self,
        margin_db: float = VAD_MARGIN_DB,
        floor_init: float = VAD_FLOOR_INIT_DB,
    ) -> None:
        self.floor = floor_init
        self._hangover = 0

    def update(self, e_db: float) -> bool:
        raw = e_db > self.floor + VAD_MARGIN_DB
        if raw:
            self._hangover = VAD_HANGOVER
        elif self._hangover > 0:
            self._hangover -= 1
        # 底噪跟踪：只吸收"像噪声"的能量
        if e_db < self.floor + VAD_MARGIN_DB:
            self.floor += VAD_FLOOR_ALPHA * (e_db - self.floor)
        return raw or self._hangover > 0

    @property
    def is_silent(self) -> bool:
        """供链路做绝对静音门限判断（静音块直通省 CPU）。"""
        return False  # 静音判定在 chain 内基于 rms，与 VAD 解耦


def is_silent_block(x: np.ndarray) -> bool:
    """绝对静音门限（规格 5.1：静音块直通，省 CPU）。"""
    return rms_of(x) < SILENT_RMS
