"""pytest 全局配置：把项目根目录加入 sys.path，并提供公共测试信号。"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FS = 48000
BLOCK = 480


def harmonic_tone(f0: float, seconds: float, amp: float = 0.2,
                  n_harm: int = 3, fs: int = FS) -> np.ndarray:
    """谐波丰富的合成元音（含基频 f0 与 n_harm 个谐波）。"""
    t = np.arange(int(seconds * fs), dtype=np.float64) / fs
    x = np.zeros_like(t)
    for k in range(1, n_harm + 1):
        x += (1.0 / k) * np.sin(2.0 * np.pi * k * f0 * t)
    x /= np.max(np.abs(x)) + 1e-9
    return (amp * x).astype(np.float32)


def iter_blocks(x: np.ndarray, block: int = BLOCK):
    for i in range(0, len(x) - block + 1, block):
        yield x[i : i + block]


def dominant_freq(x: np.ndarray, fs: int = FS, fmin: float = 40.0,
                  fmax: float = 2000.0) -> float:
    """主频估计（跳过直流，取窗内最大幅度 bin）。"""
    spec = np.abs(np.fft.rfft(x.astype(np.float64)))
    freqs = np.fft.rfftfreq(x.size, 1.0 / fs)
    band = (freqs >= fmin) & (freqs <= fmax)
    idx = np.argmax(spec * band)
    return float(freqs[idx])
