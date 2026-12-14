"""STFT 域倒谱包络整形 —— 共振峰迁移（规格 5.4，流式实现）。

帧长 512（N_FFT）、跳距 256（50% 重叠）、√Hann 分析/合成窗，
COLA 恒为 1，完美重构（当增益 R(f)≡1 时输出≡输入）。

包络提取（仅依赖当前帧频谱）：
    X = rfft(frame·w_an)
    C = irfft(log|X|)                    → 实倒谱
    C[80 : 512-80] = 0                   → 倒谱提升，滤基音纹波、留共振峰结构
    E(f) = rfft(C_lifted).real           → 平滑对数包络（257 bin）

目标包络映射：E_target(f) = E(f·β/α)
    推导：重采样后信号包络 E_frame(f) = E_orig(f/β)，
    故 E_target(f) = E_frame(f·β/α) = E_orig(f/α)，
    峰值恰落在 α·f_p —— 净共振峰位置只由 α 决定，β 的影响被精确抵消
    （β=2, α=1 时正好消除"花栗鼠效应"）。

增益：R(f) = exp(clip(E_target - E, ±12dB))，Y = X·R。

延迟预算：输出读取延迟 1024 样本（≈21ms）——最坏块对齐下
（块尾恰落在帧栅格上）保证所需样本均已定稿，详见 README 推导。
"""
from __future__ import annotations

import numpy as np

from backend.config import (
    BLOCK,
    FORMANT_GAIN_DB,
    FORMANT_READ_DELAY,
    LIFTER,
    N_FFT,
    STFT_HOP,
)

_HIST_CAP = 1 << 12   # 输入历史环形缓冲 4096
_OUT_CAP = 1 << 12    # 输出环形缓冲 4096
_DB_LIM = FORMANT_GAIN_DB / 8.685889638  # ±12dB → 自然对数域 ±1.381
_ENV_SMOOTH = 0.6     # 包络帧间时间平滑系数（稳定 E(f) 估计，抑制短窗干涉波动）


class FormantShaper:
    """流式共振峰整形器：feed 480 → 吐出 480，包络按 α/β 缩放。"""

    def __init__(self) -> None:
        self.W = N_FFT
        self.hop = STFT_HOP
        w = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(N_FFT) / N_FFT)
        self.win = np.sqrt(w)  # 分析=合成=√Hann，乘积为 Hann → COLA=1

        self.hist = np.zeros(_HIST_CAP, dtype=np.float32)
        self.in_abs = 0
        self.next_pos = 0            # 下一待处理帧的绝对起点

        self.acc = np.zeros(N_FFT, dtype=np.float64)  # OLA 累加器

        self.oring = np.zeros(_OUT_CAP, dtype=np.float32)
        self.w_abs = 0               # 已定稿输出样本数
        self.read_abs = -FORMANT_READ_DELAY  # 读取游标（负值=前导静音）

        self.bins = np.arange(N_FFT // 2 + 1, dtype=np.float64)
        self.p_avg: np.ndarray | None = None   # 帧间平均功率谱（稳定包络估计）

    def process(self, x: np.ndarray, beta: float, alpha: float) -> np.ndarray:
        # ---- 喂入 ----
        pos = self.in_abs % _HIST_CAP
        end = pos + x.size
        if end <= _HIST_CAP:
            self.hist[pos:end] = x
        else:
            f = _HIST_CAP - pos
            self.hist[pos:] = x[:f]
            self.hist[: end - _HIST_CAP] = x[f:]
        self.in_abs += x.size

        W, hop = self.W, self.hop
        warp = float(beta) / max(float(alpha), 1e-3)

        # ---- 处理所有就绪帧 ----
        while self.next_pos + W <= self.in_abs:
            if self.next_pos < self.in_abs - _HIST_CAP + W:
                # 极端停滞保护（正常运行不可能触发）
                self.next_pos = self.in_abs - _HIST_CAP + W
            idx = (self.next_pos + np.arange(W, dtype=np.int64)) % _HIST_CAP
            frame = self.hist[idx].astype(np.float64)

            X = np.fft.rfft(frame * self.win)

            # 功率谱帧间平均：短窗(10.7ms)下谐波主瓣干涉使单帧 |X| 波动可达 ±3dB，
            # 直接取 log 会有 Jensen 下偏。先在功率域一阶递归得到稳定均方谱，
            # 再取对数 → 包络估计无偏且跨帧稳定（对 β 突变自适应 ≈ 数帧）。
            p = (X.real ** 2 + X.imag ** 2)
            if self.p_avg is None:
                self.p_avg = p
            else:
                self.p_avg += (1.0 - _ENV_SMOOTH) * (p - self.p_avg)
            mag = np.sqrt(self.p_avg) + 1e-10

            # 倒谱包络：log|X| → 实倒谱 → 提升 → 反变换回对数域
            cep = np.fft.irfft(np.log(mag), n=W)
            cep[LIFTER : W - LIFTER + 1] = 0.0
            env = np.fft.rfft(cep).real              # (257,) 平滑对数包络

            # 目标包络 E_target(f) = E(f·β/α)
            if warp != 1.0:
                env_tgt = np.interp(self.bins * warp, self.bins, env)
            else:
                env_tgt = env

            gain = np.exp(np.clip(env_tgt - env, -_DB_LIM, _DB_LIM))
            yf = np.fft.irfft(X * gain, n=W) * self.win

            self.acc += yf
            seg = self.acc[:hop]
            wp = self.w_abs % _OUT_CAP
            if wp + hop <= _OUT_CAP:
                self.oring[wp : wp + hop] = seg
            else:
                f2 = _OUT_CAP - wp
                self.oring[wp:] = seg[:f2]
                self.oring[: hop - f2] = seg[f2:]
            self.w_abs += hop

            self.acc[:hop] = self.acc[hop:]
            self.acc[hop:] = 0.0
            self.next_pos += hop

        # ---- 按 480 块读取（不足处补零，仅出现在启动瞬态） ----
        out = np.zeros(BLOCK, dtype=np.float32)
        s = self.read_abs
        off = 0
        if s < 0:
            off = min(BLOCK, -s)
            s = 0
        n = max(0, min(BLOCK - off, self.w_abs - s))
        if n > 0:
            idx = (s + np.arange(n, dtype=np.int64)) % _OUT_CAP
            out[off : off + n] = self.oring[idx]
        self.read_abs += BLOCK
        return out
