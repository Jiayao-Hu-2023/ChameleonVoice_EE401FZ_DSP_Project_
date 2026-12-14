"""DSPChain —— 核心链路编排（规格 FR-03，顺序严格固定）：

    预处理/VAD → YIN 基音检测 → 音调搬移(WSOLA×重采样) → 共振峰整形 → 效果器 → 音色搁架

逐块 (480, float32) 有状态处理，全部缓冲预分配；
静音块跳过 YIN/搜索（省 CPU），清音块跳过音调搬移（保辅音清晰）。

机器人音色统一逻辑（规格 5.5）：
    f0_lock > 0 且有声 → β_block = clip(f0_lock / f0_detected, 0.4, 2.5)

男变女自然度增强：
    - jitter_cents > 0：β 乘以缓慢随机游走（±jitter 音分），恢复真人音高漂移；
    - unvoiced_bypass：清音/静音块跳过共振峰整形，保齿音清晰；
    - tilt_db / lf_cut_db：高频提亮 + 低频收敛搁架，作用在效果器之后。
"""
from __future__ import annotations

import math

import numpy as np

from backend.config import (
    BLOCK,
    BETA_MAX,
    BETA_MIN,
    F0_MEDIAN_WINDOW,
    F0_OCTAVE_GUARD,
    JITTER_WALK_ALPHA,
    YIN_WINDOW,
)
from backend.dsp.effects import BreathNoise, RingModulator, ShelfFilter
from backend.dsp.envelope import FormantShaper
from backend.dsp.pitch import yin_f0
from backend.dsp.pitch_shift import PitchShifter
from backend.dsp.preproc import (
    DCBlocker,
    HighPass,
    NoiseGate,
    VAD,
    energy_db,
    is_silent_block,
    rms_of,
)
from backend.dsp.params import ParamSet

_F0_HIST = F0_MEDIAN_WINDOW
_JITTER_STD = math.sqrt(JITTER_WALK_ALPHA / (2.0 - JITTER_WALK_ALPHA))  # 游走稳态标准差


class DSPChain:
    def __init__(self) -> None:
        self.dc = DCBlocker()
        self.hpf = HighPass()
        self.gate = NoiseGate()
        self.vad = VAD()
        self.shifter = PitchShifter()
        self.shaper = FormantShaper()
        self.breath = BreathNoise()
        self.ringmod = RingModulator()
        self.tilt = ShelfFilter("high")      # 高频提亮搁架
        self.lf_shelf = ShelfFilter("low")   # 低频收敛搁架

        # F0 微扰动随机游走状态（jitter_cents > 0 时启用）
        self._jw = 0.0
        self._rng_j = np.random.default_rng(20261009)

        # YIN 滚动分析窗（环形，绝对寻址）
        self._yin_ring = np.zeros(YIN_WINDOW, dtype=np.float32)
        self._yin_abs = 0
        self._yin_idx = np.arange(-YIN_WINDOW, 0, dtype=np.int64) % YIN_WINDOW

        # F0 后处理状态：中值滤波 + 跳变保护
        self._f0_hist = np.zeros(_F0_HIST, dtype=np.float64)
        self._f0_i = 0
        self._prev_f0 = 0.0

    # ---------- F0 后处理 ----------

    def _post_f0(self, raw: float, voiced: bool) -> float:
        self._f0_hist[self._f0_i] = raw
        self._f0_i = (self._f0_i + 1) % _F0_HIST
        if not voiced or raw <= 0.0:
            return 0.0
        vals = self._f0_hist[self._f0_hist > 0.0]
        f0 = float(np.median(vals))
        # 跳变保护：相邻帧变化超过 1 个八度 → 保持前一帧值
        if self._prev_f0 > 0.0:
            ratio = f0 / self._prev_f0
            if ratio > F0_OCTAVE_GUARD or ratio < 1.0 / F0_OCTAVE_GUARD:
                f0 = self._prev_f0
        self._prev_f0 = f0
        return f0

    # ---------- 主入口 ----------

    def process(self, x: np.ndarray, p: ParamSet) -> tuple[np.ndarray, dict]:
        """处理一块原始麦克风数据，返回 (湿声块, 遥测字典)。"""
        rms_in = rms_of(x)
        xd = self.hpf.process(self.dc.process(x))
        e_db = energy_db(xd)
        silent = is_silent_block(x)
        voiced = (not silent) and self.vad.update(e_db)
        # VAD previously only selected the pitch-shift path, allowing pauses and
        # microphone hiss to continue through WSOLA/STFT. Gate those blocks
        # smoothly before the expensive voice-changing stages.
        xd = self.gate.process(xd, voiced)

        # ---- 基音检测（静音块跳过，省 CPU）----
        f0 = 0.0
        if not silent:
            pos = self._yin_abs % YIN_WINDOW
            end = pos + BLOCK
            if end <= YIN_WINDOW:
                self._yin_ring[pos:end] = xd
            else:
                f2 = YIN_WINDOW - pos
                self._yin_ring[pos:] = xd[:f2]
                self._yin_ring[: end - YIN_WINDOW] = xd[f2:]
            self._yin_abs += BLOCK
            if self._yin_abs >= YIN_WINDOW:
                start = self._yin_abs % YIN_WINDOW
                window = self._yin_ring[(start + self._yin_idx) % YIN_WINDOW]
                f0 = self._post_f0(yin_f0(window), voiced)
            else:
                f0 = self._post_f0(0.0, voiced)

        # ---- 逐块伸缩比 β 决策（规格 5.3 / 5.5）----
        if p.f0_lock > 0.0 and voiced and f0 > 0.0:
            beta = float(np.clip(p.f0_lock / f0, BETA_MIN, BETA_MAX))  # 机器人锁定
        elif voiced:
            beta = 2.0 ** (p.semitones / 12.0)
            if p.jitter_cents > 0.0:
                # 缓慢随机游走（一阶低通白噪声，≈0.5s 时间常数），
                # 幅度以 jitter_cents 为 1σ，恢复真人音高的自然漂移
                g = float(self._rng_j.standard_normal())
                self._jw += JITTER_WALK_ALPHA * (g - self._jw)
                w = float(np.clip(self._jw, -2.0 * _JITTER_STD, 2.0 * _JITTER_STD))
                beta *= 2.0 ** (p.jitter_cents * (w / _JITTER_STD) / 1200.0)
        else:
            beta = 1.0  # 静音/清音：跳过音调搬移，保持辅音清晰

        # ---- 音调搬移（静音块关闭相似性搜索，省 CPU）----
        search = not silent
        y = self.shifter.process(xd, beta, search)

        # ---- 共振峰整形（unvoiced_bypass 时清音/静音块跳过，保齿音清晰）----
        if not (p.unvoiced_bypass and not voiced):
            y = self.shaper.process(y, beta, p.formant_ratio)

        # ---- 效果器 ----
        if p.breath > 0.0:
            y = self.breath.process(y, p.breath, voiced)
        y = self.ringmod.process(y, p.ring_mod)

        # ---- 音色搁架（高频提亮 / 低频收敛，0dB 直通）----
        y = self.tilt.process(y, p.tilt_db)
        y = self.lf_shelf.process(y, p.lf_cut_db)

        telemetry = {
            "rms": rms_in,
            "out_rms": rms_of(y),
            "f0": f0,
            "voiced": bool(voiced),
            "beta": float(beta),
        }
        return y.astype(np.float32, copy=False), telemetry
