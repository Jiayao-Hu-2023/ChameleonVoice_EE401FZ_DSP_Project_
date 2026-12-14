"""WSOLA 时长伸缩 × 变速重采样 级联音调搬移（规格 5.3 / 5.5，流式实现）。

第一步 WSOLA（时长伸缩 β 倍）：
    合成跳距 Hs = N/2 = 1024，分析跳距 Ha = Hs/β；
    候选帧起点在 ±Δ(=256) 内以步进 16 搜索，最大化与前帧尾部的互相关
    （波形同步，消除相位不连续爆音）；
    周期化 Hann 窗 50% 重叠 OLA，COLA 恒为 1，无幅度调制。

第二步 变速重采样（读速 β）：
    以 Catmull-Rom 三次插值按 β 消费伸缩缓存 → 时长恢复原长、
    音调变为 β 倍，基音与共振峰同步搬移。

机器人模式（规格 5.5）由 chain 计算逐块 β = clip(f0_lock/f0, 0.4, 2.5)，
本模块对 β 的逐块变化天然鲁棒（读指针增量推进，绝不跳变）。

稳定性设计（规格 §11 优先稳定）：
    - 读指针每块推进 rate·BLOCK；可用量不足时自动降速（throttle），
      积压过多时微升速追赶（catch-up），任何情况下不越界读未写区域。
    - 全部缓冲预分配，热路径无 np.append / 列表推导。
"""
from __future__ import annotations

import numpy as np

from backend.config import (
    BLOCK,
    RESAMPLE_PRIME_LAG,
    WSOLA_DELTA,
    WSOLA_FRAME,
    WSOLA_HSYNTH,
    WSOLA_RING,
    WSOLA_STEP,
)

_IN_CAP = 1 << 12  # 输入环形缓冲容量 4096 ≥ N + 2Δ + 4·BLOCK


def _periodic_hann(n: int) -> np.ndarray:
    """周期化 Hann（COLA 严格成立）。"""
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n, dtype=np.float64) / n)


class PitchShifter:
    """流式音调搬移器：feed 480 样本 → 吐出 480 样本，音调 ×β。"""

    def __init__(self) -> None:
        self.N = WSOLA_FRAME
        self.Hs = WSOLA_HSYNTH
        self.D = WSOLA_DELTA

        self.win = _periodic_hann(self.N)

        # 输入环形缓冲（绝对样本寻址 a → in_ring[a % cap]）
        self.in_ring = np.zeros(_IN_CAP, dtype=np.float32)
        self.in_abs = 0            # 已喂入总样本数
        self.an_abs = 0.0          # 浮点分析指针（输入域）
        self.n_frames = 0          # 已合成帧数
        self.template = np.zeros(self.Hs, dtype=np.float32)  # 前帧尾部模板
        self.acc = np.zeros(self.N, dtype=np.float64)        # OLA 累加器

        # 伸缩输出环形缓冲
        self.ring = np.zeros(WSOLA_RING, dtype=np.float32)
        self.w_abs = 0             # 已定稿写入的总样本数
        self.r_abs = -1.0          # 读指针；-1 表示尚未启动

        self._offs = np.arange(-self.D, self.D + 1, WSOLA_STEP, dtype=np.int64)
        self._span = np.arange(self.Hs, dtype=np.int64)

    # ---------- 内部工具 ----------

    def _feed(self, x: np.ndarray) -> None:
        pos = self.in_abs % _IN_CAP
        end = pos + x.size
        if end <= _IN_CAP:
            self.in_ring[pos:end] = x
        else:
            f = _IN_CAP - pos
            self.in_ring[pos:] = x[:f]
            self.in_ring[: end - _IN_CAP] = x[f:]
        self.in_abs += x.size

    def _gather_in(self, start: int, n: int) -> np.ndarray:
        idx = (start + np.arange(n, dtype=np.int64)) % _IN_CAP
        return self.in_ring[idx]

    def _stretch_ready_frames(self, beta: float, search: bool) -> None:
        """把所有"分析窗已完整（含搜索余量）"的帧做完 OLA 并定稿 Hs。"""
        N, Hs, D = self.N, self.Hs, self.D
        ha = Hs / max(beta, 0.05)

        while self.an_abs + D + N <= self.in_abs:
            c = int(round(self.an_abs))
            # 环形有效性：候选起点 c-D 不得早于已滑出缓冲的数据
            c = max(c, self.in_abs - _IN_CAP + D)

            if search and self.n_frames > 0:
                starts = c + self._offs                       # (33,)
                idx = (starts[:, None] + self._span[None, :]) % _IN_CAP
                cands = self.in_ring[idx].astype(np.float64)  # (33, Hs)
                scores = cands @ self.template.astype(np.float64)
                k = int(self._offs[int(np.argmax(scores))])
            else:
                k = 0

            frame = self._gather_in(c + k, N).astype(np.float64)
            self.acc += frame * self.win                      # OLA

            # 定稿 acc[:Hs]（下一帧仅重叠后 Hs，前 Hs 已不再被触碰）
            seg = self.acc[:Hs]
            wp = self.w_abs % WSOLA_RING
            if wp + Hs <= WSOLA_RING:
                self.ring[wp : wp + Hs] = seg
            else:
                f = WSOLA_RING - wp
                self.ring[wp:] = seg[:f]
                self.ring[: Hs - f] = seg[f:]
            self.w_abs += Hs

            # 累加器左移 Hs，腾出下半窗
            self.acc[:Hs] = self.acc[Hs:]
            self.acc[Hs:] = 0.0

            self.template = frame[N - Hs :].astype(np.float32)
            self.an_abs += ha
            self.n_frames += 1

    # ---------- 主入口 ----------

    def process(self, x: np.ndarray, beta: float, search: bool) -> np.ndarray:
        """喂入一块 (480,) float32，返回音调搬移后的 (480,) float32。"""
        self._feed(x)
        self._stretch_ready_frames(beta, search)

        out = np.zeros(BLOCK, dtype=np.float32)

        # 读指针启动：等伸缩缓存攒够初始间隔再开始读（约几帧的启动瞬态）
        if self.r_abs < 0.0:
            if self.w_abs >= RESAMPLE_PRIME_LAG + 8:
                self.r_abs = float(self.w_abs - RESAMPLE_PRIME_LAG - 8)
            else:
                return out

        # ---- 每块速率控制（稳定优先：永不越界读） ----
        avail = self.w_abs - self.r_abs
        need = BLOCK * beta + 8
        rate = beta
        if avail < need:
            # 可用量不足（β 突升后缓冲偏薄）→ 限速读取，10ms 内音调微降、无爆音
            rate = max(0.25 * beta, (avail - 8) / BLOCK)
        elif avail > 2.5 * max(RESAMPLE_PRIME_LAG, need):
            # 积压过多（β 突降后缓冲变厚）→ 5% 微升速追赶，音色无感知
            rate = beta * 1.05

        base = self.r_abs
        pos_f = base + np.arange(BLOCK, dtype=np.float64) * rate
        pos = np.floor(pos_f).astype(np.int64)
        t = pos_f - pos

        # Catmull-Rom 四点插值（越界点用邻点钳制，仅启动瞬间可能出现）
        i0 = (pos - 1) % WSOLA_RING
        i1 = pos % WSOLA_RING
        i2 = (pos + 1) % WSOLA_RING
        i3 = (pos + 2) % WSOLA_RING
        p0 = self.ring[i0].astype(np.float64)
        p1 = self.ring[i1].astype(np.float64)
        p2 = self.ring[i2].astype(np.float64)
        p3 = self.ring[i3].astype(np.float64)
        clamp_lo = pos < 1
        if clamp_lo.any():
            p0[clamp_lo] = p1[clamp_lo]
        clamp_hi = (pos + 2) > (self.w_abs - 1)
        if clamp_hi.any():
            p3[clamp_hi] = p2[clamp_hi]

        tt = t * t
        out = 0.5 * (
            2.0 * p1
            + (-p0 + p2) * t
            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * tt
            + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * tt * t
        )

        self.r_abs = base + rate * BLOCK
        return out.astype(np.float32)
