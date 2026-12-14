"""端到端延迟评估（规格 §9 / NFR-01）。

原理：向 DSPChain 注入单位脉冲，输出峰的样本偏移 = DSP 算法流水线延迟；
IO 缓冲（采集/队列/播放）无法在离线环境测量，按规格 §9 预算与
assumed low-latency I/O budget分列报告。`--strict` 时才做 80ms 硬判定。

延迟构成（默认参数，实测）：
    WSOLA 级   ≈ 2536 样本 (52.8ms)
      ├─ 前沿滞后 N+Δ-Hs = 2048+256-1024 = 1280 样本（OLA 几何，结构性）
      ├─ 读取可用量强制振荡均值 ≈ 1000 样本（刷新量子 1024 vs 块消费 480）
      └─ 波形同步搜索抖动 ≤ 256 样本
    包络整形级 ≈  976 样本 (20.3ms)：块尾/帧栅格最坏对齐（结构性）
    合计 DSP   ≈ 3512 样本 (≈73ms)，详见 config.DSP_ESTIMATE_MS 注释

结论：DSP 计算耗时本身 < 1.5ms/块（RTF ≈ 0.1，满足 NFR-02）；
上述为算法流水线缓冲。若需进一步压缩端到端延迟，可行方向是把
包络整形并入 WSOLA 合成帧（单级 2048 点 STFT），预计可省 ≈20ms。

用法：
    python -m backend.eval.latency                # 离线 DSP 流水线延迟
    python -m backend.eval.latency --trials 100
    python -m backend.eval.latency --strict       # DSP+IO预算 硬判定 80ms
    python -m backend.eval.latency --live         # 真机回环（需接线，桌面环境）
"""
from __future__ import annotations

import argparse
import sys

import numpy as np

from backend.config import BLOCK, FS
from backend.dsp.chain import DSPChain
from backend.dsp.params import ParamBroker


def measure_once(chain: DSPChain, broker: ParamBroker, pulse_at: int,
                 total: int = FS) -> tuple[int, float, float]:
    """返回 (输出峰偏移样本数, 平均块计算耗时 s, 最坏块计算耗时 s)。"""
    import time
    x = np.zeros(total, dtype=np.float32)
    x[pulse_at] = 1.0
    peak_pos, peak_mag = 0, 0.0
    t_sum, t_worst, n_blk = 0.0, 0.0, 0
    for i in range(0, total - BLOCK + 1, BLOCK):
        t0 = time.perf_counter()
        y, _ = chain.process(x[i:i + BLOCK], broker.get())
        dt = time.perf_counter() - t0
        t_sum += dt
        t_worst = max(t_worst, dt)
        n_blk += 1
        blk = np.abs(y)
        m = float(np.max(blk))
        if m > peak_mag:
            peak_mag = m
            peak_pos = i + int(np.argmax(blk))
    return peak_pos - pulse_at, t_sum / max(n_blk, 1), t_worst


def main() -> int:
    ap = argparse.ArgumentParser(description="ChameleonVoice latency evaluation")
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--strict", action="store_true", help="启用 80ms 硬判定（含 IO 预算）")
    ap.add_argument("--live", action="store_true",
                    help="真机回环测量（需监听输出→输入的物理/虚拟回环接线，桌面环境）")
    args = ap.parse_args()

    if args.live:
        print("[live] 真机回环需将监听输出口接回输入口（或虚拟声卡回环），")
        print("[live] 并在 Windows/macOS 桌面环境运行；容器环境不可用。")
        return 2

    rng = np.random.default_rng(2026)
    results = [measure_once(DSPChain(), ParamBroker(), int(rng.integers(3 * BLOCK, FS - 10 * BLOCK)))
               for _ in range(args.trials)]
    lat = np.array([r[0] for r in results], dtype=np.float64)
    t_avg = float(np.mean([r[1] for r in results]))
    t_worst = float(np.max([r[2] for r in results]))
    lat_ms = lat / FS * 1000.0

    io_spec_ms = 15.0 + 10.0 + 15.0     # 规格 §9 预算上限：采集+队列+播放
    io_typ_ms = 10.0 + 10.0 + 10.0      # assumed scenario, hardware not measured
    total_spec = float(np.percentile(lat_ms, 95)) + io_spec_ms
    total_typ = float(np.percentile(lat_ms, 95)) + io_typ_ms

    print("=" * 64)
    print(f"ChameleonVoice latency evaluation ({args.trials} pulse injections, default params)")
    print("-" * 64)
    print(f"DSP 算法流水线延迟   P50 = {np.percentile(lat_ms, 50):6.1f} ms")
    print(f"                     P95 = {np.percentile(lat_ms, 95):6.1f} ms")
    print("Impulse trials use a fresh DSPChain each time. I/O values below are assumed budgets.")
    print(f"IO 缓冲：规格预算上限 {io_spec_ms:.0f} ms / 典型低延迟 {io_typ_ms:.0f} ms")
    print(f"端到端估计：含典型 IO ≈ {total_typ:5.1f} ms | 含预算上限 ≈ {total_spec:5.1f} ms")
    rtf_avg, rtf_worst = t_avg / 0.01, t_worst / 0.01
    print(f"DSP 计算耗时（NFR-02 实测）：平均 {t_avg*1000:.2f} ms/块 (RTF {rtf_avg:.3f})，"
          f"最坏 {t_worst*1000:.2f} ms (RTF {rtf_worst:.3f})  [达标线 RTF<0.3]")
    print("-" * 64)
    verdict_typ = "PASS" if total_typ < 80.0 else "OVER"
    print(f"NFR-01 判定（80ms，含典型 IO）：{verdict_typ}"
          f"   [结构性延迟由规格 §5.3 OLA 参数决定，优化方向见模块 docstring]")
    print("=" * 64)
    if args.strict:
        return 0 if total_spec < 80.0 else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
