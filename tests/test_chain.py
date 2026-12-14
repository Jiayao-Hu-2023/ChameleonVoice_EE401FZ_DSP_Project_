"""DSPChain 全链路测试（Phase 3）：直通一致性 / 机器人锁定 / 鲁棒性 / RTF。"""
import numpy as np

from backend.dsp.chain import DSPChain
from backend.dsp.params import PRESETS, ParamBroker, ParamSet
from backend.dsp.pitch import yin_f0
from conftest import BLOCK, harmonic_tone, iter_blocks


def _run_chain(x, param_factory):
    chain = DSPChain()
    outs = []
    for b in iter_blocks(x):
        y, tm = chain.process(b, param_factory())
        outs.append(y)
    return np.concatenate(outs)


def test_passthrough_keeps_f0():
    x = harmonic_tone(220.0, 1.0, amp=0.2, n_harm=3)
    y = _run_chain(x, ParamSet)                        # 默认参数 → 直通
    f0 = yin_f0(y[16000:18048])
    assert abs(f0 - 220.0) < 220.0 * 0.05, f0


def test_robot_f0_lock():
    """FR-04 / 5.5：220Hz 输入锁定至 110Hz，共振峰保持自然。"""
    x = harmonic_tone(220.0, 1.2, amp=0.2, n_harm=4)
    broker = ParamBroker()
    broker.update(f0_lock=110.0)
    y = _run_chain(x, broker.get)
    f0 = yin_f0(y[16000:18048])
    assert abs(f0 - 110.0) < 110.0 * 0.06, f0
    f0b = yin_f0(y[32000:34048])                       # 锁定必须"稳"
    assert abs(f0b - 110.0) < 110.0 * 0.08, f0b


def test_semitone_shift_via_chain():
    x = harmonic_tone(200.0, 1.0, amp=0.2, n_harm=3)
    y = _run_chain(x, lambda: ParamSet(semitones=5.0, formant_ratio=1.0))
    f0 = yin_f0(y[16000:18048])
    assert abs(f0 - 200.0 * 2 ** (5 / 12)) < 8.0, f0


def test_robustness_random_params_300_blocks():
    """300 块随机参数轰炸：不崩溃、输出有限、形状恒定（NFR-05）。"""
    rng = np.random.default_rng(11)
    chain = DSPChain()
    for i in range(300):
        p = ParamSet(
            semitones=float(rng.uniform(-12, 12)),
            formant_ratio=float(rng.uniform(0.8, 1.3)),
            wet_ratio=float(rng.uniform(0, 1)),
            voip_gain_db=float(rng.uniform(-12, 6)),
            monitor_gain_db=float(rng.uniform(-12, 6)),
            breath=float(rng.choice([0.0, 0.3])),
            ring_mod=float(rng.choice([0.0, 0.4])),
            f0_lock=float(rng.choice([0.0, 110.0, 180.0])),
        )
        x = (rng.standard_normal(BLOCK) * 0.08).astype(np.float32)
        y, tm = chain.process(x, p)
        assert y.shape == (BLOCK,)
        assert np.isfinite(y).all()
        assert 0.4 - 1e-6 <= tm["beta"] <= 2.5 + 1e-6 or tm["beta"] == 1.0


def test_rtf_budget():
    """NFR-02 抽样：DSP 计算耗时 < 3ms/块（RTF < 0.3）。"""
    import time
    chain = DSPChain()
    x = harmonic_tone(160.0, 0.5, amp=0.2, n_harm=4)
    p = ParamSet(**PRESETS["Female"])
    worst = 0.0
    for b in iter_blocks(x):
        t0 = time.perf_counter()
        chain.process(b, p)
        worst = max(worst, time.perf_counter() - t0)
    assert worst < 0.003, worst                        # 块级上限 3ms（宽松保险丝）
