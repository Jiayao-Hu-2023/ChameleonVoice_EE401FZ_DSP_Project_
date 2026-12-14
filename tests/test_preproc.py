"""预处理 / VAD 单元测试（规格 5.1）。"""
import numpy as np

from backend.dsp.preproc import DCBlocker, HighPass, NoiseGate, VAD, energy_db, is_silent_block
from conftest import BLOCK, harmonic_tone, iter_blocks


def test_dc_blocker_removes_dc():
    """直流被滤除、交流分量保留。泄漏系数 0.9995 → 时间常数 ≈ 2000 样本(42ms)。"""
    dc = DCBlocker()
    x = (0.5 + 0.1 * np.sin(2 * np.pi * 200 * np.arange(48000) / 48000)).astype(np.float32)
    # 200Hz @48kHz：480 样本恰为 2 个整周期，尾块均值无周期泄漏干扰
    out = np.concatenate([dc.process(b) for b in iter_blocks(x)])
    tail = out[-BLOCK:]
    assert abs(np.mean(tail)) < 1e-3                     # 直流分量归零
    assert abs(np.std(tail) - 0.1 / np.sqrt(2)) < 0.02   # 交流幅值保留


def test_dc_blocker_state_continuity():
    """跨块状态保持：恒定阶跃在 ~40 块（0.9995^19200 ≈ e^-9.6）后衰减到零。"""
    dc = DCBlocker()
    step = np.ones(BLOCK, np.float32) * 0.8
    out = np.concatenate([dc.process(step) for _ in range(40)])
    assert np.max(np.abs(out[-BLOCK:])) < 1e-3


def test_energy_db_and_silence_gate():
    assert energy_db(np.zeros(BLOCK, np.float32)) < -110.0
    assert is_silent_block(np.zeros(BLOCK, np.float32))
    assert not is_silent_block(harmonic_tone(150, 0.02, amp=0.2)[:BLOCK])


def test_vad_silence_to_speech():
    vad = VAD()
    noise = (np.random.default_rng(7).standard_normal(20 * BLOCK) * 1e-5).astype(np.float32)
    for blk in iter_blocks(noise):
        assert not vad.update(energy_db(blk))
    tone = harmonic_tone(150, 0.1, amp=0.15)
    voiced_seq = [vad.update(energy_db(blk)) for blk in iter_blocks(tone)]
    assert all(voiced_seq)                               # 有声立即触发
    silence = np.zeros(10 * BLOCK, np.float32)
    seq = [vad.update(energy_db(blk)) for blk in iter_blocks(silence)]
    assert not seq[-1]                                   # hangover 3 块后回落
    assert sum(seq) <= 4                                 # 保持时长受 hangover 限制


def test_highpass_removes_low_frequency_rumble():
    hp = HighPass()
    t = np.arange(48000) / 48000.0
    x = (0.2 * np.sin(2 * np.pi * 20 * t) + 0.05 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)
    y = np.concatenate([hp.process(b) for b in iter_blocks(x)])
    assert np.std(y[-BLOCK:]) < np.std(x[-BLOCK:])


def test_noise_gate_reduces_unvoiced_blocks_without_hard_zero():
    gate = NoiseGate()
    x = np.ones(BLOCK, np.float32) * 0.01
    # At 200 ms, 2.5 release time constants have elapsed.
    gains = np.array([gate.process(x, False)[0] / x[0] for _ in range(80)])
    np.testing.assert_allclose(gains[19], 0.03 + 0.97 * np.exp(-2.5), rtol=1e-5)
    assert np.all(np.diff(gains) < 0)
    np.testing.assert_allclose(gains[-1], 0.03, atol=0.00005)
    assert gate.process(x, True)[0] > 0.85 * x[0]
