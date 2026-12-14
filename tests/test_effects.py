"""Verify effect behavior with controlled signals independently of file rendering."""
import numpy as np
import pytest

from backend.config import BLOCK, FS, LIMITER_CEIL
from backend.dsp.effects import BreathNoise, RingModulator, ShelfFilter, SoftLimiter


def test_ring_phase_is_continuous_when_enabled_after_bypass():
    effect = RingModulator()
    x = np.ones(BLOCK, np.float32) * 0.2
    np.testing.assert_array_equal(effect.process(x, 0), x)
    expected = x * np.sin(2 * np.pi * 50 * (np.arange(BLOCK) + BLOCK) / FS)
    np.testing.assert_allclose(effect.process(x, 1), expected, atol=1e-7)


def test_breath_only_changes_active_blocks_and_is_repeatable():
    x = np.ones(BLOCK, np.float32) * 0.1
    first, second = BreathNoise(), BreathNoise()
    np.testing.assert_array_equal(first.process(x, 0.3, False), x)
    np.testing.assert_array_equal(first.process(x, 0, True), x)
    actual = first.process(x, 0.3, True)
    assert np.isfinite(actual).all() and not np.array_equal(actual, x)
    np.testing.assert_array_equal(actual, second.process(x, 0.3, True))


@pytest.mark.parametrize("kind,frequency,gain", [("high", 10000, 6), ("low", 50, -6)])
def test_shelf_gain_and_zero_bypass(kind, frequency, gain):
    effect = ShelfFilter(kind)
    t = np.arange(FS) / FS
    x = (0.1 * np.sin(2 * np.pi * frequency * t)).astype(np.float32)
    y = np.concatenate([effect.process(b, gain) for b in x.reshape(-1, BLOCK)])
    ratio = np.std(y[-FS//2:]) / np.std(x[-FS//2:])
    assert abs(20 * np.log10(ratio) - gain) < 0.3
    np.testing.assert_array_equal(effect.process(x[:BLOCK], 0), x[:BLOCK])


def test_limiter_ceiling_with_changing_levels_and_gains():
    effect = SoftLimiter()
    for amplitude, gain in [(2, 2), (0.3, 1), (0.8, 1), (0, 2), (5, 2)]:
        x = np.linspace(-amplitude, amplitude, BLOCK).astype(np.float32)
        y, clipping = effect.process(x, gain)
        assert np.isfinite(y).all()
        assert np.max(np.abs(y)) <= LIMITER_CEIL + 1e-7
        assert isinstance(clipping, bool)
