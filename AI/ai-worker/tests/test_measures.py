"""What each kind of change looks like in the measurements."""

import numpy as np
import pytest
from scipy.signal import fftconvolve

from measures import SEMITONES, SR, Change, leave_out, levels, match, measure


@pytest.fixture(scope="module")
def hits() -> np.ndarray:
    """Noise bursts that die away, two per second, some louder than others."""
    rng = np.random.default_rng(0)
    sound = np.zeros(12 * SR)
    half = SR // 2
    for start in range(0, len(sound) - SR, half):
        sound[start:start + half] += rng.uniform(0.05, 0.6) * rng.standard_normal(half) * np.exp(-np.arange(half) / 3000)
    return (0.3 * sound).astype(np.float32)


def change_between(a: np.ndarray, b: np.ndarray) -> Change:
    table_a, table_b = levels(a), levels(b)
    return measure(*match(table_a, table_b, np.arange(len(table_b), dtype=float), 0.0))


def test_a_volume_change_is_only_a_gain(hits: np.ndarray) -> None:
    result = change_between(hits, hits / 2)

    assert (result.gain_db, result.level_db) == pytest.approx((-6.02, -6.02), abs=0.05)
    assert max(result.eq_db, result.unexplained_db, abs(result.squeeze), abs(result.fill_db)) < 0.05


def test_an_equaliser_shows_in_the_tone_curve(hits: np.ndarray) -> None:
    spectrum = np.fft.rfft(hits)
    hz = np.fft.rfftfreq(len(hits), 1 / SR)
    result = change_between(hits, np.fft.irfft(np.where(hz > 4000, 2, 1) * spectrum, len(hits)))

    high, low = result.tone_db[SEMITONES > 8000].mean(), result.tone_db[SEMITONES < 1500].mean()
    assert high - low == pytest.approx(6.02, abs=0.5)
    assert result.unexplained_db < 0.2


def test_compression_turns_loud_moments_down(hits: np.ndarray) -> None:
    envelope = np.sqrt(np.convolve(hits**2, np.ones(400) / 400, "same")) + 1e-4
    result = change_between(hits, hits * np.minimum(1, (0.01 / envelope) ** 0.7))

    assert result.squeeze < -0.1
    assert result.squeeze_fit < -0.5


def test_reverb_fills_the_gaps(hits: np.ndarray) -> None:
    tail = np.random.default_rng(1).standard_normal(SR) * np.exp(-np.arange(SR) / 12000) * 0.01
    result = change_between(hits, hits + fftconvolve(hits, tail)[:len(hits)])

    assert result.fill_db > 3


def test_undoes_a_pitch_shift() -> None:
    time = np.arange(4 * SR) / SR
    low, high = (levels(0.1 * np.sin(2 * np.pi * hz * time)) for hz in (440, 440 * 2 ** (3 / 12)))

    moved, there = match(low, high, np.arange(len(high), dtype=float), 3.0)

    assert moved[50].argmax() == there[50].argmax()


def test_moments_around_a_cut_are_not_used() -> None:
    used = np.isfinite(leave_out(np.arange(430.0), [(5.0, 5.0)]))

    assert not used[215]  # 5 s
    assert used[:180].all()
