"""Used by several tests. All sounds in the tests are generated."""

import numpy as np
import pytest

import report


@pytest.fixture
def fake_stems(monkeypatch: pytest.MonkeyPatch) -> None:
    """The real separation needs a large model. Here every stem is a quarter of the mix."""
    monkeypatch.setattr(report, "separate", lambda sound: dict.fromkeys(("drums", "bass", "other", "vocals"), sound / 4))


def notes(sr: int, seconds: int, seed: int = 0) -> np.ndarray:
    """Random plucked notes, a new one every quarter of a second."""
    rng = np.random.default_rng(seed)
    sound = np.zeros(seconds * sr)
    time = np.arange(sr) / sr
    for start in range(0, len(sound) - sr, sr // 4):
        hz = 110 * 2 ** (rng.integers(0, 36) / 12)
        note = sum(np.sin(2 * np.pi * hz * k * time) / k for k in range(1, 6))
        sound[start:start + sr] += rng.uniform(0.3, 1.0) * note * np.exp(-5 * time)
    return (0.3 * sound / np.abs(sound).max()).astype(np.float32)
