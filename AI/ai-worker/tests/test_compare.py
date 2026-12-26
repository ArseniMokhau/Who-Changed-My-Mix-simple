"""Lining up and comparing two files."""

import librosa
import numpy as np
import pytest
from conftest import notes

from compare import SR, Comparison, compare


def comparison_of(original: np.ndarray, suspect: np.ndarray) -> Comparison:
    return compare(original, suspect)[0]


@pytest.fixture(scope="module")
def original() -> np.ndarray:
    return notes(SR, 16, seed=1)


def test_the_same_file_has_no_changes(original: np.ndarray) -> None:
    result = comparison_of(original, original)

    assert result.tempo_ratio == pytest.approx(1.0, abs=0.001)
    assert result.pitch_semitones == pytest.approx(0.0, abs=0.05)
    assert result.different == [] and result.cuts == []


def test_a_tempo_change(original: np.ndarray) -> None:
    result = comparison_of(original, librosa.effects.time_stretch(original, rate=1.25))

    assert (result.tempo_ratio, result.pitch_semitones) == pytest.approx((1.25, 0.0), abs=0.05)


def test_a_pitch_change(original: np.ndarray) -> None:
    result = comparison_of(original, librosa.effects.pitch_shift(original, sr=SR, n_steps=-3))

    assert (result.tempo_ratio, result.pitch_semitones) == pytest.approx((1.0, -3.0), abs=0.05)


def test_playing_slower_changes_tempo_and_pitch(original: np.ndarray) -> None:
    result = comparison_of(original, librosa.resample(original, orig_sr=SR, target_sr=round(SR / 0.8)))

    assert result.tempo_ratio == pytest.approx(0.8, abs=0.01)
    assert result.pitch_semitones == pytest.approx(12 * np.log2(0.8), abs=0.1)


def test_a_replaced_part(original: np.ndarray) -> None:
    suspect = original.copy()
    suspect[6 * SR:10 * SR] = notes(SR, 16, seed=2)[6 * SR:10 * SR]

    (part,) = comparison_of(original, suspect).different

    assert part == pytest.approx((6.0, 10.0), abs=0.7)


def test_a_cut_is_not_a_tempo_change(original: np.ndarray) -> None:
    result = comparison_of(original, np.concatenate([original[:6 * SR], original[9 * SR:]]))

    assert result.tempo_ratio == pytest.approx(1.0, abs=0.001)
    assert result.different == []
    (cut,) = result.cuts
    assert (cut.at, cut.missing) == pytest.approx((6.0, 3.0), abs=0.4)


def test_a_repeated_part_makes_the_suspect_longer(original: np.ndarray) -> None:
    result = comparison_of(original, np.concatenate([original[:9 * SR], original[5 * SR:]]))

    assert result.tempo_ratio == pytest.approx(1.0, abs=0.001)
    assert [round(cut.missing) for cut in result.cuts] == [-4]


def test_cuts_at_both_ends(original: np.ndarray) -> None:
    cuts = comparison_of(original, original[2 * SR:13 * SR]).cuts

    assert [cut.missing for cut in cuts] == pytest.approx([2.0, 3.0], abs=0.1)


def test_a_part_pasted_over_another_is_replaced_and_not_cut(original: np.ndarray) -> None:
    suspect = original.copy()
    suspect[:4 * SR] = original[9 * SR:13 * SR]

    result = comparison_of(original, suspect)

    assert result.cuts == []
    assert result.different == [pytest.approx((0.0, 4.0), abs=0.5)]
