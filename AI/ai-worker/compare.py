"""Lines up a suspect file with its original and measures tempo, pitch, cuts and replaced parts.

This is signal processing without a trained model: find the pitch shift, undo it, find which moments belong together
(alignment.py), and then look where the two do not match."""

from dataclasses import dataclass

import librosa
import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d

from alignment import Alignment, find_speed, line_up, similarity

SR = 22050
HOP = 512  # sound samples from one frame to the next
FPS = SR / HOP  # frames per second
BINS_PER_SEMITONE = 5
N_BINS = 7 * 12 * BINS_PER_SEMITONE  # seven octaves
MAX_SEMITONES = 8
SECOND = int(FPS)
QUARTER_SECOND = int(0.25 * FPS)
DIFFERENT_BELOW = 0.45  # a part with less in common than this was replaced
EDGE_BELOW = 0.6  # the limit for finding where exactly a replaced part starts and ends
MIN_DIFFERENT_SEC = 1.0
MIN_CUT_SEC = 0.3


@dataclass(frozen=True)
class Cut:
    at: float  # seconds in the suspect
    missing: float  # seconds of the original that were left out here; below 0: something was added


@dataclass(frozen=True)
class Comparison:
    tempo_ratio: float  # above 1: the suspect is faster
    pitch_semitones: float
    different: list[tuple[float, float]]  # start and end in seconds of the replaced parts in the suspect
    cuts: list[Cut]
    similarity: float  # 0 to 1


def pitch_spectrum(sound: np.ndarray) -> np.ndarray:
    """A row for every frame, a column for every fifth of a semitone. So a pitch shift only moves everything sideways.

    The tone colour is taken out, so that an equaliser does not disturb the comparison."""
    size = np.abs(librosa.cqt(sound, sr=SR, hop_length=HOP, n_bins=N_BINS, bins_per_octave=12 * BINS_PER_SEMITONE,
                              tuning=0.0, filter_scale=0.8))
    decibels = librosa.amplitude_to_db(size, ref=1.0, amin=1e-5).T
    tone_colour = gaussian_filter1d(decibels, 12 * BINS_PER_SEMITONE / 4, axis=-1)
    return np.maximum(decibels - tone_colour, 0)


def move_sideways(spectrum: np.ndarray, bins: int) -> np.ndarray:
    moved = np.zeros_like(spectrum)
    if bins >= 0:
        moved[..., bins:] = spectrum[..., :spectrum.shape[-1] - bins]
    else:
        moved[..., :bins] = spectrum[..., -bins:]
    return moved


def top_between(values: np.ndarray, i: int) -> float:
    """Where exactly the peak is, as a part of a step away from i. Draws a parabola through the three highest values."""
    if not 0 < i < len(values) - 1:
        return 0.0
    left, top, right = values[i - 1:i + 2]
    bend = left - 2 * top + right
    return float(0.5 * (left - right) / bend) if bend else 0.0


def likely_pitch_shifts(original: np.ndarray, suspect: np.ndarray) -> list[float]:
    """The three sideways moves that make the average spectra fit best, in bins."""
    average_a, average_b = original.mean(axis=0), suspect.mean(axis=0)
    limit = MAX_SEMITONES * BINS_PER_SEMITONE
    moves = np.arange(-limit, limit + 1)
    fit = np.array([np.corrcoef(move_sideways(average_a, k)[limit:-limit], average_b[limit:-limit])[0, 1] for k in moves])
    peaks = [i for i in range(1, len(fit) - 1) if fit[i] >= fit[i - 1] and fit[i] >= fit[i + 1]]
    if not peaks:
        peaks = [int(fit.argmax())]
    peaks.sort(key=lambda i: -fit[i])
    return [float(moves[i] + top_between(fit, i)) for i in peaks[:3]]


def sound_in_common(a: np.ndarray, b: np.ndarray, frames: int) -> np.ndarray:
    """How much of one sound is also in the other, averaged over some frames.

    It is measured against the smaller sound: after adding or removing an instrument the rest is still in common, but
    after replacing a part it is not."""
    both = uniform_filter1d(np.minimum(a, b).sum(axis=1), frames)
    all_a = uniform_filter1d(a.sum(axis=1), frames)
    all_b = uniform_filter1d(b.sum(axis=1), frames)
    return both / (np.minimum(all_a, all_b) + 1e-9)


def stretches(marked: np.ndarray) -> list[tuple[int, int]]:
    """Start and end of every run of True values."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], marked.astype(int), [0]])))
    return list(zip(edges[::2], edges[1::2], strict=True))


def find_replaced(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Marks the frames of replaced parts: found with a calm average, their edges with a quicker one."""
    replaced = sound_in_common(a, b, SECOND) < DIFFERENT_BELOW
    around = sound_in_common(a, b, QUARTER_SECOND) < EDGE_BELOW
    result = replaced.copy()
    for start, end in stretches(replaced | around):
        if replaced[start:end].any():
            result[start:end] = True
    return result


def average_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """For every frame, how alike the second around it is in both files, 0 to 1."""
    together = uniform_filter1d((a * b).sum(axis=1), SECOND)
    alone = uniform_filter1d((a**2).sum(axis=1), SECOND) * uniform_filter1d((b**2).sum(axis=1), SECOND)
    return together / np.sqrt(alone + 1e-9)


def is_quiet(sound: np.ndarray) -> np.ndarray:
    """Marks the frames that are nearly silent. Differences there mean nothing."""
    level = librosa.feature.rms(y=sound, frame_length=2048, hop_length=HOP)[0]
    decibels = librosa.amplitude_to_db(level, amin=1e-5, ref=1.0)
    return uniform_filter1d(decibels, SECOND) < decibels.max() - 50


def long_parts(different: np.ndarray) -> list[tuple[float, float]]:
    """Start and end in seconds of the marked parts that are long enough to count."""
    parts = [(start / FPS, end / FPS) for start, end in stretches(different)]
    return [(round(float(start), 2), round(float(end), 2)) for start, end in parts if end - start >= MIN_DIFFERENT_SEC]


def find_cuts(alignment: Alignment, original_frames: int, suspect_frames: int) -> list[Cut]:
    """Between two pieces, at the start and at the end: did the original move on further than the suspect?"""
    if not alignment.pieces:
        return []
    ratio = alignment.ratio
    cuts = []
    end, end_in_original = 0, 0.0  # where the piece before ended, in both files
    gaps = [(p.start, ratio * p.start + p.offset, p.end, ratio * p.end + p.offset) for p in alignment.pieces]
    gaps.append((suspect_frames, float(original_frames), 0, 0.0))  # the end of both files
    for start, start_in_original, next_end, next_end_in_original in gaps:
        missing = start_in_original - end_in_original - ratio * (start - end)
        cuts.append(Cut(round(end / FPS, 2), round(float(missing) / FPS, 2)))
        end, end_in_original = next_end, next_end_in_original
    return [cut for cut in cuts if abs(cut.missing) >= MIN_CUT_SEC]


def compare(original: np.ndarray, suspect: np.ndarray) -> tuple[Comparison, Alignment]:
    """Both sounds are mono at the rate SR."""
    spectrum_a, spectrum_b = pitch_spectrum(original), pitch_spectrum(suspect)

    # undo every likely pitch shift and keep the one with which the files fit best
    best_fit = -np.inf
    for shift in likely_pitch_shifts(spectrum_a, spectrum_b):
        shifted = move_sideways(spectrum_a, round(shift))
        table = similarity(shifted, spectrum_b)
        ratio, fit = find_speed(table)
        if fit > best_fit:
            best_fit, best = fit, (shift, shifted, table, ratio)
    shift, spectrum_a, table, ratio = best
    alignment = line_up(spectrum_a, spectrum_b, table, ratio)

    # from here on, row i of `matching` belongs to frame i of the suspect
    positions = alignment.positions(len(spectrum_b))
    has_match = (positions >= 0) & (positions <= len(spectrum_a) - 1)
    matching = spectrum_a[np.where(has_match, np.round(positions), 0).astype(int)]
    different = (find_replaced(matching, spectrum_b) | ~has_match) & ~is_quiet(suspect)
    alike = average_similarity(matching, spectrum_b)[has_match]
    return Comparison(
        tempo_ratio=round(alignment.ratio, 4),
        pitch_semitones=round(shift / BINS_PER_SEMITONE, 2),
        different=long_parts(different),
        cuts=find_cuts(alignment, len(spectrum_a), len(spectrum_b)),
        similarity=round(float(np.median(alike)), 3) if len(alike) else 0.0,
    ), alignment
