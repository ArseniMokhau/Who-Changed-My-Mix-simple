"""Measures what happened to one sound, the mix or an instrument, between two versions that are already lined up.

Every sound becomes a table of levels in dB: a row for every frame (0.02 s), a column for every semitone from 55 Hz to
16 kHz. The difference of two tables then shows
- a volume change: the same everywhere,
- an equaliser: the same at all times, but not at all pitches,
- compression: depends on how loud the moment is,
- reverb: fills the quiet moments after loud ones."""

from dataclasses import dataclass
from functools import cache

import librosa
import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d

SR = 44100
HOP = 1024
N_FFT = 4096
FPS = SR / HOP  # frames per second, the same as in compare.py, so both can use the same frame numbers
SEMITONES = 55 * 2 ** (np.arange(99) / 12)  # the pitch of every column in Hz
SECOND = round(FPS)
THREE_SECONDS = round(3 * FPS)
EDGE_SEC = 0.7  # left out before and after cuts and replaced parts
AUDIBLE_DB = 55  # what is this much quieter than the loudest part of the sound does not count


@dataclass(frozen=True)
class Change:
    """How one sound differs between two versions."""

    level_db: float  # its energy
    gain_db: float  # its volume: the middle of the tone curve
    tone_db: np.ndarray  # the tone curve: change of every semitone on top of the gain
    weight: np.ndarray  # how much sound there is in every semitone
    eq_db: float  # size of the tone curve
    unexplained_db: float  # what gain and tone curve do not explain
    squeeze: float  # below 0: loud moments were turned down, as by a compressor
    squeeze_fit: float  # how regularly this happened (correlation)
    fill_db: float  # how much louder quiet moments after loud ones became, as by reverb


@cache
def semitone_filters() -> np.ndarray:
    """Which frequencies of a spectrum belong to which semitone."""
    hz = librosa.fft_frequencies(sr=SR, n_fft=N_FFT)
    half_step = 2 ** (1 / 24)
    filters = np.array([(hz >= centre / half_step) & (hz < centre * half_step) for centre in SEMITONES], dtype=float)
    for row, centre in zip(filters, SEMITONES, strict=True):
        if not row.any():  # low semitones are closer together than the frequencies: take the nearest one
            row[np.argmin(np.abs(hz - centre))] = 1
    return filters


def to_db(power: np.ndarray) -> np.ndarray:
    return 10 * np.log10(power)


def to_power(decibels: np.ndarray) -> np.ndarray:
    return 10 ** (decibels / 10)


def levels(sound: np.ndarray) -> np.ndarray:
    """The table of levels of a sound."""
    power = np.abs(librosa.stft(sound, n_fft=N_FFT, hop_length=HOP)) ** 2
    return to_db(power.T @ semitone_filters().T + 1e-7)


def level_of_frames(table: np.ndarray) -> np.ndarray:
    """How loud every frame is, in dB."""
    return to_db(to_power(table).sum(axis=1))


def energy(table: np.ndarray) -> float:
    """How loud the whole sound is, in dB."""
    return float(to_db(to_power(table).sum(axis=1).mean()))


def shift_pitch(table: np.ndarray, semitones: float) -> np.ndarray:
    """Moves the columns. Between two whole semitones it mixes both neighbours."""
    source = np.arange(table.shape[1]) - semitones
    lower = np.floor(source).astype(int)
    part = source - lower
    last = table.shape[1] - 1
    return table[:, lower.clip(0, last)] * (1 - part) + table[:, (lower + 1).clip(0, last)] * part


def match(original: np.ndarray, suspect: np.ndarray, positions: np.ndarray,
          semitones: float) -> tuple[np.ndarray, np.ndarray]:
    """The matching frames of both tables, with the pitch shift undone.

    `positions` has the frame of the original for every frame of the suspect, NaN where nothing matches."""
    positions = positions[:len(suspect)]
    use = (positions >= 0) & (positions <= len(original) - 1)
    places = positions[use]
    before = np.floor(places).astype(int).clip(0, len(original) - 2)
    part = (places - before)[:, None]
    power = (1 - part) * to_power(original[before]) + part * to_power(original[before + 1])
    return shift_pitch(to_db(power), semitones), suspect[:len(positions)][use]


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values)
    running = np.cumsum(weights[order])
    return float(values[order][np.searchsorted(running, running[-1] / 2)])


def measure_squeeze(loud_a: np.ndarray, loud_b: np.ndarray) -> tuple[float, float]:
    """Compression: does the change of a moment depend on how loud it is compared with the seconds around it?"""
    loudness = loud_a - uniform_filter1d(loud_a, THREE_SECONDS)
    change = loud_b - loud_a
    change -= uniform_filter1d(change, THREE_SECONDS)
    squeeze = float((loudness * change).sum() / ((loudness**2).sum() + 1e-9))
    if loudness.std() * change.std() <= 1e-6:
        return squeeze, 0.0
    return squeeze, float(np.corrcoef(loudness, change)[0, 1])


def measure_fill(original: np.ndarray, louder: np.ndarray, rest: np.ndarray) -> float:
    """Reverb: how much was added where the original had just become quiet."""
    just_before = maximum_filter1d(original, SECOND // 2, axis=0, origin=SECOND // 4 - 1)
    fading = (just_before - original > 12) & (louder > louder.max() - 60)
    return float(rest[fading].mean()) if fading.sum() > 50 else 0.0


def measure(a: np.ndarray, b: np.ndarray) -> Change:
    """`a` and `b` are the matching frames of the original and the suspect."""
    level_db = energy(b) - energy(a)
    loud_a, loud_b = level_of_frames(a), level_of_frames(b)
    use = loud_a > np.percentile(loud_a, 95) - 30  # silent moments say nothing
    if use.sum() < SECOND:
        use = np.ones(len(a), dtype=bool)
    a, b, loud_a, loud_b = a[use], b[use], loud_a[use], loud_b[use]

    difference = b - a
    louder = np.maximum(a, b)
    weight = (np.clip(louder - (louder.max() - AUDIBLE_DB), 0, None) / AUDIBLE_DB) ** 2 + 1e-9
    semitone_weight = weight.sum(axis=0)

    # the usual change of every semitone; its middle is the gain, and what is left is the tone curve
    curve = np.array([weighted_median(d, w) for d, w in zip(difference.T, weight.T, strict=True)])
    gain = weighted_median(curve, semitone_weight)
    five = np.ones(5)  # smooth over five semitones
    tone = np.convolve(curve * semitone_weight, five, "same") / np.convolve(semitone_weight, five, "same") - gain
    rest = difference - curve

    squeeze, squeeze_fit = measure_squeeze(loud_a, loud_b)
    return Change(
        level_db=level_db,
        gain_db=gain,
        tone_db=tone,
        weight=semitone_weight,
        eq_db=float(np.sqrt(np.average(tone**2, weights=semitone_weight))),
        unexplained_db=float(np.average(np.abs(rest), weights=weight)),
        squeeze=squeeze,
        squeeze_fit=squeeze_fit,
        fill_db=measure_fill(a, louder, rest),
    )


def leave_out(positions: np.ndarray, parts: list[tuple[float, float]]) -> np.ndarray:
    """Takes out the frames around these parts (start and end in seconds), where two different sounds would be compared."""
    seconds = np.arange(len(positions)) / FPS
    kept = positions.copy()
    for start, end in parts:
        kept[(seconds > start - EDGE_SEC) & (seconds < end + EDGE_SEC)] = np.nan
    return kept
