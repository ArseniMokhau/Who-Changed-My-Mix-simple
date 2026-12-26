"""Loudness as broadcasters measure it, in LUFS (the standard ITU-R BS.1770-4), for mono sound.

The sound is first filtered the way the head and the ear do it. Then the power of short blocks is averaged. Quiet blocks
do not count, so that a long silence does not make a song look quieter."""

import numpy as np
from scipy.signal import lfilter

BLOCK_SEC = 0.4
STEP_SEC = 0.1  # from one block to the next
LONG_BLOCK_SEC = 3.0  # for the loudness range
SILENCE_LUFS = -70.0


def filter_like_the_ear(sound: np.ndarray, sr: int) -> np.ndarray:
    """Two filters: one makes high sounds louder, one takes out very low ones. The standard lists their numbers for 48 kHz
    only. These formulas give the same filters for any rate."""
    k = np.tan(np.pi * 1681.974450955533 / sr)
    q = 0.7071752369554196
    high = 10 ** (3.999843853973347 / 20)
    middle = high**0.4996667741545416
    a0 = 1 + k / q + k * k
    b = [(high + middle * k / q + k * k) / a0, 2 * (k * k - high) / a0, (high - middle * k / q + k * k) / a0]
    a = [1.0, 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0]
    sound = lfilter(b, a, sound)

    k = np.tan(np.pi * 38.13547087602444 / sr)
    q = 0.5003270373238773
    a0 = 1 + k / q + k * k
    return lfilter([1.0, -2.0, 1.0], [1.0, 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0], sound)


def to_lufs(power: np.ndarray) -> np.ndarray:
    return -0.691 + 10 * np.log10(power + 1e-12)


def loud_blocks(sound: np.ndarray, sr: int, seconds: float) -> np.ndarray:
    """The power of all blocks of this length that are not silent."""
    sound = filter_like_the_ear(sound, sr)
    size, step = round(seconds * sr), round(STEP_SEC * sr)
    running_total = np.concatenate([[0.0], np.cumsum(sound.astype(np.float64) ** 2)])
    starts = np.arange(0, max(1, len(sound) - size + 1), step)
    ends = np.minimum(starts + size, len(sound))
    power = (running_total[ends] - running_total[starts]) / size
    return power[to_lufs(power) > SILENCE_LUFS]


def loudness(sound: np.ndarray, sr: int) -> float:
    """The loudness of the whole sound. Silence gives -70."""
    power = loud_blocks(sound, sr, BLOCK_SEC)
    if len(power) == 0:
        return SILENCE_LUFS
    counted = power[to_lufs(power) > to_lufs(power.mean()) - 10]
    return float(to_lufs(counted.mean()))


def loudness_range(sound: np.ndarray, sr: int) -> float:
    """The difference between loud and quiet passages (the standard EBU Tech 3342)."""
    power = loud_blocks(sound, sr, LONG_BLOCK_SEC)
    if len(power) == 0:
        return 0.0
    counted = to_lufs(power)[to_lufs(power) > to_lufs(power.mean()) - 20]
    quiet, loud = np.percentile(counted, [10, 95])
    return float(loud - quiet)


def crest_factor(sound: np.ndarray) -> float:
    """How far the peaks stand above the average level, in dB. Compression makes it smaller."""
    peak = np.abs(sound).max()
    average = np.sqrt(np.mean(sound.astype(np.float64) ** 2))
    return float(20 * np.log10((peak + 1e-9) / (average + 1e-9)))
