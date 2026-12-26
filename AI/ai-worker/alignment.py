"""Finds which moment of the original every moment of the suspect comes from.

The speed is the same everywhere, but the suspect may jump: forwards where something was cut out, back where
something is repeated, and to nowhere at all where a part was replaced.

First everything is done roughly, on moments of about 0.1 s. Then the result is made exact with the starts of the
notes. A "frame" is one row of a spectrogram, about 0.02 s. A "moment" is POOL frames averaged together."""

from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from scipy.ndimage import gaussian_filter1d

POOL = 4  # frames in one moment
CHUNK = 64  # moments whose speed is measured together, about 6 s
MAX_CHUNKS = 24  # spread over the song, so long songs do not take longer
RATIOS = np.geomspace(0.5, 2.0, 141)  # the speeds that are tried, 1 % apart
SMOOTH = 11  # moments, about 1 s
NO_MATCH = 0.3  # less alike than this: the moment has no counterpart
JUMP_COST = 15.0  # a jump must improve the match by as much as 15 moments of perfect similarity
MIN_JUMP = 12  # frames, about 0.3 s; smaller jumps only come from an inexact speed


@dataclass(frozen=True)
class Piece:
    """Frames `start` to `end` of the suspect. Frame i of them is frame ratio * i + offset of the original."""

    start: int
    end: int
    offset: float


@dataclass(frozen=True)
class Alignment:
    ratio: float  # above 1: the suspect is faster
    pieces: list[Piece]

    def positions(self, frames: int) -> np.ndarray:
        """The frame of the original for every frame of the suspect, NaN where there is none."""
        found = np.full(frames, np.nan)
        for piece in self.pieces:
            found[piece.start:piece.end] = self.ratio * np.arange(piece.start, piece.end) + piece.offset
        return found


def average_moments(spectrum: np.ndarray) -> np.ndarray:
    """Averages every POOL frames."""
    if len(spectrum) < POOL:
        return spectrum.mean(axis=0, keepdims=True)
    count = len(spectrum) // POOL
    return spectrum[:count * POOL].reshape(count, POOL, -1).mean(axis=1)


def to_length_one(rows: np.ndarray) -> np.ndarray:
    return rows / (np.linalg.norm(rows, axis=1, keepdims=True) + 1e-9)


def similarity(original: np.ndarray, suspect: np.ndarray) -> np.ndarray:
    """A table: how alike every moment of the suspect (rows) is to every moment of the original (columns), 0 to 1."""
    return to_length_one(average_moments(suspect)) @ to_length_one(average_moments(original)).T


def find_speed(similar: np.ndarray) -> tuple[float, float]:
    """The speed at which chunks of the suspect fit best anywhere in the original, and how well they fit."""
    rows, columns = similar.shape
    size = min(CHUNK, rows)
    count = min(MAX_CHUNKS, max(1, 2 * rows // size - 1))
    starts = np.unique(np.linspace(0, rows - size, count).astype(int))
    padded = np.pad(similar, ((0, 0), (0, 2 * size)))

    def fit(ratio: float) -> float:
        """Follows every chunk through the table, from every possible place in the original at once."""
        total = np.zeros((len(starts), columns))
        for step in range(size):
            shift = round(ratio * step)
            total += padded[starts + step, shift:shift + columns]
        best_places = total.max(axis=1)
        return float(best_places.mean() / size)

    rough = RATIOS[int(np.argmax([fit(ratio) for ratio in RATIOS]))]
    close = rough * np.linspace(0.99, 1.01, 9)
    fits = np.array([fit(ratio) for ratio in close])
    equally_good = close[fits >= fits.max() - 1e-4]  # several fit the same, because moments are long
    return float(equally_good.mean()), float(fits.max())


def follow_offsets(similar: np.ndarray, ratio: float) -> tuple[np.ndarray, np.ndarray]:
    """For every moment of the suspect (rows) and every possible offset (columns): how much better than NO_MATCH the two
    files fit there. Returns the offsets and the table. One more column at the end stands for "no counterpart"."""
    rows, columns = similar.shape
    offsets = np.arange(-int(np.ceil(ratio * rows)), columns)
    places = np.round(ratio * np.arange(rows)).astype(int)[:, None] + offsets[None]
    inside = (places >= 0) & (places < columns)
    fits = np.where(inside, np.take_along_axis(similar, places.clip(0, columns - 1), axis=1), -1.0)

    # a moving average over time, made from a running total
    running = np.cumsum(np.pad(fits, ((SMOOTH // 2 + 1, SMOOTH // 2), (0, 0)), mode="edge"), axis=0)
    smooth = (running[SMOOTH:] - running[:-SMOOTH]) / SMOOTH
    gain = np.where(inside, smooth - NO_MATCH, -1.0)
    return offsets, np.concatenate([gain, np.zeros((rows, 1))], axis=1)


def best_path(gain: np.ndarray, start_cost: np.ndarray, end_cost: np.ndarray) -> np.ndarray:
    """The column for every row that gives the highest total, when changing the column costs JUMP_COST.

    This is the Viterbi algorithm: going down the rows, remember for every column the best total so far and the column
    it came from. At the end, walk back up."""
    rows, columns = gain.shape
    total = gain[0] - start_cost
    came_from = np.zeros(gain.shape, dtype=np.int32)
    stay = np.arange(columns)
    for row in range(1, rows):
        best = int(total.argmax())
        after_jump = total[best] - JUMP_COST
        jump = after_jump > total
        came_from[row] = np.where(jump, best, stay)
        total = np.where(jump, after_jump, total) + gain[row]

    path = np.empty(rows, dtype=int)
    column = int((total - end_cost).argmax())
    for row in range(rows - 1, -1, -1):
        path[row] = column
        column = came_from[row, column]
    return path


def find_pieces(similar: np.ndarray, ratio: float) -> list[Piece]:
    """The stretches of the suspect that run along the original without a jump, in moments."""
    rows, columns = similar.shape
    offsets, gain = follow_offsets(similar, ratio)
    # a suspect that starts or ends at another place than the original has jumped too
    near = MIN_JUMP / POOL
    starts_elsewhere = np.append(np.abs(offsets) > near, True)
    ends_elsewhere = np.append(np.abs(ratio * rows + offsets - columns) > near, True)
    path = best_path(gain, JUMP_COST * starts_elsewhere, JUMP_COST * ends_elsewhere)

    edges = [0, *(np.flatnonzero(np.diff(path)) + 1), rows]
    pieces = []
    for start, end in pairwise(edges):
        if path[start] < len(offsets):  # otherwise this part has no counterpart
            pieces.append(Piece(int(start), int(end), float(offsets[path[start]])))
    return pieces


def join_pieces(pieces: list[Piece]) -> list[list[Piece]]:
    """Puts neighbours with nearly the same offset into one group."""
    groups: list[list[Piece]] = []
    for piece in pieces:
        if groups and abs(piece.offset - groups[-1][-1].offset) * POOL < MIN_JUMP:
            groups[-1].append(piece)
        else:
            groups.append([piece])
    return groups


def remove_detours(groups: list[list[Piece]], end_offset: float) -> list[list[Piece]]:
    """A jump that the next jump undoes is a replaced part and not two cuts. A neighbour takes such a group over.

    `end_offset` is the offset at which both files end together. At the start this offset is 0."""
    groups = list(groups)
    i = 0
    while i < len(groups) and len(groups) > 1:
        is_last = i + 1 == len(groups)
        before = groups[i - 1][-1].offset if i > 0 else 0.0
        after = end_offset if is_last else groups[i + 1][0].offset
        if abs(before - after) * POOL >= MIN_JUMP:
            i += 1
            continue
        start, end = groups[i][0].start, groups[i][-1].end
        if is_last:
            groups[i - 1] = [*groups[i - 1], Piece(start, end, before)]
        else:
            groups[i + 1] = [Piece(start, end, after), *groups[i + 1]]
        del groups[i]
    return groups


def note_starts(spectrum: np.ndarray) -> np.ndarray:
    """How much louder every frame is than the one before. High where a note starts."""
    louder = np.maximum(np.diff(spectrum, axis=0, prepend=spectrum[:1]), 0)
    return gaussian_filter1d(louder.mean(axis=1), 1.0)


def refine(notes_a: np.ndarray, notes_b: np.ndarray, first: float, last: float, keep_speed: bool) -> tuple[float, float]:
    """Moves the two ends of a line until the notes of both files start together. `notes_b` are the notes of the group in
    the suspect, `first` and `last` the frames of the original that belong to its ends."""
    share = np.linspace(0, 1, len(notes_b))
    frames = np.arange(len(notes_a))

    def fit(first: float, last: float) -> float:
        places = first + (last - first) * share
        inside = (places >= 0) & (places <= len(notes_a) - 1)
        if inside.sum() < max(3, len(share) / 2):
            return -1.0
        a, b = np.interp(places[inside], frames, notes_a), notes_b[inside]
        return float(np.corrcoef(a, b)[0, 1]) if a.std() * b.std() > 0 else -1.0

    # large steps first, then smaller ones around the best place
    for reach, step in ((8, 2.0), (2, 0.5), (0.5, 0.125)):
        moves = np.arange(-reach, reach + step / 2, step)
        if keep_speed:  # both ends move together
            tries = [(first + move, last + move) for move in moves]
        else:
            tries = [(first + move, last + other) for move in moves for other in moves]
        _, first, last = max((fit(a, b), a, b) for a, b in tries)
    return first, last


@dataclass(frozen=True)
class Line:
    """A group of pieces in frames: first and last frame in the suspect, and the matching ones in the original."""

    start: int
    end: int
    first: float
    last: float


def draw_line(group: list[Piece], ratio: float, suspect_frames: int) -> Line:
    """The straight line that fits all pieces of the group best."""
    start, end = group[0].start * POOL, group[-1].end * POOL
    if end > suspect_frames - 2 * POOL:
        end = suspect_frames
    moments = np.concatenate([np.arange(p.start, p.end) for p in group])
    places = np.concatenate([ratio * np.arange(p.start, p.end) + p.offset for p in group])
    middle = (POOL - 1) / 2  # a moment stands for the middle of its frames
    x, y = moments * POOL + middle, places * POOL + middle
    slope, offset = np.polyfit(x, y, 1) if len(x) > 2 else (ratio, float(y[0] - ratio * x[0]))
    return Line(start, end, slope * start + offset, slope * (end - 1) + offset)


def line_up(original: np.ndarray, suspect: np.ndarray, similar: np.ndarray, ratio: float) -> Alignment:
    """Finds the pieces and makes the speed and the offsets exact."""
    groups = join_pieces(find_pieces(similar, ratio))
    if not groups:
        return Alignment(ratio, [])
    rows, columns = similar.shape
    groups = remove_detours(groups, columns - ratio * rows)
    notes_a, notes_b = note_starts(original), note_starts(suspect)

    # the longest group decides the speed
    longest = max(groups, key=lambda group: group[-1].end - group[0].start)
    line = draw_line(longest, ratio, len(suspect))
    longest_first, last = refine(notes_a, notes_b[line.start:line.end], line.first, line.last, keep_speed=False)
    exact = float((last - longest_first) / max(1, line.end - 1 - line.start))

    # the others keep that speed and are only moved
    pieces = []
    for group in groups:
        line = draw_line(group, ratio, len(suspect))
        if group is longest:
            first = longest_first
        else:
            length = exact * (line.end - 1 - line.start)
            first = (line.first + line.last) / 2 - length / 2
            first, _ = refine(notes_a, notes_b[line.start:line.end], first, first + length, keep_speed=True)
        pieces.append(Piece(line.start, line.end, first - exact * line.start))
    return Alignment(exact, pieces)
