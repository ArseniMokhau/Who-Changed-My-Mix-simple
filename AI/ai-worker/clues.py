"""Turns the measurements of two versions into clues: numbers from which classify.py tells what was changed.

There are clues about the whole song, clues about each stem (instrument group), and clues about how different the two
versions are in total. The names of the clues are also in rules.json."""

from dataclasses import dataclass

import numpy as np

from compare import Comparison
from measures import Change

PRESENT_DB = -25.0  # a stem this far below the mix counts as silent; the separation always leaves a little
ABSENT_DB = -40.0  # the level of a stem is not followed further down
Clues = dict[str, float]


@dataclass(frozen=True)
class StemChange:
    before_db: float  # level against the mix in the original
    after_db: float  # and in the suspect
    change: Change

    @property
    def present(self) -> bool:
        """Can the stem be heard in both versions?"""
        return min(self.before_db, self.after_db) > PRESENT_DB


def level_in_mix(stem_db: float, mix_db: float) -> float:
    return max(stem_db - mix_db, ABSENT_DB)


def log_size(value: float) -> float:
    """On this scale a small difference counts when everything else is still."""
    return float(np.log2(max(value, 0.0) + 0.05))


def with_logs(clues: Clues, names: list[str]) -> Clues:
    """Adds a second clue on the log scale for each of the names."""
    return clues | {f"log_{name}": log_size(clues[name]) for name in names}


def middle(changes: list[Change], name: str) -> float:
    """The median of one measurement over several sounds."""
    return float(np.median([getattr(change, name) for change in changes]))


def own_tone(stem: Change, mix: Change) -> float:
    """How much the tone curve of a stem differs from that of the whole mix."""
    return float(np.sqrt(np.average((stem.tone_db - mix.tone_db) ** 2, weights=stem.weight)))


def tempo_change(comparison: Comparison) -> float:
    """Roughly in percent, and as large for faster as for slower."""
    return 100 * abs(float(np.log(comparison.tempo_ratio)))


def came_or_went(stems: dict[str, StemChange]) -> float:
    """The largest level change of a stem that is silent in one of the versions."""
    return max((abs(stem.after_db - stem.before_db) for stem in stems.values() if not stem.present), default=0.0)


def song_clues(comparison: Comparison, mix: Change, stems: dict[str, StemChange]) -> Clues:
    """Clues about changes of the whole song."""
    changes = [stem.change for stem in stems.values() if stem.present] or [mix]
    gains = [change.gain_db for change in changes]
    all_same_way = min(gains) * max(gains) > 0  # all louder, or all quieter
    clues = {
        "tempo": tempo_change(comparison),
        "pitch": abs(comparison.pitch_semitones),
        "cut": max((abs(cut.missing) for cut in comparison.cuts), default=0.0),
        "replaced": max((end - start for start, end in comparison.different), default=0.0),
        "gain": abs(mix.gain_db),
        "stems_gain": abs(middle(changes, "gain_db")),
        "shared_gain": min(abs(gain) for gain in gains) if all_same_way else 0.0,
        "gain_spread": max(gains) - min(gains),
        "eq": mix.eq_db,
        "stems_eq": middle(changes, "eq_db"),
        "own_tone": max(own_tone(change, mix) for change in changes),
        "unexplained": mix.unexplained_db,
        "squeeze": -mix.squeeze,
        "squeeze_fit": -mix.squeeze_fit,
        "stems_squeeze": -middle(changes, "squeeze"),
        "stems_squeeze_fit": -middle(changes, "squeeze_fit"),
        "fill": mix.fill_db,
        "stems_fill": middle(changes, "fill_db"),
        "least_fill": min(change.fill_db for change in changes),
        "stem_came_or_went": came_or_went(stems),
    }
    return with_logs(clues, ["tempo", "pitch", "cut", "replaced", "gain", "stems_gain", "gain_spread", "eq", "stems_eq",
                             "own_tone", "unexplained", "squeeze", "stems_squeeze", "fill", "stems_fill", "least_fill"])


def compare_with_others(me: Change, others: list[Change], mix: Change) -> Clues:
    """How this stem differs from the middle of the other stems, and from the strongest of them (`..._lead`)."""
    usual_gain = middle(others, "gain_db")
    gain = abs(me.gain_db - usual_gain)
    tone = own_tone(me, mix)
    noise = log_size(me.unexplained_db)

    def lead(mine: float, theirs: list[float]) -> float:
        return log_size(mine) - log_size(max(theirs))

    return {
        "gain": gain,
        "level": abs(me.level_db - middle(others, "level_db")),
        "own_tone": tone,
        "eq": me.eq_db,
        "fill": me.fill_db,
        "unexplained": me.unexplained_db,
        "eq_above": me.eq_db - middle(others, "eq_db"),
        "fill_above": me.fill_db - middle(others, "fill_db"),
        "unexplained_above": me.unexplained_db - middle(others, "unexplained_db"),
        "gain_lead": lead(gain, [abs(other.gain_db - usual_gain) for other in others]),
        "tone_lead": lead(tone, [own_tone(other, mix) for other in others]),
        "eq_lead": lead(me.eq_db, [other.eq_db for other in others]),
        "fill_lead": lead(me.fill_db, [other.fill_db for other in others]),
        "unexplained_lead": lead(me.unexplained_db, [other.unexplained_db for other in others]),
        "tone_to_noise": log_size(tone) - noise,
        "gain_to_noise": log_size(gain) - noise,
        "fill_to_noise": log_size(me.fill_db) - noise,
        "gain_to_tone": log_size(gain) - log_size(tone),
        "compared": 1.0,
    }


NOT_COMPARED = dict.fromkeys(
    ["gain", "level", "own_tone", "eq", "fill", "unexplained", "eq_above", "fill_above", "unexplained_above", "gain_lead",
     "tone_lead", "eq_lead", "fill_lead", "unexplained_lead", "tone_to_noise", "gain_to_noise", "fill_to_noise",
     "gain_to_tone", "compared"], 0.0)


def stem_clues(name: str, comparison: Comparison, mix: Change, stems: dict[str, StemChange]) -> Clues:
    """Clues about a change of this stem alone."""
    stem = stems[name]
    others = [other.change for other_name, other in stems.items() if other_name != name and other.present]
    nearly_silent = PRESENT_DB + 8
    clues = {
        "before": stem.before_db,
        "after": stem.after_db,
        "came": max(0.0, stem.after_db - stem.before_db) if stem.before_db < nearly_silent else 0.0,
        "went": max(0.0, stem.before_db - stem.after_db) if stem.after_db < nearly_silent else 0.0,
        "tempo_or_pitch": min(tempo_change(comparison), 5) + 2 * min(abs(comparison.pitch_semitones), 2),
        "stem_came_or_went": came_or_went(stems),
        "others_unexplained": middle(others or [mix], "unexplained_db"),
    }
    clues |= compare_with_others(stem.change, others, mix) if stem.present and others else NOT_COMPARED
    return with_logs(clues, ["gain", "level", "own_tone", "eq", "fill", "unexplained", "others_unexplained", "tempo_or_pitch"])


def total_clues(song: Clues, stems: dict[str, Clues]) -> Clues:
    """How different two versions are as a whole, whatever the change is."""
    clues = {name: value for name, value in song.items() if not name.startswith("log_")}
    for name in ("gain", "own_tone", "eq", "fill", "unexplained"):
        clues[f"largest_{name}"] = max(abs(stem[name]) for stem in stems.values())
    return clues
