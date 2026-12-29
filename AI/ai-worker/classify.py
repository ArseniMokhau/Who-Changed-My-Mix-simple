"""Names the changes between two versions and says how sure it is.

Every type of change has its own yes/no rule: a weighted sum of clues, turned into a probability (logistic
regression). The weights were learned from songs with known changes and can be read in rules.json, which has

- `one_step` and `several_steps`: two sets of rules, because the clues look different when much was changed at once,
- `is_several`: one rule that decides which of the two sets fits,
- `anything_changed`: one rule that says whether anything was changed at all, also something without a name.

The rules stay silent about small changes. Tempo, pitch and cuts are measured so exactly that a value above a fixed
limit is reported too, marked as measured."""

import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from clues import Clues, StemChange, middle, song_clues, stem_clues, total_clues
from compare import Comparison
from measures import SEMITONES, Change

RULES = json.loads((Path(__file__).parent / "rules.json").read_text(encoding="utf-8"))
SONG_TYPES = {"cut": "edit", "part_replaced": "edit", "tempo": "edit", "pitch": "edit",
              "gain": "master", "eq": "master", "compression": "master", "reverb": "master"}
STEM_TYPES = ["stem_added", "stem_removed", "stem_gain", "stem_eq", "stem_reverb"]  # their scope is always "mix"
SURE = 0.5
# %, semitones and seconds. Copies without the change measured less in every pair of the songs used to choose the limits.
MEASURED_LIMITS = {"tempo": 0.3, "pitch": 0.15, "cut": 0.3}
OPPOSITE = {"stem_added": "stem_removed", "stem_removed": "stem_added"}


@dataclass(frozen=True)
class Found:
    """One change. These are the fields of a change in the report."""

    type: str
    scope: str  # edit, mix or master
    confidence: float  # 0 to 1, of the learned rule, so it is low when `measured` is true
    stem: str | None = None
    amount: float | None = None  # tempo ratio, semitones, dB, or seconds for cuts and replaced parts
    detail: str | None = None
    measured: bool = False  # no rule named it, but its value lies above the limit


def probability(rule: dict, clues: Clues) -> float:
    """`rule` has a start value and a weight for every clue it uses."""
    total = rule["start"] + sum(weight * clues[name] for name, weight in rule["weights"].items())
    return float(1 / (1 + np.exp(-np.clip(total, -30, 30))))


def tone_change(change: Change) -> tuple[float, str]:
    """The strongest point of the tone curve, among the pitches that can be heard."""
    heard = np.where(change.weight > np.percentile(change.weight, 20), change.tone_db, 0)
    top = int(np.abs(heard).argmax())
    return round(float(heard[top]), 1), f"strongest around {round(float(SEMITONES[top]), -1):.0f} Hz"


def usual_gain(stems: dict[str, StemChange], mix: Change, without: str | None = None) -> float:
    """The middle volume change of the stems that can be heard."""
    changes = [stem.change for name, stem in stems.items() if stem.present and name != without]
    return middle(changes or [mix], "gain_db")


def song_change(kind: str, confidence: float, comparison: Comparison, mix: Change, stems: dict[str, StemChange]) -> Found:
    """A change of the whole song, with its amount."""
    amount, detail = None, None
    if kind == "tempo":
        amount = comparison.tempo_ratio
    elif kind == "pitch":
        amount = comparison.pitch_semitones
    elif kind == "cut":
        amount = max((cut.missing for cut in comparison.cuts), key=abs, default=None)
    elif kind == "part_replaced":
        amount = round(sum(end - start for start, end in comparison.different), 2)
    elif kind == "gain":
        amount = round(usual_gain(stems, mix), 1)
    elif kind == "eq":
        amount, detail = tone_change(mix)
    return Found(kind, SONG_TYPES[kind], confidence, amount=amount, detail=detail)


def stem_change(kind: str, name: str, confidence: float, mix: Change, stems: dict[str, StemChange]) -> Found:
    """A change of one stem, with its amount."""
    amount, detail = None, None
    if kind == "stem_gain":
        amount = round(stems[name].change.gain_db - usual_gain(stems, mix, without=name), 1)
    elif kind == "stem_eq":
        amount, detail = tone_change(stems[name].change)
    return Found(kind, "mix", confidence, stem=name, amount=amount, detail=detail)


def without_contradictions(found: list[Found]) -> list[Found]:
    """A stem cannot be added and removed at once. The surer answer stays. `found` starts with the surest change."""
    kept: list[Found] = []
    for change in found:
        opposite = (OPPOSITE.get(change.type), change.stem)
        if opposite not in [(other.type, other.stem) for other in kept]:
            kept.append(change)
    return kept


def classify(comparison: Comparison, mix: Change, stems: dict[str, StemChange]) -> tuple[list[Found], float]:
    """All changes with a confidence above one half, the surest first, then those that were only measured, and how sure
    it is that anything was changed."""
    song = song_clues(comparison, mix, stems)
    each_stem = {name: stem_clues(name, comparison, mix, stems) for name in stems}
    total = total_clues(song, each_stem)
    several = probability(RULES["is_several"], total) > SURE
    rules = RULES["several_steps"] if several else RULES["one_step"]

    found = []
    for kind in SONG_TYPES:
        confidence = probability(rules[kind], song)
        if confidence > SURE:
            found.append(song_change(kind, confidence, comparison, mix, stems))
    for name, clues in each_stem.items():
        for kind in STEM_TYPES:
            confidence = probability(rules[kind], clues)
            if confidence > SURE:
                found.append(stem_change(kind, name, confidence, mix, stems))
    found.sort(key=lambda change: -change.confidence)
    found = without_contradictions(found)

    named = {change.type for change in found}
    for kind, limit in MEASURED_LIMITS.items():
        if kind not in named and song[kind] >= limit:
            small = song_change(kind, probability(rules[kind], song), comparison, mix, stems)
            found.append(replace(small, measured=True))
    return found, probability(RULES["anything_changed"], total)
