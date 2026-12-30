"""Turns a report into single facts, each with a number of its own (`C1`, `C2`, ...).

A language model gets these facts and nothing else, and check_text.py compares its sentences with them. Every fact also
has one fixed sentence, which needs no language model at all."""

import re
from dataclasses import dataclass

CERTAIN = 0.9  # below this a sentence says "probably"
MIN_LOUDNESS_CHANGE = 0.5  # LUFS
UNITS = {"tempo": "%", "pitch": "semitones", "gain": "dB", "stem_gain": "dB", "eq": "dB", "stem_eq": "dB"}


@dataclass(frozen=True)
class Number:
    value: float
    unit: str  # dB, %, s, Hz, LUFS or semitones

    def __str__(self) -> str:
        """Without a sign, because the words around it say "louder" or "quieter". Only LUFS are usually below 0."""
        digits = f"{abs(self.value):.0f}" if self.unit == "Hz" else f"{abs(self.value):.1f}"
        sign = "-" if self.unit == "LUFS" and self.value < 0 else ""
        return f"{sign}{digits} {self.unit}"


@dataclass(frozen=True)
class Fact:
    id: str
    source: str  # where in the report it stands
    type: str
    sentence: str
    confidence: float = 1.0
    stem: str | None = None
    numbers: tuple[Number, ...] = ()  # the first one is the amount, if there is one
    direction: int = 0  # 1: louder, faster, higher, longer; -1: the opposite

    def with_doubt(self, sentence: str) -> str:
        """The sentence, starting with "Probably" if the report is not sure."""
        if self.confidence >= CERTAIN:
            return sentence
        return f"Probably {sentence[0].lower()}{sentence[1:]}"


def clock(seconds: float) -> str:
    """A place in the song as the dashboard shows it: 72.4 s is 1:12."""
    return f"{int(seconds) // 60}:{int(seconds) % 60:02d}"


def direction_of(value: float) -> int:
    return (value > 0) - (value < 0)


def confidence_of(change: dict) -> float:
    """A measured change gets no "Probably": its confidence is that of the rule that did not name it."""
    return 1.0 if change["measured"] else change["confidence"]


def cut_facts(change: dict, id: str, report: dict) -> list[Fact]:
    """One fact for every place where something was cut out or added."""
    facts = []
    for i, cut in enumerate(report["regions"]["cuts"]):
        length = Number(abs(round(cut["missing"], 1)), "s")
        at = Number(round(cut["at"], 1), "s")
        verb = "cut out" if cut["missing"] > 0 else "added"
        facts.append(Fact(f"{id}.{i + 1}", f"regions.cuts[{i}]", "cut", f"A part of {length} was {verb} at {clock(at.value)}.",
                          confidence_of(change), numbers=(length, at), direction=-direction_of(cut["missing"])))
    return facts


def replaced_facts(change: dict, id: str, report: dict) -> list[Fact]:
    """One fact for every replaced part."""
    facts = []
    for i, part in enumerate(report["regions"]["different"]):
        start, end = Number(round(part["start"], 1), "s"), Number(round(part["end"], 1), "s")
        sentence = f"The part from {start} to {end} was replaced with something else."
        facts.append(Fact(f"{id}.{i + 1}", f"regions.different[{i}]", "part_replaced", sentence, confidence_of(change),
                          numbers=(start, end)))
    return facts


def numbers_of(change: dict) -> tuple[Number, ...]:
    """The amount, and for an equaliser also the frequency."""
    kind, amount = change["type"], change["amount"]
    if kind not in UNITS or amount is None:
        return ()
    if kind == "tempo":
        amount = 100 * (amount - 1)
    numbers = (Number(round(amount, 1), UNITS[kind]),)
    frequency = re.search(r"(\d+) Hz", change["detail"] or "")
    if frequency:
        numbers += (Number(float(frequency[1]), "Hz"),)
    return numbers


def fixed_sentence(kind: str, stem: str | None, numbers: tuple[Number, ...], direction: int) -> str:
    if stem == "other":
        who = "the other instruments"
    else:
        who = f"the {stem}" if stem else "the whole mix"
    were = "were" if stem in ("drums", "vocals", "other") else "was"
    more = direction > 0

    if kind == "tempo":
        return f"The tempo was made {numbers[0]} {'faster' if more else 'slower'}."
    if kind == "pitch":
        return f"The pitch was moved {numbers[0]} {'higher' if more else 'lower'}."
    if kind in ("reverb", "stem_reverb"):
        return f"Reverb was added to {who}."
    if kind in ("gain", "stem_gain"):
        what = f"made {numbers[0]} {'louder' if more else 'quieter'}"
    elif kind in ("eq", "stem_eq"):
        what = f"changed with an equaliser, most of all around {numbers[1]} ({'+' if more else '-'}{numbers[0]})"
    else:
        what = {"stem_added": "added", "stem_removed": "removed", "compression": "compressed", "cut": "cut",
                "part_replaced": "partly replaced"}[kind]
    return f"{who.capitalize()} {were} {what}."


def change_fact(change: dict, id: str, source: str) -> Fact:
    kind, stem = change["type"], change["stem"]
    numbers = numbers_of(change)
    if numbers:
        direction = direction_of(numbers[0].value)
    else:
        direction = {"reverb": 1, "stem_reverb": 1, "compression": -1}.get(kind, 0)
    sentence = fixed_sentence(kind, stem, numbers, direction)
    return Fact(id, source, kind, sentence, confidence_of(change), stem, numbers, direction)


def facts_of(report: dict) -> list[Fact]:
    """The changes, the surest first, and then the loudness if it differs clearly."""
    facts: list[Fact] = []
    for i, change in enumerate(report["changes"]):
        id = f"C{i + 1}"
        places = []
        if change["type"] == "cut":
            places = cut_facts(change, id, report)
        elif change["type"] == "part_replaced":
            places = replaced_facts(change, id, report)
        facts += places or [change_fact(change, id, f"changes[{i}]")]

    loudness = report["metrics"]["loudness"]
    before, after = Number(loudness["original"]["lufs"], "LUFS"), Number(loudness["suspect"]["lufs"], "LUFS")
    louder = after.value - before.value
    if facts and abs(louder) >= MIN_LOUDNESS_CHANGE:
        facts.append(Fact("M1", "metrics.loudness", "loudness", f"The loudness went from {before} to {after}.",
                          numbers=(before, after), direction=direction_of(louder)))
    return facts
