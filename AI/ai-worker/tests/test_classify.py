"""Naming changes from hand-made measurements."""

from dataclasses import replace

import numpy as np
import pytest

import classify as module
from classify import RULES, SONG_TYPES, STEM_TYPES, Found, classify, probability
from clues import StemChange
from compare import Comparison, Cut
from measures import SEMITONES, Change

STILL = Comparison(tempo_ratio=1.0, pitch_semitones=0.0, different=[], cuts=[], similarity=1.0)
FLAT = np.zeros(len(SEMITONES))
NOTHING = Change(level_db=0, gain_db=0, tone_db=FLAT, weight=FLAT + 1, eq_db=0, unexplained_db=0, squeeze=0, squeeze_fit=0,
                 fill_db=0)
QUIETER = replace(NOTHING, level_db=-4, gain_db=-4)
NAMES = ("drums", "bass", "other", "vocals")


def stems(**changes: Change) -> dict[str, StemChange]:
    return {name: StemChange(-6, -6, changes.get(name, NOTHING)) for name in NAMES}


def names_in(comparison: Comparison, mix: Change, versions: dict[str, StemChange]) -> list[Found]:
    return classify(comparison, mix, versions)[0]


def test_nothing_changed_nothing_said() -> None:
    found, changed = classify(STILL, NOTHING, stems())

    assert found == []
    assert changed < 0.5


def test_all_stems_quieter_is_mastering() -> None:
    (found,) = names_in(STILL, QUIETER, stems(**dict.fromkeys(NAMES, QUIETER)))

    assert (found.type, found.scope, found.stem, found.amount) == ("gain", "master", None, -4)


def test_one_stem_quieter_is_mixing_and_names_the_stem() -> None:
    mix = replace(NOTHING, level_db=-0.8, unexplained_db=0.6, eq_db=0.5)
    vocals = replace(NOTHING, level_db=-5, gain_db=-5, unexplained_db=0.7, eq_db=0.3)

    found = names_in(STILL, mix, stems(vocals=vocals))

    assert ("stem_gain", "mix", "vocals", -5) in [(f.type, f.scope, f.stem, f.amount) for f in found]
    assert {f.stem for f in found} == {"vocals"}


def test_both_sets_have_a_rule_for_every_type() -> None:
    assert set(RULES["one_step"]) == set(RULES["several_steps"]) == {*SONG_TYPES, *STEM_TYPES}


def test_several_changes_at_once_are_all_named(monkeypatch: pytest.MonkeyPatch) -> None:
    """The rules for a single step miss the replaced part here, because so much else is different."""
    much = replace(NOTHING, level_db=-6, gain_db=-6, eq_db=4, tone_db=np.linspace(-6, 6, len(FLAT)), unexplained_db=2,
                   squeeze=-0.3, squeeze_fit=-0.3, fill_db=1)
    comparison = replace(STILL, tempo_ratio=1.06, different=[(10.0, 16.0)])
    versions = stems(**dict.fromkeys(NAMES, much))

    found = {f.type for f in names_in(comparison, much, versions)}
    monkeypatch.setitem(module.RULES, "several_steps", RULES["one_step"])
    with_rules_for_one_step = {f.type for f in names_in(comparison, much, versions)}

    assert {"part_replaced", "tempo", "gain", "eq"} <= found
    assert "part_replaced" not in with_rules_for_one_step


def test_a_stem_is_not_added_and_removed_at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    rules = {kind: {"start": -9.0, "weights": {}} for kind in (*SONG_TYPES, *STEM_TYPES)}
    rules["stem_added"] = {"start": 1.0, "weights": {}}
    rules["stem_removed"] = {"start": 2.0, "weights": {}}
    monkeypatch.setitem(module.RULES, "one_step", rules)

    assert [(f.type, f.stem) for f in names_in(STILL, NOTHING, stems())] == [("stem_removed", name) for name in NAMES]


def test_a_rule_turns_clues_into_a_probability() -> None:
    rule = {"start": -2.0, "weights": {"gain": 1.0}}

    assert probability(rule, {"gain": 2.0, "not_used": 9.0}) == pytest.approx(0.5)
    assert probability(rule, {"gain": 1e9}) == pytest.approx(1.0)


@pytest.mark.parametrize(("measured", "kind", "amount"), [
    ({"tempo_ratio": 1.005}, "tempo", 1.005), ({"tempo_ratio": 0.99}, "tempo", 0.99),
    ({"pitch_semitones": -0.25}, "pitch", -0.25), ({"cuts": [Cut(at=12.0, missing=0.5)]}, "cut", 0.5)])
def test_a_small_change_that_no_rule_names_is_reported_as_measured(measured: dict, kind: str, amount: float) -> None:
    (found,) = names_in(replace(STILL, **measured), NOTHING, stems())

    assert (found.type, found.scope, found.amount, found.measured) == (kind, "edit", amount, True)


def test_what_harmless_copies_measure_stays_unnamed() -> None:
    """Up to 0.27 % and 0.1 semitones were measured on songs without a change of tempo or pitch."""
    assert names_in(replace(STILL, tempo_ratio=1.0027, pitch_semitones=0.1), NOTHING, stems()) == []


def test_a_change_that_a_rule_names_is_not_named_twice() -> None:
    found = names_in(replace(STILL, tempo_ratio=1.1), NOTHING, stems())

    assert [(f.type, f.measured) for f in found] == [("tempo", False)]


def test_a_small_volume_change_is_not_named_directly() -> None:
    """MP3 alone already measures about -0.5 dB."""
    quieter = replace(NOTHING, level_db=-0.5, gain_db=-0.5)

    assert names_in(STILL, quieter, stems(**dict.fromkeys(NAMES, quieter))) == []
