"""Facts, the check of a sentence against its fact, and the text that comes out, for a hand-made report."""

import json

import pytest

from check_text import problems
from classify import SONG_TYPES, STEM_TYPES
from describe import NOTHING, UNNAMED, checked_text, fixed_text, question_for
from facts import facts_of


def change(kind: str, amount: float | None = None, stem: str | None = None, confidence: float = 0.99,
           detail: str | None = None, measured: bool = False) -> dict:
    return {"type": kind, "scope": SONG_TYPES.get(kind, "mix"), "confidence": confidence, "stem": stem, "amount": amount,
            "detail": detail, "measured": measured}


def report_with(*changes: dict, cuts: tuple = (), different: tuple = (), after: float = -20.0, unnamed: bool = False) -> dict:
    return {
        "comparable": True,
        "changes": list(changes),
        "unnamed_change": unnamed,
        "regions": {"cuts": list(cuts), "different": list(different)},
        "metrics": {"loudness": {"original": {"lufs": -20.0}, "suspect": {"lufs": after}}},
    }


VOCALS = report_with(change("stem_gain", 3.3, "vocals"))
EVERYTHING = report_with(
    change("stem_gain", -3.3, "drums", 0.7),
    change("stem_eq", 6.1, "bass", detail="strongest around 120 Hz"),
    change("stem_reverb", stem="other"),
    change("stem_added", stem="vocals"),
    change("stem_removed", stem="bass"),
    change("cut", 5.0),
    change("part_replaced", 5.0),
    change("tempo", 0.95),
    change("pitch", 2.0),
    change("gain", 4.0),
    change("eq", -4.4, detail="strongest around 5270 Hz", confidence=0.6),
    change("compression"),
    change("reverb"),
    cuts=({"at": 12.4, "missing": 5.0}, {"at": 20.0, "missing": -2.0}),
    different=({"start": 8.0, "end": 13.0},),
    after=-16.2,
)


def problems_of(text: str, report: dict, id: str = "C1") -> list[str]:
    (fact,) = [fact for fact in facts_of(report) if fact.id == id]
    return problems(text, fact)


def test_every_fixed_sentence_passes_the_check() -> None:
    facts = facts_of(EVERYTHING)

    assert {fact.type for fact in facts} == {*SONG_TYPES, *STEM_TYPES, "loudness"}
    for fact in facts:
        assert problems(fact.sentence, fact) == [], fact.sentence


def test_fixed_sentences_say_what_the_report_says() -> None:
    text = fixed_text(EVERYTHING)["text"]

    for part in ("Probably the drums were made 3.3 dB quieter.", "Reverb was added to the other instruments.",
                 "The bass was changed with an equaliser, most of all around 120 Hz (+6.1 dB).",
                 "A part of 5.0 s was cut out at 0:12.", "A part of 2.0 s was added at 0:20.", "The part from 8.0 s to 13.0 s was replaced",
                 "The tempo was made 5.0 % slower.", "from -20.0 LUFS to -16.2 LUFS"):
        assert part in text


@pytest.mark.parametrize("text", [
    "The vocals were made 3.3 dB louder.",
    "The volume of the vocals increased by 3 dB.",
    "The vocals got +3.3 dB of gain.",
])
def test_true_sentences_pass(text: str) -> None:
    assert problems_of(text, VOCALS) == []


@pytest.mark.parametrize(("text", "why"), [
    ("The vocals were made 4.3 dB louder.", "4.3 dB"),
    ("The vocals were made 3.3 seconds louder.", "3.3 seconds"),
    ("The vocals were made three dB louder.", "three"),
    ("The vocals were made 3.3 dB quieter.", "direction"),
    ("The vocals were changed in volume by 3.3 dB.", "direction"),
    ("The drums were made 3.3 dB louder.", "drums"),
    ("The vocals were made 3.3 dB louder with more reverb.", "reverb"),
    ("The vocals were made 3.3 dB louder to make them clearer.", "opinion"),
    ("The vocals were made 3.3 dB louder and the guitar too.", "guitar"),
    ("The vocals were made 3.3 dB louder, the pitch was not changed.", "denies"),
    ("The vocals were made louder.", "how much"),
    ("One stem was made 3.3 dB louder.", "stem"),
])
def test_false_or_unsupported_sentences_fail(text: str, why: str) -> None:
    assert any(why in problem for problem in problems_of(text, VOCALS))


@pytest.mark.parametrize(("id", "text", "why"), [
    ("M1", "The loudness of the mix went up by -16.2 LUFS.", "level"),
    ("C7.1", "A part was replaced, extending the duration from 8.0 seconds to 13.0 seconds.", "extending"),
    ("C7.1", "The section from 8.0 s to 13.0 s was replaced with a different part of the song.", "where the new part comes from"),
    ("C4", "Something was added to the vocals.", "the stem itself"),
    ("C10", "The whole mix was probably made 4.0 dB louder.", "doubt"),
])
def test_mistakes_that_a_language_model_really_made_fail(id: str, text: str, why: str) -> None:
    assert any(why in problem for problem in problems_of(text, EVERYTHING, id))


@pytest.mark.parametrize("text", [
    "A part of 5.0 s was cut out at 0:12.", "A part lasting 5 seconds was cut out at 12.4 s.", "At 0:12, 5.0 s were cut out."])
def test_a_cut_with_its_length_and_place_passes(text: str) -> None:
    assert problems_of(text, EVERYTHING, "C6.1") == []


@pytest.mark.parametrize(("text", "why"), [
    ("A part at 12.4 s was cut out by 5.0 s.", "length of the cut"),
    ("A part was cut out at 0:12 by about 5 s.", "length of the cut"),
    ("A part of 5.0 s was cut out at 0:13.", "0:13"),
    ("A part of 0:05 was cut out at 12.4 s.", "0:05"),
    ("A part of the track at 0:12 was cut out.", "how long"),
    ("A part of 5.0 s was cut out.", "where"),
])
def test_an_unclear_or_wrong_cut_fails(text: str, why: str) -> None:
    """Two readers did not know what "by 5.0 s" means."""
    assert any(why in p for p in problems_of(text, EVERYTHING, "C6.1"))


def test_an_unclear_cut_becomes_the_fixed_sentence() -> None:
    report = report_with(change("cut", 4.9), cuts=({"at": 72.4, "missing": 4.9},))

    result = checked_text(report, '{"C1.1": "A part was cut out at 1:12 by 4.9 s."}')

    assert result["text"] == "A part of 4.9 s was cut out at 1:12."
    assert result["sentences"][0]["written_by"] == "template"


def test_the_model_gets_clear_words_for_cuts_and_stems() -> None:
    question = question_for(EVERYTHING)
    assert question is not None
    asked = question["messages"][1]["content"]

    for part in ("a part of 5.0 s was cut out", '"at": "0:12"', "a part of 2.0 s was added", "the volume of the drums",
                 '"what": "the tone of the bass"', '"with": "an equaliser"', "the tempo of the whole mix"):
        assert part in asked


def test_a_cut_without_a_place_can_still_be_asked_about() -> None:
    question = question_for(report_with(change("cut", 5.0)))

    assert question is not None
    assert '"what": "a part was cut out"' in question["messages"][1]["content"]


def test_the_doubt_of_the_report_is_added_to_every_sentence() -> None:
    report = report_with(change("compression", confidence=0.6))

    assert fixed_text(report)["text"] == "Probably the whole mix was compressed."
    assert checked_text(report, '{"C1": "The mix was compressed."}')["text"] == "Probably the mix was compressed."


def test_good_sentences_stay_and_bad_ones_are_replaced() -> None:
    report = report_with(change("stem_gain", 3.0, "vocals"), change("tempo", 1.05))
    answer = json.dumps({"C1": "The vocals were made 9 dB louder.", "C2": "The song was sped up by 5 %."})

    result = checked_text(report, answer)

    assert result["text"] == "The vocals were made 3.0 dB louder. The song was sped up by 5 %."
    assert [s["written_by"] for s in result["sentences"]] == ["template", "language model"]
    assert [s["source"] for s in result["sentences"]] == ["changes[0]", "changes[1]"]


@pytest.mark.parametrize("broken", ["not json", '{"C1": 1}', "[]"])
def test_a_broken_answer_still_gives_a_text(broken: str) -> None:
    assert checked_text(VOCALS, broken) == fixed_text(VOCALS)


def test_the_model_has_to_write_one_sentence_for_every_fact() -> None:
    question = question_for(EVERYTHING)

    assert question is not None
    assert question["schema"]["required"] == [fact.id for fact in facts_of(EVERYTHING)]
    assert '"amount": "3.3 dB quieter"' in question["messages"][1]["content"]


def test_without_changes_there_is_no_question() -> None:
    assert question_for(report_with()) is None
    assert fixed_text(report_with())["text"] == NOTHING
    assert fixed_text(report_with(unnamed=True))["text"] == UNNAMED


def test_a_small_measured_change_is_said_without_probably() -> None:
    """Its confidence is that of the rule that did not name it."""
    slower = report_with(change("tempo", 0.995, confidence=0.03, measured=True))

    assert fixed_text(slower)["text"] == "The tempo was made 0.5 % slower."
