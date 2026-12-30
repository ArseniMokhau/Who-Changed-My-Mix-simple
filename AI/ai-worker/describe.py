"""Describes a report in a few sentences.

There are two ways. `fixed_text` puts the fixed sentences of facts.py together. `checked_text` takes the sentences of a
language model: check_text.py checks each one, and a sentence that fails is replaced by the fixed one."""

import json

from check_text import problems
from facts import Fact, clock, facts_of

NOTHING = "No changes were found. This does not prove that the two files are the same."
TOO_DIFFERENT = "The two files have too little in common to compare them. They may be different songs."
UNNAMED = "Something was changed, but the program cannot say what."

# No examples in the rules: a small model repeats them. An example "3.0 dB" came back as an invented amount.
RULES = """You put facts about two versions of a song into words, for a musician.

You get a list of facts. For every fact write one short, complete sentence in the past tense that can be
understood on its own.

- Say everything the fact says: what was changed, on what, how much, and where.
- Copy numbers and units exactly, in digits. Do not calculate. If a fact has no number, write none.
- Add nothing: no reasons, no opinions, no effects, nothing about what stayed the same."""
# Small models weigh the end of a prompt most, so the rules they forget are repeated there
REMINDER = "Write one sentence for each fact. Name what was changed and how, and repeat its numbers in digits."

# "The tone of the vocals", because from "tone" and "vocals" the model made "the tone on the vocals"
CHANGED = {"gain": "the volume of {on}", "tempo": "the tempo of {on}", "pitch": "the pitch of {on}",
           "eq": "the tone of {on}"}
APPLIED = {"reverb": "reverb was added", "compression": "compressed"}
# The words for up and down
DIRECTIONS = {"gain": ("louder", "quieter"), "eq": ("boosted", "reduced"), "tempo": ("faster", "slower"),
              "pitch": ("higher", "lower")}
# What the numbers of a fact mean. For all other types the only number is the amount
NUMBER_NAMES = {"part_replaced": ["start", "end"], "loudness": ["from", "to"],
                "eq": ["amount", "around"]}


def fact_for_model(fact: Fact) -> dict[str, str]:
    """A fact in words that a small model understands: "3.0 dB louder" instead of "+3.0"."""
    up = fact.direction > 0
    if fact.stem is None:
        on = "the whole mix"
    else:
        on = "the other instruments" if fact.stem == "other" else f"the {fact.stem}"
    kind = fact.type if fact.type in ("stem_added", "stem_removed") else fact.type.removeprefix("stem_")

    if kind == "stem_added":
        words = {"what": f"{on} joined the song (added)"}
    elif kind == "stem_removed":
        words = {"what": f"{on} left the song (removed)"}
    elif kind == "part_replaced":
        words = {"what": "a part of the song was replaced with something else"}
    elif kind == "cut":
        verb = "added" if up else "cut out"
        if not fact.numbers:
            return {"what": f"a part was {verb}"}
        length, at = fact.numbers
        return {"what": f"a part of {length} was {verb}", "at": clock(at.value)}
    elif kind in CHANGED:
        words = {"what": CHANGED[kind].format(on=on)}
        if kind == "eq":
            words["with"] = "an equaliser"
    elif kind == "loudness":
        words = {"what": f"the loudness {'rose' if up else 'fell'}"}
    else:
        words = {"what": APPLIED[kind], "on": on}

    for name, number in zip(NUMBER_NAMES.get(kind, ["amount"]), fact.numbers, strict=False):
        words[name] = str(number)
    if "amount" in words:
        louder, quieter = DIRECTIONS[kind]
        words["amount"] += f" {louder if up else quieter}"
    return words


def question_for(report: dict) -> dict | None:
    """What the language model has to put into words. None when there is nothing to say.

    `schema` makes it write one sentence for every fact, so that none is forgotten and none is invented."""
    facts = facts_of(report)
    if not facts:
        return None
    ids = [fact.id for fact in facts]
    listed = json.dumps({fact.id: fact_for_model(fact) for fact in facts}, indent=1)
    return {
        "messages": [{"role": "system", "content": RULES}, {"role": "user", "content": f"{listed}\n\n{REMINDER}"}],
        "schema": {
            "type": "object",
            "properties": {id: {"type": "string"} for id in ids},
            "required": ids,
            "additionalProperties": False,
        },
    }


def read_answer(answer: str) -> dict[str, str]:
    """The sentence for every fact id. Empty when the answer cannot be read."""
    try:
        sentences = json.loads(answer)
        return {id: text.strip() for id, text in sentences.items()}
    except (ValueError, AttributeError) as error:
        print(f"The answer of the language model cannot be used: {error}")
        return {}


def text_from(report: dict, by_model: dict[str, str]) -> dict:
    """The text for the dashboard. `by_model` has the checked sentences of the language model."""
    sentences = []
    for fact in facts_of(report):
        sentences.append({
            "text": fact.with_doubt(by_model.get(fact.id, fact.sentence)),
            "source": fact.source,
            "written_by": "language model" if fact.id in by_model else "template",
        })
    if sentences:
        text = " ".join(sentence["text"] for sentence in sentences)
    elif not report["comparable"]:
        text = TOO_DIFFERENT
    else:
        text = UNNAMED if report["unnamed_change"] else NOTHING
    return {"text": text, "sentences": sentences}


def fixed_text(report: dict) -> dict:
    return text_from(report, {})


def checked_text(report: dict, answer: str) -> dict:
    """`answer` is what the language model wrote, as JSON. Only sentences that fit their fact are used."""
    written = read_answer(answer)
    good = {}
    for fact in facts_of(report):
        if fact.id not in written:
            continue
        found = problems(written[fact.id], fact)
        if found:
            print(f"Replaced a sentence of the language model: {written[fact.id]!r} {found}")
        else:
            good[fact.id] = written[fact.id]
    return text_from(report, good)
