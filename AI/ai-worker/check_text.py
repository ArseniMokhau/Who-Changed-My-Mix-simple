"""Checks a sentence about a change against the fact it was written from.

The sentence passes only if its numbers, units, direction, instrument and type of change are those of the fact, if it
leaves none of them out, and if it adds no doubt, opinion, reason or denial. (describe.py adds the word "probably" itself.)
The check only looks for words. It knows English only and is strict: when in doubt, a sentence fails.

The lists are regular expressions: `|` means "or", `\\w*` stands for any ending, and `(?:ed)?` may be missing."""

import re
from dataclasses import replace

from facts import Fact, Number, clock

NUMBER = re.compile(r"(?<![\w.])([-+−]?)(\d+(?:[.,]\d+)?)\s*(dB|%|percent|LUFS|LU|kHz|Hz|semitones?|seconds?|secs?|s\b)?", re.IGNORECASE)
CLOCK = re.compile(r"(?<![\w.:])\d+:\d\d(?:\.\d+)?")  # a place in the song, such as 1:12
UNITS = {"db": "dB", "%": "%", "percent": "%", "lufs": "LUFS", "lu": "LU", "khz": "Hz", "hz": "Hz", "s": "s"}
NUMBER_WORDS = r"two|three|four|five|six|seven|eight|nine|ten|half|twice|double[ds]?"
MAX_ROUNDING = 0.1  # "3 dB" may stand for 3.3 dB, but "1 dB" not for 0.6 dB

UP = r"louder|higher|faster|sped up|rais(?:ed?|ing)|increas\w*|boost\w*|longer|upwards?|up by|gained"
DOWN = r"quieter|softer|lower\w*|slower|reduc\w*|decreas\w*|shorter|downwards?|down by|slowed|attenuat\w*|dropped"

# These words only fit certain types of change
TYPE_WORDS = {
    r"reverb\w*": {"reverb"},
    r"eq|equali[sz]\w*|treble|tone|tonal|frequenc\w*": {"eq"},
    r"compress\w*|dynamics?|dynamic range": {"compression"},
    r"tempo|speed\w*|sped|faster|slower|slowed": {"tempo"},
    r"pitch\w*|semitones?|transpos\w*|musical key": {"pitch"},
    r"replac\w*|swapp\w*|substitut\w*": {"part_replaced"},
    r"cut|shorter|shorten\w*|trimm\w*|longer|length\w*|duration|extend\w*|timing": {"cut"},
    r"shift\w*": {"pitch"},
    r"add(?:ed|ing|ition)?|introduced|inserted": {"stem_added", "reverb", "cut"},
    r"remov\w*|delet\w*|missing|taken out": {"stem_removed", "cut"},
    r"loud\w*|quiet\w*|volume|level\w*|gain\w*|softer": {"gain", "loudness"},
}
# A sentence about this type of change needs at least one of these words
NEEDED_WORDS = {
    "reverb": r"reverb\w*",
    "eq": r"eq|equali[sz]\w*|treble|tone|tonal|frequenc\w*",
    "compression": r"compress\w*",
    "tempo": r"tempo|speed\w*|sped|faster|slower|slowed",
    "pitch": r"pitch\w*|semitones?|transpos\w*",
    "part_replaced": r"replac\w*|swapp\w*",
    "cut": r"cut|remov\w*|shorter|add(?:ed)?|inserted|longer|repeat\w*",
    "stem_added": r"added|introduced|joined",
    "stem_removed": r"removed|taken out|deleted|left",
    "gain": r"loud\w*|quiet\w*|volume|level|gain|softer",
    "loudness": r"loud\w*|LUFS",
}
STEMS = {
    "drums": r"drums?|percussion",
    "bass": r"bass",
    "vocals": r"vocals?|voices?|sing(?:er|ing)",
    "other": r"other\w*",
}

# Words that no sentence may have
UNKNOWN = (r"guitars?|pianos?|synth\w*|keyboards?|strings|brass|choir|stereo|pann\w*|limit(?:er|ing)|distort\w*|nois\w*|delay\w*|"
           r"echo\w*|auto-?tun\w*|fad(?:e|ed|ing)|normali[sz]\w*|verse|chorus|intro|outro|bridge|mp3|clipp\w*")
DOUBT = r"probably|likely|may|might|possibly|appears?|seems?|perhaps|apparently"
OPINION = (r"improv\w*|better|worse|enhanc\w*|profession\w*|inten[dt]\w*|in order to|because|so that|to make|giving|creat\w*|"
           r"result\w*|bright\w*|dark\w*|warm\w*|punch\w*|clean\w*|clear\w*|rich\w*|power\w*|energ\w*|feel\w*|impact\w*|"
           r"significant\w*|slight\w*|subtl\w*|dramatic\w*|noticeabl\w*|suggest\w*|emphasi\w*|focus\w*|overall|engineers?|producers?|artists?")
DENIAL = r"no|not|never|nothing|none|without|unchanged|unaltered|same|neither|nor|remain\w*|\w+n't"
# "Something was added to the vocals" does not mean "the vocals were added"
PART_OF_STEM = r"something|effects?|elements?|sounds?|extra|more|addition\w*|(?:to|from) the (?:drums?|bass|vocals?|other)|had|parts?"
# "cut out by 4.9 s" can mean the length of the cut or how much a part was shortened: two readers could not tell
UNCLEAR_CUT = r"\bby\s+(?:about\s+|around\s+)?\d"
OTHER_SOURCE = r"(?:different|other|another) (?:\w+ )?(?:part|section|element)\w* of|musical|from another"


def find_words(words: str, text: str) -> list[str]:
    """All of these words that the text has."""
    return [match[0] for match in re.finditer(rf"\b(?:{words})\b", text, re.IGNORECASE)]


def simple_type(fact: Fact) -> str:
    """The volume of a stem is checked like the volume of the mix, and so on."""
    if fact.type in ("stem_added", "stem_removed"):
        return fact.type
    return fact.type.removeprefix("stem_")


def number_fits(number: re.Match[str], fact: Fact) -> bool:
    """Does the fact have this number, perhaps rounded, with the same unit and sign?"""
    sign = number[1].replace("−", "-")
    digits = number[2].replace(",", ".")
    unit_word = (number[3] or "").lower()
    if unit_word.startswith("sec"):
        unit = "s"
    elif unit_word.startswith("semitone"):
        unit = "semitones"
    else:
        unit = UNITS.get(unit_word)  # None when there is no unit

    scale = 1000 if unit_word == "khz" else 1
    said = float(digits) * scale
    decimals = len(digits.partition(".")[2])
    half_step = 0.5 * scale * 10.0**-decimals  # "3.3" can stand for 3.25 to 3.35
    for true in fact.numbers:
        error = abs(said - abs(true.value))
        close = error <= half_step + 1e-9 and error <= MAX_ROUNDING * abs(true.value) + 1e-9
        same_unit = unit is None or unit == true.unit
        same_sign = not sign or (sign == "+") == (true.value > 0)
        if close and same_unit and same_sign:
            return True
    return False


def says_number(text: str, true: Number, fact: Fact) -> bool:
    """Does the sentence have this one number of the fact?"""
    only = replace(fact, numbers=(true,))
    return any(number_fits(number, only) for number in NUMBER.finditer(CLOCK.sub("", text)))


def is_place(said: str, fact: Fact) -> bool:
    return fact.type == "cut" and len(fact.numbers) > 1 and said == clock(fact.numbers[1].value)


def wrong_claims(text: str, fact: Fact) -> list[str]:
    """What the sentence says that the fact does not."""
    kind = simple_type(fact)
    wrong = [number[0].strip() for number in NUMBER.finditer(CLOCK.sub("", text)) if not number_fits(number, fact)]
    wrong += [said for said in CLOCK.findall(text) if not is_place(said, fact)]
    wrong += find_words(NUMBER_WORDS, text)
    for words, allowed in TYPE_WORDS.items():
        if kind not in allowed:
            wrong += find_words(words, text)[:1]
    for stem, words in STEMS.items():
        # "other" is also an everyday word, and "bass" is also a range of an equaliser
        everyday_word = stem == "other" or (stem == "bass" and kind == "eq")
        if stem != fact.stem and not everyday_word:
            wrong += find_words(words, text)[:1]

    found = [f"'{word}' is not in its fact" for word in wrong]
    if fact.type == "loudness" and re.search(r"\bby\s+[-+−]?\d", text):
        found.append("gives a level as if it were the change")
    for words, direction in ((UP, 1), (DOWN, -1)):
        if fact.direction != direction:
            found += [f"'{word}' is the wrong direction" for word in find_words(words, text)[:1]]
    if kind in ("stem_added", "stem_removed"):
        found += [f"'{word}' is not the stem itself" for word in find_words(PART_OF_STEM, text)]
    if kind == "cut" and find_words("cut", text) and re.search(UNCLEAR_CUT, text, re.IGNORECASE):
        found.append("does not say clearly that the seconds are the length of the cut")
    if kind == "part_replaced" and find_words(OTHER_SOURCE, text):
        found.append("says where the new part comes from")
    return found


def forbidden_words(text: str) -> list[str]:
    """Words that cannot come from any report."""
    found = [f"'{word}' cannot come from the report" for word in find_words(UNKNOWN, text)]
    found += [f"'{word}' adds a doubt" for word in find_words(DOUBT, text)]
    found += [f"'{word}' is an opinion or a guess" for word in find_words(OPINION, text)]
    found += [f"'{word}' denies something" for word in find_words(DENIAL, text)]
    return found


def missing_parts(text: str, fact: Fact) -> list[str]:
    """What the sentence leaves out."""
    kind = simple_type(fact)
    found = []
    if not find_words(NEEDED_WORDS[kind], text):
        found.append(f"does not say the change ({fact.type})")
    if fact.stem and not find_words(STEMS[fact.stem], text):
        found.append(f"does not name the stem ({fact.stem})")
    said = [true for true in fact.numbers if says_number(text, true, fact)]
    if kind == "cut" and fact.numbers:
        length, at = fact.numbers
        if length not in said:
            found.append("does not say how long the cut is")
        if at not in said and not CLOCK.search(text):
            found.append("does not say where the cut is")
    elif fact.numbers and not said:
        found.append("does not say how much or where")
    says_direction = find_words(f"{UP}|{DOWN}", text) or re.search(r"(?<!\d)[-+−]\d", text)
    if kind in ("gain", "tempo", "pitch") and fact.direction and not says_direction:
        found.append("does not say in which direction")
    return found


def problems(text: str, fact: Fact) -> list[str]:
    """Everything that is wrong with the sentence. An empty list means that it may be used."""
    return wrong_claims(text, fact) + forbidden_words(text) + missing_parts(text, fact)
