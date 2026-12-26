"""Compares two versions of a song and puts everything it finds into one report, which is sent as JSON.

The steps, each in a file of its own:
1. compare.py lines up both files and measures tempo, pitch, cuts and replaced parts.
2. stems.py separates the instruments of both files.
3. measures.py measures how the mix and each stem differ between the files.
4. clues.py and classify.py turn the measurements into named changes."""

from dataclasses import asdict

import librosa
import numpy as np

import compare
import measures
from classify import SURE, Found, classify
from clues import StemChange, level_in_mix
from loudness import crest_factor, loudness, loudness_range
from stems import separate

MIN_SHARED = 0.1  # the part of the suspect that must match some place of the original


def load(path: str) -> np.ndarray:
    return librosa.load(path, sr=measures.SR, mono=True)[0]


def level_tables(sound: np.ndarray) -> dict[str, np.ndarray]:
    """The levels of the mix and of each stem."""
    tables = {"mix": measures.levels(sound)}
    for name, stem in separate(sound).items():
        tables[name] = measures.levels(stem)
    return tables


def describe_loudness(sound: np.ndarray) -> dict[str, float]:
    return {
        "lufs": round(loudness(sound, measures.SR), 1),
        "range_lu": round(loudness_range(sound, measures.SR), 1),
        "crest_db": round(crest_factor(sound), 1),
    }


def describe_scopes(changes: list[Found]) -> dict[str, float]:
    """Edit, mix or master, each as sure as its surest change. `changes` starts with the surest one."""
    scopes: dict[str, float] = {}
    for change in changes:
        scopes.setdefault(change.scope, round(change.confidence, 3))
    return scopes


def report(original: np.ndarray, suspect: np.ndarray) -> dict:
    """Both sounds are mono at the rate of measures.py."""
    small = [librosa.resample(sound, orig_sr=measures.SR, target_sr=compare.SR) for sound in (original, suspect)]
    comparison, alignment = compare.compare(*small)
    before, after = level_tables(original), level_tables(suspect)

    # which moments of the two files can be measured against each other
    skipped = [*comparison.different, *((cut.at, cut.at) for cut in comparison.cuts)]
    positions = measures.leave_out(alignment.positions(len(after["mix"])), skipped)
    comparable = float(np.mean(positions >= 0)) >= MIN_SHARED
    if not comparable:  # two different songs: the measurements mean little now, but they exist
        positions = np.linspace(0, len(before["mix"]) - 1, len(after["mix"]))

    pairs = {name: measures.match(before[name], after[name], positions, comparison.pitch_semitones) for name in before}
    mix_before, mix_after = pairs.pop("mix")
    mix = measures.measure(mix_before, mix_after)
    stems = {}
    for name, (stem_before, stem_after) in pairs.items():
        stems[name] = StemChange(
            before_db=level_in_mix(measures.energy(stem_before), measures.energy(mix_before)),
            after_db=level_in_mix(measures.energy(stem_after), measures.energy(mix_after)),
            change=measures.measure(stem_before, stem_after),
        )

    changes, changed = classify(comparison, mix, stems)
    if not comparable:
        changes = []
    return {
        "comparable": comparable,
        "changes": [asdict(change) | {"confidence": round(change.confidence, 3)} for change in changes],
        "scopes": describe_scopes(changes),
        "changed": round(changed, 3),
        "unnamed_change": comparable and not changes and changed > SURE,
        "regions": {
            "different": [{"start": start, "end": end} for start, end in comparison.different],
            "cuts": [asdict(cut) for cut in comparison.cuts],
        },
        "metrics": {
            "tempo_ratio": comparison.tempo_ratio,
            "pitch_semitones": comparison.pitch_semitones,
            "similarity": comparison.similarity,
            "loudness": {"original": describe_loudness(original), "suspect": describe_loudness(suspect)},
            "stems": {
                name: {"share_before_db": round(stem.before_db, 1), "share_after_db": round(stem.after_db, 1)}
                for name, stem in stems.items()
            },
        },
    }
