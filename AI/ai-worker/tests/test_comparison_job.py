"""The jobs of a comparison and the whole report, without the real separation of instruments."""

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from conftest import notes

from comparison_job import run_comparison_job
from describe import TOO_DIFFERENT, fixed_text
from measures import SR
from report import report

pytestmark = pytest.mark.usefixtures("fake_stems")


@pytest.fixture(scope="module")
def files(tmp_path_factory: pytest.TempPathFactory) -> dict[str, str]:
    folder = tmp_path_factory.mktemp("audio")
    song = notes(SR, 12) + 0.002 * np.random.default_rng(0).standard_normal(12 * SR)
    paths = {}
    for name, sound in (("original", song), ("louder", 2 * song)):
        paths[name] = str(folder / f"{name}.wav")
        sf.write(paths[name], sound, SR, subtype="PCM_24")
    return paths


def compare_job(files: dict[str, str], suspect: str) -> dict:
    return {"kind": "compare", "originalPath": files["original"], "suspectPath": files[suspect]}


def test_a_comparison_comes_with_a_text_and_a_question(files: dict[str, str]) -> None:
    part, answer = run_comparison_job(compare_job(files, "louder"))

    assert (part, answer["status"]) == ("result", "completed")
    (change,) = [c for c in answer["report"]["changes"] if c["type"] == "gain"]
    assert change["amount"] == pytest.approx(6.0, abs=0.2)
    assert "louder" in answer["text"]["text"]
    assert answer["question"]["schema"]["required"]
    json.dumps(answer)  # it can be sent


def test_the_same_file_twice_leaves_nothing_to_ask(files: dict[str, str]) -> None:
    _, answer = run_comparison_job(compare_job(files, "original"))

    assert answer["report"]["changes"] == []
    assert answer["question"] is None


def test_a_missing_file_is_reported_without_its_path(tmp_path: Path) -> None:
    missing = str(tmp_path / "missing.wav")

    part, answer = run_comparison_job({"kind": "compare", "originalPath": missing, "suspectPath": missing})

    assert (part, answer["status"]) == ("result", "failed")
    assert "missing.wav" not in answer["error"]


def test_the_answer_of_the_language_model_is_checked(files: dict[str, str]) -> None:
    _, first = run_comparison_job(compare_job(files, "louder"))
    ids = first["question"]["schema"]["required"]
    invented = json.dumps(dict.fromkeys(ids, "A guitar solo was added."))

    for answer in (invented, "no JSON"):
        part, second = run_comparison_job({"kind": "text", "report": first["report"], "answer": answer})
        assert part == "text"
        assert second["text"] == first["text"]


def test_the_report_has_changes_places_and_measurements() -> None:
    song = notes(SR, 20)

    result = report(song, np.concatenate([song[:7 * SR], song[11 * SR:]]))

    assert "cut" in [change["type"] for change in result["changes"]]
    assert result["scopes"]["edit"] == max(c["confidence"] for c in result["changes"] if c["scope"] == "edit")
    (cut,) = result["regions"]["cuts"]
    assert cut["missing"] == pytest.approx(4, abs=0.1)
    assert result["metrics"]["loudness"]["original"]["lufs"] < 0


def test_two_different_songs_are_not_compared() -> None:
    time = np.arange(12 * SR) / SR
    clicks = np.sin(2 * np.pi * 330 * time) * (time % 0.5 < 0.1)
    noise = np.random.default_rng(0).standard_normal(len(time)) * (time % 0.7 < 0.3)

    result = report((0.2 * clicks).astype(np.float32), (0.05 * noise).astype(np.float32))

    assert not result["comparable"]
    assert result["changes"] == [] and result["scopes"] == {} and not result["unnamed_change"]
    assert fixed_text(result)["text"] == TOO_DIFFERENT
