"""The detector with an untrained network, and the summary of its answers."""

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

import detection_job
from detection_job import run_detection_job, summarise
from detector import MAX_SEGMENTS, Detector, calibrate, segment_starts
from model import EDITS, SEGMENT_LEN, SR, EditModel

NOISE = np.random.default_rng(0).standard_normal(4 * SEGMENT_LEN).astype(np.float32) * 0.1
STARTS = np.array([0, SEGMENT_LEN])


@pytest.fixture
def weights(tmp_path: Path) -> Path:
    path = tmp_path / "weights.pt"
    torch.save({"state_dict": EditModel().state_dict(), "thresholds": [0.5] * len(EDITS)}, path)
    return path


def test_one_answer_per_segment_and_edit(weights: Path) -> None:
    starts, edits = Detector(weights).edit_probabilities(NOISE)

    assert len(starts) == 4
    assert edits.shape == (4, len(EDITS))
    assert ((edits >= 0) & (edits <= 1)).all()


def test_a_segment_scores_the_same_alone_and_in_a_batch(weights: Path) -> None:
    detector = Detector(weights)

    _, alone = detector.edit_probabilities(NOISE)
    _, together = detector.edit_probabilities(np.concatenate([NOISE, 50 * NOISE]))

    assert np.allclose(alone, together[:4], atol=1e-4)


def test_short_sounds_are_padded_and_long_ones_are_sampled(weights: Path) -> None:
    assert len(Detector(weights).edit_probabilities(NOISE[:1000])[0]) == 1
    assert len(segment_starts(100 * SEGMENT_LEN)) == MAX_SEGMENTS


def test_the_threshold_of_an_edit_becomes_one_half() -> None:
    threshold = np.array([0.8])
    raw_answer = np.log(threshold / (1 - threshold))

    assert calibrate(raw_answer, threshold) == pytest.approx(0.5)


def test_the_score_is_the_average_of_the_most_likely_edit() -> None:
    summary = summarise(STARTS, np.array([[0.7, 0.9, 0.1], [0.6, 0.8, 0.1]]))

    assert (summary["score"], summary["isManipulated"], summary["label"]) == (0.85, True, "pitch_shift")
    assert summary["segments"][1] == {
        "index": 1, "startSec": 3.0, "endSec": 6.0,
        "probs": {"original": 0.2, "time_stretch": 0.6, "pitch_shift": 0.8, "resample": 0.1}}


def test_a_file_without_a_likely_edit_is_original() -> None:
    summary = summarise(STARTS, np.array([[0.9, 0.1, 0.1], [0.1, 0.2, 0.2]]))

    assert (summary["score"], summary["isManipulated"], summary["label"]) == (0.5, False, "original")


def test_the_job_answers_with_the_model_and_the_result(weights: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    detection_job.load_detector.cache_clear()
    monkeypatch.setattr(detection_job, "WEIGHTS", weights)
    sf.write(tmp_path / "song.wav", NOISE, SR)

    answer = run_detection_job({"metadataId": "a", "filePath": str(tmp_path / "song.wav")})

    assert (answer["metadataId"], answer["status"], len(answer["segments"])) == ("a", "completed", 4)
    assert answer["modelVersion"].startswith("weights.pt@")


def test_a_failure_is_reported_with_its_reason(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    detection_job.load_detector.cache_clear()
    monkeypatch.setattr(detection_job, "WEIGHTS", tmp_path / "missing.pt")

    answer = run_detection_job({"metadataId": "a", "filePath": "song.wav"})

    assert answer["status"] == "failed"
    assert "missing.pt" in answer["error"]
