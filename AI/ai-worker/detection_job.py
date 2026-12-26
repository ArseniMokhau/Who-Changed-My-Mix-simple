"""The job behind "Verify a file": does this one file sound as if its speed or pitch was changed?"""

from datetime import UTC, datetime
from functools import cache

import librosa
import numpy as np

from detector import Detector
from model import EDITS, SEGMENT_LEN, SR
from settings import WEIGHTS

THRESHOLD = 0.5


@cache
def load_detector() -> Detector:
    """Loaded once, with the first job."""
    if not WEIGHTS.exists():
        raise FileNotFoundError(f"No trained weights at {WEIGHTS}. The README says where they come from.")
    return Detector(WEIGHTS)


def model_version() -> str:
    """The name of the weights file and when it was written."""
    written = datetime.fromtimestamp(WEIGHTS.stat().st_mtime, tz=UTC)
    return f"{WEIGHTS.name}@{written.isoformat(timespec='seconds')}"


def describe_segment(index: int, start: int, edits: np.ndarray) -> dict:
    """`edits` has the probability of every edit in this segment."""
    probabilities = {"original": 1 - edits.max()} | dict(zip(EDITS, edits, strict=True))
    return {
        "index": index,
        "startSec": round(int(start) / SR, 2),
        "endSec": round((int(start) + SEGMENT_LEN) / SR, 2),
        "probs": {name: round(float(p), 4) for name, p in probabilities.items()},
    }


def summarise(starts: np.ndarray, edits: np.ndarray) -> dict:
    """The answer for the whole file. `edits` has a row for every segment and a column for every edit.

    The score is the average probability of the most likely edit."""
    average = edits.mean(axis=0)
    strongest = int(average.argmax())
    score = float(average[strongest])
    changed = score > THRESHOLD
    return {
        "score": round(score, 4),
        "isManipulated": changed,
        "label": EDITS[strongest] if changed else "original",
        "segments": [describe_segment(i, start, row) for i, (start, row) in enumerate(zip(starts, edits, strict=True))],
    }


def run_detection_job(job: dict) -> dict:
    """The answer for the API. A failure is an answer too, so that nobody waits forever."""
    try:
        detector = load_detector()
        sound, _ = librosa.load(job["filePath"], sr=SR, mono=True)
        summary = summarise(*detector.edit_probabilities(sound))
        return {"metadataId": job["metadataId"], "status": "completed", "modelVersion": model_version(), **summary}
    except Exception as error:  # noqa: BLE001 - whatever happens, the API must hear about it
        return {"metadataId": job["metadataId"], "status": "failed", "error": str(error) or "The analysis failed."}
