"""Loads the trained neural network and asks it about a sound."""

from pathlib import Path

import numpy as np
import torch

from model import SEGMENT_LEN, EditModel, normal_pictures, pitch_picture

MAX_SEGMENTS = 20  # must match MAX_SEGMENTS in API/main-api/src/audio/ai-result.ts


def segment_starts(length: int) -> np.ndarray:
    """Where the segments start: spread evenly over the whole song."""
    count = min(MAX_SEGMENTS, max(1, length // SEGMENT_LEN))
    return np.linspace(0, length - SEGMENT_LEN, count).astype(int)


def calibrate(answers: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """Turns the raw answers of the network into probabilities. Training found the best threshold for each edit; here the
    probabilities are moved so that each of these thresholds lands on 0.5."""
    return 1 / (1 + np.exp(-(answers - np.log(thresholds / (1 - thresholds)))))


class Detector:
    def __init__(self, weights: Path) -> None:
        saved = torch.load(weights, map_location="cpu")
        self.thresholds = np.array(saved["thresholds"])
        self.model = EditModel()
        self.model.load_state_dict(saved["state_dict"])
        self.model.eval()  # no dropout: the same sound always gets the same answer

    def edit_probabilities(self, sound: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """`sound` is mono at the rate SR. Returns where the segments start, and a row of probabilities for each."""
        if len(sound) < SEGMENT_LEN:
            sound = np.pad(sound, (0, SEGMENT_LEN - len(sound)))
        starts = segment_starts(len(sound))
        segments = torch.from_numpy(np.stack([sound[s:s + SEGMENT_LEN] for s in starts]).astype(np.float32))
        with torch.no_grad():
            answers = self.model(normal_pictures(segments), pitch_picture(segments))
        return starts, calibrate(answers.numpy(), self.thresholds)
