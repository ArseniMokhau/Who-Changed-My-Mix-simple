"""Separates a mix into drums, bass, vocals and the rest with Hybrid Demucs, a trained model that comes with torchaudio.

It is downloaded on first use (320 MB). A graphics card is used if there is one."""

from functools import cache

import numpy as np
import torch
import torchaudio

SR = 44100
STEMS = ("drums", "bass", "other", "vocals")  # in the order of the model
CHUNK = 20 * SR  # long songs are done in parts of 20 s
OVERLAP = 2 * SR  # that fade into each other over 2 s
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@cache
def load_separator() -> torch.nn.Module:
    """Loaded once, with the first song."""
    return torchaudio.pipelines.HDEMUCS_HIGH_MUSDB.get_model().to(DEVICE).eval()


def separate_chunk(chunk: np.ndarray) -> np.ndarray:
    """(samples) -> (stems, samples). The model wants stereo and always the same length."""
    padded = np.pad(chunk, (0, CHUNK - len(chunk))).astype(np.float32)
    stereo = torch.from_numpy(padded).to(DEVICE).expand(1, 2, -1)
    with torch.inference_mode():
        stems = load_separator()(stereo)[0].mean(dim=1)
    return stems.cpu().numpy()[:, :len(chunk)]


def separate(sound: np.ndarray) -> dict[str, np.ndarray]:
    """`sound` is mono at the rate SR."""
    mean, spread = float(sound.mean()), float(sound.std()) + 1e-9
    result = np.zeros((len(STEMS), len(sound)), dtype=np.float32)
    weight = np.zeros(len(sound), dtype=np.float32)
    # quiet at both ends, so that neighbouring parts add up smoothly
    fade = np.minimum(np.arange(1, CHUNK + 1), np.arange(CHUNK, 0, -1)).clip(max=OVERLAP).astype(np.float32) / OVERLAP
    for start in range(0, max(1, len(sound) - OVERLAP), CHUNK - OVERLAP):
        chunk = sound[start:start + CHUNK]
        end = start + len(chunk)
        result[:, start:end] += separate_chunk((chunk - mean) / spread) * fade[:len(chunk)]
        weight[start:end] += fade[:len(chunk)]
    result = result / np.maximum(weight, 1e-9) * spread
    return dict(zip(STEMS, result, strict=True))
