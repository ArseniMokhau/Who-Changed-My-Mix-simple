"""The neural network that hears changes of speed and pitch, and the pictures it looks at.

It is a network for pictures, so every 3-second segment is first turned into spectrograms: pictures with time from
left to right, pitch from bottom to top, and loudness as brightness. How it was trained is in the full project."""

from functools import cache

import torch
import torchaudio
from torch import nn

SR = 22050  # sound samples per second
SEGMENT_SEC = 3
SEGMENT_LEN = SR * SEGMENT_SEC
EDITS = ["time_stretch", "pitch_shift", "resample"]  # one yes/no answer for each

# The pitch picture: 36 steps for each of the 5 octaves above 220 Hz
PITCH_FFT = 4096
LOWEST_HZ = 220.0
OCTAVES = 5
STEPS_PER_OCTAVE = 36

to_decibels = torchaudio.transforms.AmplitudeToDB(top_db=80)
normal_spectrogram = torchaudio.transforms.Spectrogram(n_fft=512, hop_length=128)
pitch_spectrogram = torchaudio.transforms.Spectrogram(n_fft=PITCH_FFT, hop_length=1024)


def same_scale(pictures: torch.Tensor) -> torch.Tensor:
    """Gives all pictures the same contrast, so that a quiet song looks like a loud one."""
    return pictures / (pictures.std(dim=(1, 2, 3), keepdim=True) + 1e-6)


def normal_pictures(sounds: torch.Tensor) -> torch.Tensor:
    """Two pictures of every sound: the usual spectrogram, and one that only shows what changes over time.

    The second one hides the tone colour of the song, which says nothing about edits.
    (sounds, samples) -> (sounds, 2, frequencies, moments)"""
    loudness = to_decibels(normal_spectrogram(sounds).unsqueeze(1))
    usual = same_scale(loudness - loudness.mean(dim=(1, 2, 3), keepdim=True))
    only_changes = same_scale(loudness - loudness.mean(dim=3, keepdim=True))
    return torch.cat([usual, only_changes], dim=1)


@cache
def pitch_filters() -> torch.Tensor:
    """How much each frequency of the spectrogram counts for each step of the pitch picture.

    A step counts most in its middle and fades out towards its neighbours."""
    centres = LOWEST_HZ * 2 ** (torch.arange(-1, STEPS_PER_OCTAVE * OCTAVES + 1) / STEPS_PER_OCTAVE)
    below, middle, above = centres[:-2], centres[1:-1], centres[2:]
    hz = torch.linspace(0, SR / 2, PITCH_FFT // 2 + 1)[:, None]
    rising = (hz - below) / (middle - below)
    falling = (above - hz) / (above - middle)
    filters = torch.minimum(rising, falling).clamp(min=0)
    return filters / (filters.sum(0) + 1e-9)


def pitch_picture(sounds: torch.Tensor) -> torch.Tensor:
    """A picture with even steps in pitch, fine enough to show a third of a semitone.

    (sounds, samples) -> (sounds, 1, 180, moments)"""
    power = pitch_spectrogram(sounds).transpose(1, 2) @ pitch_filters()
    loudness = to_decibels(power.transpose(1, 2).unsqueeze(1))
    return same_scale(loudness - loudness.mean(dim=2, keepdim=True))


def block(channels_in: int, channels_out: int) -> nn.Sequential:
    """Two layers that look for small patterns. Then the picture is made half as large."""
    return nn.Sequential(
        nn.Conv2d(channels_in, channels_out, 3, padding=1),
        nn.BatchNorm2d(channels_out),
        nn.ReLU(),
        nn.Conv2d(channels_out, channels_out, 3, padding=1),
        nn.BatchNorm2d(channels_out),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


class EditModel(nn.Module):
    """One part looks at the normal pictures, a smaller one at the pitch picture. The last layer joins what both saw.

    The names `features`, `pitch` and `head` are also in the weights file, so they cannot be changed here alone."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(2, 24, 5, stride=2, padding=2),
            nn.BatchNorm2d(24),
            nn.ReLU(),
            block(24, 32),
            block(32, 64),
            block(64, 128),
            block(128, 128),
        )
        self.pitch = nn.Sequential(block(1, 24), block(24, 48), block(48, 64))
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(128 + 64, len(EDITS)))

    def forward(self, normal: torch.Tensor, pitch: torch.Tensor) -> torch.Tensor:
        seen = self.features(normal).mean(dim=(2, 3))
        seen_in_pitch = self.pitch(pitch).mean(dim=(2, 3))
        return self.head(torch.cat([seen, seen_in_pitch], dim=1))
