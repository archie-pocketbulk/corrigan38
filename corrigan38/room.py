"""Training-only mixtures of log-mel clips and recordings from the target environment."""

import math

import torch

from . import speech


def mix(foreground: torch.Tensor, background: torch.Tensor, snr_db: torch.Tensor) -> torch.Tensor:
    """Mix uncorrelated sources at a per-utterance power ratio. Inputs are log power."""
    signal = (foreground.exp() - speech.SILENCE).clamp_min(0)
    noise = (background.exp() - speech.SILENCE).clamp_min(0)
    ratio = signal.mean((1, 2), keepdim=True) / noise.mean((1, 2), keepdim=True).clamp_min(1e-12)
    added = noise * ratio * 10 ** (-snr_db.reshape(-1, 1, 1) / 10)
    return (signal + added + speech.SILENCE).log()


def muffle(frames: torch.Tensor, cutoff: torch.Tensor, loss_db: torch.Tensor) -> torch.Tensor:
    """Roll off the highest mel bands, as a proxy for a muffled microphone."""
    bands = torch.arange(frames.shape[2], device=frames.device)
    slope = (bands - cutoff.reshape(-1, 1, 1)).clamp_min(0) / 8
    lost = slope.clamp_max(1) * loss_db.reshape(-1, 1, 1)
    return (frames - lost * (math.log(10) / 10)).clamp_min(math.log(speech.SILENCE))


def augment(frames: torch.Tensor, recordings: torch.Tensor) -> torch.Tensor:
    """Draw a new background window and channel response per example."""
    count, length, bands = frames.shape
    if recordings.shape[1] < length or recordings.shape[2] != bands:
        raise ValueError("backgrounds must span the longest input and use the same mel bands")
    with torch.device(frames.device):
        tracks = torch.randint(len(recordings), (count, 1))
        start = torch.randint(recordings.shape[1] - length + 1, (count, 1))
        windows = recordings[tracks, start + torch.arange(length)]
        mixed = mix(frames, windows, 5 + torch.rand(count) * 17)
        filtered = muffle(mixed, 18 + torch.rand(count) * 15, torch.rand(count) * 22)
        return torch.where(torch.rand(count, 1, 1) < 0.65, filtered, mixed)


def load_backgrounds(paths: list, limit: int, device: str) -> torch.Tensor:
    """Use contiguous windows from explicitly selected background-only WAVs."""
    tracks = []
    for path in paths:
        samples = speech.read_wav(path)
        for start in range(0, len(samples), 10 * speech.RATE):
            chunk = speech.log_mel(samples[start : start + 10 * speech.RATE])
            if len(chunk) >= limit:
                tracks.append(torch.from_numpy(chunk[:limit]))
    if not tracks:
        raise ValueError("need a background WAV at least as long as the model window")
    return torch.stack(tracks).to(device)
