"""A small raw-waveform CNN and a SimCLR-style contrastive objective."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from audio_ml import SAMPLE_RATE, normalized


class AudioEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        channels = (1, 16, 32, 64, 128)
        for index, (kernel, stride) in enumerate(zip((128, 8, 8, 8), (32, 4, 4, 4))):
            layers.extend([nn.Conv1d(channels[index], channels[index + 1], kernel, stride, padding=kernel // 2, bias=False),
                           nn.GroupNorm(4, channels[index + 1]), nn.GELU()])
        self.backbone = nn.Sequential(*layers)
        self.projection = nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 64))

    def forward(self, waveform, project=False):
        representation = self.backbone(waveform[:, None, :]).mean(dim=-1)
        return F.normalize(self.projection(representation) if project else representation, dim=-1)


def contrastive_loss(first, second, temperature=0.2):
    if first.shape != second.shape or len(first) < 2:
        raise ValueError("Two equally shaped batches with at least two tracks are required")
    embeddings = F.normalize(torch.cat([first, second]), dim=-1)
    logits = embeddings @ embeddings.T / temperature
    logits = logits.masked_fill(torch.eye(len(logits), dtype=torch.bool, device=logits.device), -torch.inf)
    targets = (torch.arange(len(logits), device=logits.device) + len(first)) % len(logits)
    return F.cross_entropy(logits, targets)


def crop_view(waveform, rng, crop_samples):
    start = int(rng.integers(0, len(waveform) - crop_samples + 1))
    crop = np.array(waveform[start:start + crop_samples], dtype=np.float32, copy=True)
    crop -= crop.mean()
    crop /= max(float(np.sqrt(np.mean(crop.astype(np.float64) ** 2))), 1e-4)
    crop *= float(rng.uniform(0.5, 1.0))
    crop += rng.normal(0, 0.003, crop.shape).astype(np.float32)
    return crop


@torch.inference_mode()
def embed_audio(model, waveforms, device, crop_seconds=5, batch_size=32):
    model.eval()
    length = round(crop_seconds * SAMPLE_RATE)
    results = []
    for offset in range(0, len(waveforms), batch_size):
        clips = []
        for waveform in waveforms[offset:offset + batch_size]:
            for start in (0, (len(waveform) - length) // 2, len(waveform) - length):
                clip = np.array(waveform[start:start + length], dtype=np.float32, copy=True)
                clip -= clip.mean()
                clip /= max(float(np.sqrt(np.mean(clip.astype(np.float64) ** 2))), 1e-4)
                clips.append(clip)
        batch = torch.from_numpy(np.stack(clips)).to(device)
        embeddings = model(batch).cpu().numpy().reshape(-1, 3, 128).mean(axis=1)
        results.append(normalized(embeddings))
    return np.concatenate(results)
