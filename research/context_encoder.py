"""Waveform encoder with temporal context, statistics pooling, and optional distillation."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from audio_ml import SAMPLE_RATE, normalized
from contrastive import AudioEncoder


class ResidualContext(nn.Module):
    def __init__(self, dilation):
        super().__init__()
        self.block = nn.Sequential(nn.Conv1d(128, 128, 3, padding=dilation, dilation=dilation, bias=False),
                                   nn.GroupNorm(4, 128), nn.GELU())

    def forward(self, values):
        return (values + self.block(values)) / (2 ** .5)


class ContextEncoder(nn.Module):
    """Original convolutional frontend, followed by longer temporal context."""
    def __init__(self):
        super().__init__()
        self.backbone = AudioEncoder().backbone
        self.context = nn.Sequential(*(ResidualContext(d) for d in (1, 2, 4, 8)))
        self.embedding = nn.Sequential(nn.Linear(256, 128), nn.LayerNorm(128))
        self.projection = nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 64))
        self.teacher_head = nn.Linear(128, 512)

    def forward(self, waveform, project=False, teach=False):
        values = self.context(self.backbone(waveform[:, None, :]))
        deviation = values.var(dim=-1, correction=0).add(1e-5).sqrt()
        representation = F.normalize(self.embedding(torch.cat([values.mean(dim=-1), deviation], dim=-1)), dim=-1)
        if teach:
            return F.normalize(self.teacher_head(representation), dim=-1)
        return F.normalize(self.projection(representation), dim=-1) if project else representation


def teacher_loss(first, second, target):
    """Targets are detached frozen audio embeddings, never genre annotations."""
    target = F.normalize(target.detach(), dim=-1)
    return ((1 - (F.normalize(first, dim=-1) * target).sum(-1)).mean() +
            (1 - (F.normalize(second, dim=-1) * target).sum(-1)).mean()) / 2


@torch.inference_mode()
def embed_context(model, waveforms, batch_size=24):
    model.eval()
    vectors = []
    length = 5 * SAMPLE_RATE
    for offset in range(0, len(waveforms), batch_size):
        clips = []
        for waveform in waveforms[offset:offset + batch_size]:
            if len(waveform) < length:
                raise ValueError("Context encoder requires at least five seconds")
            for start in (0, (len(waveform) - length) // 2, len(waveform) - length):
                crop = np.array(waveform[start:start + length], dtype=np.float32, copy=True)
                crop -= crop.mean()
                crop /= max(float(np.sqrt(np.mean(crop.astype(np.float64) ** 2))), 1e-4)
                clips.append(crop)
        output = model(torch.from_numpy(np.stack(clips))).cpu().numpy().reshape(-1, 3, 128)
        vectors.append(normalized(output.mean(axis=1)))
    return np.concatenate(vectors)


class EmbeddingTransform:
    """Train-only mean centering, optionally followed by whitened PCA."""
    def __init__(self, kind="centered"):
        if kind not in ("centered", "pca64"):
            raise ValueError("Expected centered or pca64 transform")
        self.kind = kind

    def fit(self, values):
        self.mean = np.asarray(values).mean(axis=0)
        self.matrix = np.eye(values.shape[1], dtype=np.float32)
        if self.kind == "pca64":
            from sklearn.decomposition import PCA
            reducer = PCA(n_components=min(64, len(values) - 1, values.shape[1]), whiten=True, svd_solver="full").fit(values)
            self.mean = reducer.mean_
            self.matrix = reducer.components_.T / np.sqrt(np.maximum(reducer.explained_variance_, 1e-8))
        return self

    def transform(self, values):
        return normalized((np.asarray(values) - self.mean) @ self.matrix)

    def save(self, path):
        np.savez(path, kind=self.kind, mean=self.mean, matrix=self.matrix)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            result = cls(str(data["kind"]))
            result.mean, result.matrix = data["mean"].copy(), data["matrix"].copy()
        return result
