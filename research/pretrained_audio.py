"""Verified official PANNs Cnn6 adapter, kept separate from our learned encoder."""

import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.signal import resample_poly
import torch

from audio_ml import SAMPLE_RATE, normalized


ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "research/data/pretrained/panns"


def verify_reference(download=False):
    reference = json.loads((ROOT / "research/pretrained_reference.json").read_text())
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    for name, spec in reference["files"].items():
        path = DIRECTORY / name
        if not path.exists() and download:
            partial = path.with_suffix(path.suffix + ".part")
            subprocess.run(["curl", "--fail", "--location", "--retry", "2", "--max-time", "180", "--output", str(partial), spec["url"]], check=True)
            if hashlib.sha256(partial.read_bytes()).hexdigest() != spec["sha256"]:
                raise ValueError(f"Downloaded reference checksum mismatch: {name}")
            partial.replace(path)
        if not path.exists():
            raise FileNotFoundError("Run research/benchmark_pretrained.py --download after installing requirements-pretrained.txt")
        if hashlib.sha256(path.read_bytes()).hexdigest() != spec["sha256"]:
            raise ValueError(f"Pretrained reference checksum mismatch: {name}")
    return reference


def load_encoder(download=False):
    verify_reference(download)
    try:
        import torchlibrosa  # noqa: F401
    except ImportError as error:
        raise ImportError("Install research/requirements-pretrained.txt first") from error
    sys.path.insert(0, str(DIRECTORY))
    spec = importlib.util.spec_from_file_location("verified_panns_models", DIRECTORY / "source_models.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.Cnn6(32000, 1024, 320, 64, 50, 14000, 527)
    checkpoint = torch.load(DIRECTORY / "Cnn6.pth", map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
    model.requires_grad_(False)
    return model


def resample_views(waveform, seconds=5):
    size = round(seconds * SAMPLE_RATE)
    if len(waveform) < size:
        raise ValueError(f"At least {seconds} seconds of audio required")
    views = [resample_poly(np.asarray(waveform[start:start + size], dtype=np.float32), 2, 1).astype(np.float32)
             for start in (0, (len(waveform) - size) // 2, len(waveform) - size)]
    return np.stack(views)


@torch.inference_mode()
def embed_pretrained(model, waveforms, batch_size=4, progress=None):
    model.eval()
    vectors = []
    for offset in range(0, len(waveforms), batch_size):
        views = np.concatenate([resample_views(wave) for wave in waveforms[offset:offset + batch_size]])
        embeddings = model(torch.from_numpy(views))["embedding"].cpu().numpy().reshape(-1, 3, 512)
        vectors.append(normalized(normalized(embeddings).mean(axis=1)))
        if progress and (offset // batch_size) % 20 == 0:
            progress(f"Pretrained embeddings {min(offset + batch_size, len(waveforms))}/{len(waveforms)}", flush=True)
    return np.concatenate(vectors)
