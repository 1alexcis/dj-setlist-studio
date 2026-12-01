"""Pinned frozen encoders for the broader benchmark; all weights remain local."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import types

import numpy as np
import torch

from audio_ml import normalized, read_audio


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "research/broad_model_references.json"


def verify(name):
    ref = json.loads(REFERENCE.read_text())[name]
    folder = ROOT / "research/data/pretrained" / ("panns" if name == "panns10" else name)
    for file, entry in ref["files"].items():
        if hashlib.sha256((folder / file).read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(f"Frozen reference changed: {name}/{file}")
    return folder


def load(name, device="cpu"):
    if name == "mert95":
        path = verify(name)
        os.environ.setdefault("HF_HOME", str(ROOT / ".venv/hf-cache"))
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        from transformers import AutoModel
        model = AutoModel.from_pretrained(path, trust_remote_code=True, local_files_only=True)
    elif name == "clmr":
        path = verify(name)
        package = types.ModuleType("official_clmr_benchmark")
        package.__path__ = [str(path)]
        sys.modules[package.__name__] = package
        for module_name in ("model", "sample_cnn"):
            spec = importlib.util.spec_from_file_location(f"{package.__name__}.{module_name}", path / f"{module_name}.py")
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module
            spec.loader.exec_module(module)
        model = module.SampleCNN(strides=[3] * 9, supervised=False, out_dim=50)
        model.fc = torch.nn.Identity()
        values = torch.load(path / "clmr_checkpoint_10000.pt", map_location="cpu", weights_only=True)
        model.load_state_dict({k.removeprefix("encoder."): v for k, v in values.items() if k.startswith("encoder.")}, strict=True)
    elif name in ("panns6_native", "panns10"):
        from pretrained_audio import load_encoder, verify_reference, DIRECTORY
        if name == "panns6_native":
            model = load_encoder()
        else:
            verify(name)
            verify_reference()
            spec = importlib.util.spec_from_file_location("panns_broad_official", DIRECTORY / "source_models.py")
            sys.path.insert(0, str(DIRECTORY))
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            model = module.Cnn10(32000, 1024, 320, 64, 50, 14000, 527)
            model.load_state_dict(torch.load(DIRECTORY / "Cnn10.pth", map_location="cpu", weights_only=True)["model"], strict=True)
    else:
        raise ValueError("Unknown frozen encoder")
    return model.to(device).eval().requires_grad_(False)


def input_views(samples, rate, name):
    length = 59049 if name == "clmr" else 5 * rate
    if len(samples) < length:
        raise ValueError("Clip is too short for the reference encoder")
    crops = []
    for start in (0, (len(samples) - length) // 2, len(samples) - length):
        crop = np.array(samples[start:start + length], dtype=np.float32, copy=True)
        if name == "mert95":
            crop = (crop - crop.mean()) / np.sqrt(crop.var() + 1e-7)
        crops.append(crop)
    return np.stack(crops)


@torch.inference_mode()
def embed_paths(model, paths, name, device="cpu"):
    rate = 24000 if name == "mert95" else 22050 if name == "clmr" else 32000
    inputs = np.concatenate([input_views(read_audio(path, sample_rate=rate), rate, name) for path in paths])
    batch = torch.from_numpy(inputs).to(device)
    if name == "mert95":
        output = model(batch, output_hidden_states=True)
        # Normalize each time-pooled crop before averaging crops; keep all layers
        # so predeclared layer choices do not require another audio inference.
        pooled = torch.stack([layer.mean(dim=1) for layer in output.hidden_states], dim=1).cpu().numpy()
        pooled = normalized(pooled).reshape(len(paths), 3, 13, 768).mean(axis=1)
        return normalized(pooled)
    if name == "clmr":
        values = model(batch[:, None, :])
    else:
        values = model(batch)["embedding"]
    values = values.cpu().numpy().reshape(len(paths), 3, 512)
    return normalized(normalized(values).mean(axis=1))


def benchmark_rows():
    from audio_ml import dataset_rows
    previous = [r for r in dataset_rows(ROOT / "research/data/music4all") if r["split"] != "test"]
    audit = [json.loads(x) for x in (ROOT / "research/data/fresh_audit_v1/audit.jsonl").read_text().splitlines()]
    for row in audit:
        row["resolved_audio_path"] = str(ROOT / "research/data/fresh_audit_v1" / row["audio_relative_path"])
    return previous + audit
