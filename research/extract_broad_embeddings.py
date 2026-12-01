"""Resumable feature extraction, with no label evaluation, for frozen encoders."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from broad_encoders import ROOT, benchmark_rows, embed_paths, load


def extract(name, device="auto", batch_size=4):
    torch.set_num_threads(4)
    device = "mps" if device == "auto" and torch.backends.mps.is_available() else "cpu" if device == "auto" else device
    rows = benchmark_rows()
    stamp = {"references_sha256": hashlib.sha256((ROOT / "research/broad_model_references.json").read_bytes()).hexdigest(), "ids": [r["id"] for r in rows], "sha256": [r["audio_sha256"] for r in rows],
             "encoder": name, "version": "native-rate-3crop-v1", "source_sha256": hashlib.sha256((ROOT / "research/broad_encoders.py").read_bytes()).hexdigest()}
    folder = ROOT / "research/data/broad_cache"
    folder.mkdir(exist_ok=True)
    path, progress = folder / f"{name}.npy", folder / f"{name}.json"
    shape = (len(rows), 13, 768) if name == "mert95" else (len(rows), 512)
    done = 0
    if progress.exists() and path.exists():
        old = json.loads(progress.read_text())
        if old["stamp"] != stamp:
            raise ValueError("Encoder cache differs from frozen rows/configuration")
        done = old["done"]
        values = np.lib.format.open_memmap(path, mode="r+")
    else:
        values = np.lib.format.open_memmap(path, mode="w+", dtype="float32", shape=shape)
    if done == len(rows):
        print(f"{name}: matching complete cache", flush=True)
        return
    model = load(name, device)
    started = time.perf_counter()
    print(f"{name}: {device}, {len(rows)} excerpts, starting at {done}", flush=True)
    for offset in range(done, len(rows), batch_size):
        batch = rows[offset:offset + batch_size]
        vectors = embed_paths(model, [Path(r["resolved_audio_path"]) for r in batch], name, device)
        if not np.isfinite(vectors).all(): raise ValueError("Nonfinite reference embeddings")
        values[offset:offset + len(batch)] = vectors
        values.flush()
        progress.write_text(json.dumps({"stamp": stamp, "done": offset + len(batch), "device": device, "elapsed_seconds_this_resume": time.perf_counter() - started}, indent=2) + "\n")
        if offset % (10 * batch_size) == 0 or offset + len(batch) == len(rows):
            print(f"{name}: {offset + len(batch)}/{len(rows)} in {time.perf_counter() - started:.1f}s", flush=True)
    del model
    if device == "mps": torch.mps.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", choices=("mert95", "clmr", "panns6_native", "panns10"), required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    extract(args.encoder, args.device, args.batch_size)
