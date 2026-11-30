"""Validation-only ablations, additional CNN seeds, fusion, and cross-section matching.

The original test results remain archived. This script never evaluates test labels.
"""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time

import numpy as np
import torch

from audio_ml import SAMPLE_RATE, build_cache, extract_features, manifest_digest, retrieval_metrics
from contrastive import AudioEncoder, contrastive_loss, crop_view, embed_audio
from representations import CANDIDATES, FeatureRepresentation, fuse, identification_metrics
from run_experiment import ROOT, choose_device, write_json


def train_seed(seed, rows, waves, destination, epochs, device):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    encoder = AudioEncoder().to(device)
    optimizer = torch.optim.AdamW(encoder.parameters(), lr=0.0003, weight_decay=0.0001)
    training = np.array([i for i, row in enumerate(rows) if row["split"] == "train"])
    best_score, best_epoch, history = -1, None, []
    path = destination / f"encoder_seed{seed}.pt"
    for epoch in range(1, epochs + 1):
        encoder.train()
        rng = np.random.default_rng(seed + epoch)
        order, losses = rng.permutation(training), []
        for offset in range(0, len(order), 32):
            batch = order[offset:offset + 32]
            if len(batch) < 2:
                continue
            first, second = [torch.from_numpy(np.stack([crop_view(waves[i], rng, 5 * SAMPLE_RATE) for i in batch])).to(device) for _ in range(2)]
            optimizer.zero_grad(set_to_none=True)
            loss = contrastive_loss(encoder(first, project=True), encoder(second, project=True), 0.2)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(encoder.parameters(), 5)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        record = {"epoch": epoch, "loss": float(np.mean(losses)), "validation_map_at_10": None}
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            vectors = embed_audio(encoder, waves, device)
            score, _ = retrieval_metrics(vectors, rows, "validation", seed=42)
            record["validation_map_at_10"] = score["map_at_10"]
            if score["map_at_10"] > best_score:
                best_score, best_epoch = score["map_at_10"], epoch
                torch.save({"model_state": {key: value.detach().cpu() for key, value in encoder.state_dict().items()},
                            "config": {"training_crop_seconds": 5}, "seed": seed, "epoch": epoch}, path)
        history.append(record)
        print(f"Seed {seed} epoch {epoch}/{epochs}: loss {record['loss']:.3f}, validation {record['validation_map_at_10']}", flush=True)
    write_json(destination / f"history_seed{seed}.json", history)
    encoder.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model_state"])
    return encoder, best_epoch


def run(args):
    started = time.perf_counter()
    torch.set_num_threads(4)
    device = choose_device(args.device)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_development"
    destination = ROOT / "research/runs" / run_id
    destination.mkdir(parents=True)
    write_json(destination / "status.json", {"status": "running"})
    test = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "research", "-p", "test_*.py"], cwd=ROOT, text=True, capture_output=True)
    (destination / "tests.txt").write_text(test.stdout + test.stderr)
    if test.returncode:
        raise RuntimeError("Tests failed")
    original = ROOT / json.loads((ROOT / "research/runs/latest.json").read_text())["run"]
    original_config = json.loads((original / "config.json").read_text())
    if original_config["seed"] != 42 or original_config["epochs"] != args.epochs:
        raise ValueError("Seed comparison requires the archived 30-epoch seed-42 run")
    rows_all, waves_all, features_all = build_cache(ROOT / "research/data/music4all", ROOT / "research/data/model_cache")
    if manifest_digest(rows_all) != original_config["manifest_sha256"]:
        raise ValueError("Dataset differs from the archived run")
    keep = np.array([i for i, row in enumerate(rows_all) if row["split"] != "test"])
    rows = [rows_all[i] for i in keep]
    # Only 905 training/development recordings enter any new experiment.
    waves, features = np.asarray(waves_all[keep]), features_all[keep]
    del waves_all
    train = np.array([row["split"] == "train" for row in rows])
    validation = np.array([i for i, row in enumerate(rows) if row["split"] == "validation"])
    config = {"run_id": run_id, "source_run": str(original.relative_to(ROOT)), "epochs": args.epochs,
              "new_seeds": [7, 2026], "reference_seed": 42, "device": str(device),
              "split_counts": dict(Counter(row["split"] for row in rows)), "test_evaluated": False,
              "manifest_sha256": manifest_digest(rows_all), "development_manifest_sha256": manifest_digest(rows),
              "feature_candidates": list(CANDIDATES), "fusion_weights": [0.25, 0.5, 0.75],
              "selection": "Maximum validation mAP@10 among audio-only representations and fusions; supervised LDA reported separately",
              "identification": "First 5 seconds query vs last 5 seconds gallery; all 105 validation recordings, no overlap",
              "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
              "git_worktree_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()),
              "code_sha256": {name: hashlib.sha256((ROOT / "research" / name).read_bytes()).hexdigest() for name in ("develop_similarity.py", "representations.py", "audio_ml.py", "contrastive.py")},
              "software": {name: importlib.metadata.version(name) for name in ("numpy", "scipy", "librosa", "torch", "scikit-learn")}}
    write_json(destination / "config.json", config)
    feature_vectors, representations = {}, {}
    metrics = {"run_id": run_id, "protocol": config, "validation_retrieval": {}, "identification": {}, "seeds": {}}
    for kind in CANDIDATES:
        representation = FeatureRepresentation(kind).fit(features[train], [row["sampling_genre"] for row in rows if row["split"] == "train"])
        vectors = representation.transform(features)
        representations[kind], feature_vectors[kind] = representation, vectors
        metrics["validation_retrieval"][kind], _ = retrieval_metrics(vectors, rows, "validation")
        print(f"{kind}: validation mAP@10={metrics['validation_retrieval'][kind]['map_at_10']:.4f}", flush=True)
    encoders, cnn_vectors = {}, {}
    for seed in (42, 7, 2026):
        if seed == 42:
            encoder = AudioEncoder().to(device)
            checkpoint = torch.load(original / "encoder.pt", map_location="cpu", weights_only=True)
            encoder.load_state_dict(checkpoint["model_state"])
            epoch = checkpoint["epoch"]
            shutil.copy2(original / "encoder.pt", destination / "encoder_seed42.pt")
        else:
            encoder, epoch = train_seed(seed, rows, waves, destination, args.epochs, device)
        encoders[seed] = encoder
        cnn_vectors[seed] = embed_audio(encoder, waves, device)
        summary, _ = retrieval_metrics(cnn_vectors[seed], rows, "validation")
        name = f"cnn_seed{seed}"
        metrics["validation_retrieval"][name] = summary
        metrics["seeds"][str(seed)] = {"best_epoch": epoch, "validation": summary}
    # Seed 42 is fixed for fusion; choosing the best seed would add another selection.
    fusion_specs = {}
    for kind in ("standard", "balanced", "pca64"):
        for weight in config["fusion_weights"]:
            name = f"fusion_{kind}_{weight}"
            vectors = fuse(feature_vectors[kind], cnn_vectors[42], weight)
            feature_vectors[name] = vectors
            fusion_specs[name] = {"feature_kind": kind, "feature_weight": weight, "cnn_seed": 42}
            metrics["validation_retrieval"][name], _ = retrieval_metrics(vectors, rows, "validation")
    candidates = {**feature_vectors, **{f"cnn_seed{seed}": vectors for seed, vectors in cnn_vectors.items()}}
    eligible = [name for name in candidates if name != "supervised_lda"]
    winner = max(eligible, key=lambda name: metrics["validation_retrieval"][name]["map_at_10"])
    metrics["selected"] = winner
    metrics["selection_warning"] = "Development scores used for model/weight selection; not an unbiased new test result. Original test not reopened."
    # Cross-section identity uses no genre labels and never enters selection.
    first = np.asarray(waves[validation, :5 * SAMPLE_RATE])
    last = np.asarray(waves[validation, -5 * SAMPLE_RATE:])
    first_features = np.stack([extract_features(x) for x in first])
    last_features = np.stack([extract_features(x) for x in last])
    ids = [rows[i]["id"] for i in validation]
    cross = {}
    for kind, representation in representations.items():
        cross[kind] = (representation.transform(first_features), representation.transform(last_features))
    for seed, encoder in encoders.items():
        cross[f"cnn_seed{seed}"] = (embed_audio(encoder, first, device), embed_audio(encoder, last, device))
    for name, spec in fusion_specs.items():
        cross[name] = tuple(fuse(cross[spec["feature_kind"]][j], cross["cnn_seed42"][j], spec["feature_weight"]) for j in (0, 1))
    for name, (q, g) in cross.items():
        metrics["identification"][name] = identification_metrics(q, g, ids)
    # Keep only the selected executable representation for interactive use.
    if winner in fusion_specs:
        selected_spec = {"type": "fusion", **fusion_specs[winner]}
        representations[selected_spec["feature_kind"]].save(destination / "feature_transform.npz")
    elif winner.startswith("cnn_seed"):
        selected_spec = {"type": "cnn", "cnn_seed": int(winner.removeprefix("cnn_seed"))}
    else:
        selected_spec = {"type": "feature", "feature_kind": winner}
        representations[winner].save(destination / "feature_transform.npz")
    selected_spec.update({"name": winner, "index_scope": "800 training + 105 validation; original test excluded"})
    write_json(destination / "selected_model.json", selected_spec)
    np.savez(destination / "retrieval_index.npz", ids=np.array([row["id"] for row in rows]), vectors=candidates[winner])
    metrics["elapsed_seconds"] = time.perf_counter() - started
    write_json(destination / "metrics.json", metrics)
    from report_development import create_report
    create_report(destination)
    write_json(destination / "status.json", {"status": "complete"})
    report = ROOT / "research/results" / run_id
    report.mkdir()
    for path in destination.iterdir():
        if path.suffix in (".json", ".txt", ".md"):
            shutil.copy2(path, report / path.name)
    shutil.copytree(destination / "figures", report / "figures")
    write_json(ROOT / "research/runs/development_latest.json", {"run": str(destination.relative_to(ROOT))})
    write_json(ROOT / "research/results/development_latest.json", {"report": str(report.relative_to(ROOT))})
    print(f"Completed {run_id}; selected {winner}; {metrics['elapsed_seconds']:.1f}s", flush=True)
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--device", choices=("cpu", "auto", "mps", "cuda"), default="auto")
    args = parser.parse_args()
    run(args)
