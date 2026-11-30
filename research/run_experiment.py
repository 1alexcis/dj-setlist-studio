"""Run and archive the audio-only baseline and raw-waveform contrastive CNN."""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import random
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from audio_ml import SAMPLE_RATE, build_cache, manifest_digest, retrieval_metrics, scaled_baseline
from contrastive import AudioEncoder, contrastive_loss, crop_view, embed_audio


ROOT = Path(__file__).resolve().parents[1]


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def choose_device(requested):
    if requested != "auto":
        return torch.device(requested)
    return torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")


def probe(vectors, rows, split):
    train = np.array([row["split"] == "train" for row in rows])
    heldout = np.array([row["split"] == split for row in rows])
    labels = np.array([row["sampling_genre"] for row in rows])
    classifier = LogisticRegression(C=1, max_iter=2000, class_weight="balanced", random_state=42).fit(vectors[train], labels[train])
    predictions = classifier.predict(vectors[heldout])
    classes = sorted(set(labels))
    return {"accuracy": float(accuracy_score(labels[heldout], predictions)),
            "macro_f1": float(f1_score(labels[heldout], predictions, labels=classes, average="macro", zero_division=0)),
            "classes": classes, "confusion_matrix": confusion_matrix(labels[heldout], predictions, labels=classes).tolist(),
            "note": "A supervised linear probe trained on training-set weak genre labels; not the contrastive objective."}


def run(args):
    started = time.perf_counter()
    seed = args.seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    device = choose_device(args.device)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + f"_seed{seed}"
    destination = ROOT / "research" / "runs" / run_id
    destination.mkdir(parents=True, exist_ok=False)
    write_json(destination / "status.json", {"status": "running"})
    try:
        test = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "research", "-p", "test_*.py"], cwd=ROOT, text=True, capture_output=True)
        (destination / "tests.txt").write_text(test.stdout + test.stderr)
        if test.returncode:
            raise RuntimeError("Tests failed; see tests.txt")
        config = {"seed": seed, "epochs": args.epochs, "batch_size": args.batch_size,
                  "learning_rate": 0.0003, "weight_decay": 0.0001, "temperature": 0.2,
                  "training_crop_seconds": args.crop_seconds, "sample_rate": SAMPLE_RATE,
                  "evaluation_crops": "three evenly spaced crops; mean of normalized encoder outputs",
                  "validation_interval_epochs": 5, "checkpoint_selection": "maximum validation weak-genre mAP@10",
                  "device": str(device), "genre_labels_used_for_contrastive_training": False,
                  "metadata_features_used": False,
                  "augmentation": "independent time crops, per-crop DC removal/RMS scaling, gain 0.5–1.0, Gaussian noise std 0.003; no pitch/time shifts",
                  "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                  "git_worktree_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip()),
                  "code_sha256": {name: hashlib.sha256((ROOT / "research" / name).read_bytes()).hexdigest() for name in ("audio_ml.py", "contrastive.py", "run_experiment.py")},
                  "software": {name: importlib.metadata.version(name) for name in ("numpy", "scipy", "soundfile", "librosa", "scikit-learn", "torch", "matplotlib")},
                  "python": platform.python_version(), "platform": platform.platform()}
        write_json(destination / "config.json", config)
        print(f"Run {run_id}; device {device}", flush=True)
        rows, waveforms, features = build_cache(args.data, args.cache)
        config.update({"manifest_sha256": manifest_digest(rows), "tracks": len(rows), "feature_dimensions": int(features.shape[1]),
                       "split_counts": dict(Counter(row["split"] for row in rows))})
        write_json(destination / "config.json", config)
        baseline, scaler = scaled_baseline(features, rows)
        train_indices = np.array([i for i, row in enumerate(rows) if row["split"] == "train"])
        model = AudioEncoder().to(device)
        print("Embedding untrained CNN reference", flush=True)
        untrained = embed_audio(model, waveforms, device, args.crop_seconds)
        baseline_validation, _ = retrieval_metrics(baseline, rows, "validation", seed)
        initial_validation, _ = retrieval_metrics(untrained, rows, "validation", seed)
        print(f"Validation mAP@10: handcrafted={baseline_validation['map_at_10']:.4f}, untrained CNN={initial_validation['map_at_10']:.4f}", flush=True)
        optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
        best_score, best_epoch, history = -1.0, None, []
        crop_samples = round(args.crop_seconds * SAMPLE_RATE)
        if not 0 < crop_samples <= waveforms.shape[1]:
            raise ValueError("Crop must fit the cached waveform")
        for epoch in range(1, args.epochs + 1):
            epoch_started = time.perf_counter()
            model.train()
            rng = np.random.default_rng(seed + epoch)
            order = rng.permutation(train_indices)
            losses = []
            for offset in range(0, len(order), args.batch_size):
                indices = order[offset:offset + args.batch_size]
                if len(indices) < 2:
                    continue
                first = torch.from_numpy(np.stack([crop_view(waveforms[i], rng, crop_samples) for i in indices])).to(device)
                second = torch.from_numpy(np.stack([crop_view(waveforms[i], rng, crop_samples) for i in indices])).to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = contrastive_loss(model(first, project=True), model(second, project=True), config["temperature"])
                if not torch.isfinite(loss):
                    raise ValueError("Non-finite training loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
                optimizer.step()
                losses.append(float(loss.detach().cpu()))
            record = {"epoch": epoch, "train_loss": float(np.mean(losses)), "validation_map_at_10": None,
                      "seconds": time.perf_counter() - epoch_started}
            if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
                vectors = embed_audio(model, waveforms, device, args.crop_seconds)
                validation, _ = retrieval_metrics(vectors, rows, "validation", seed)
                record["validation_map_at_10"] = validation["map_at_10"]
                if validation["map_at_10"] > best_score:
                    best_score, best_epoch = validation["map_at_10"], epoch
                    torch.save({"model_state": {key: value.detach().cpu() for key, value in model.state_dict().items()},
                                "config": config, "epoch": epoch, "validation_map_at_10": best_score}, destination / "encoder.pt")
            history.append(record)
            write_json(destination / "training_history.json", history)
            print(f"Epoch {epoch}/{args.epochs}: loss={record['train_loss']:.4f}, val mAP@10={record['validation_map_at_10']}, {record['seconds']:.1f}s", flush=True)
        # Freeze the selected checkpoint before opening the held-out test results.
        checkpoint = torch.load(destination / "encoder.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["model_state"])
        model.to(device)
        trained = embed_audio(model, waveforms, device, args.crop_seconds)
        all_vectors = {"random_ranking": baseline, "handcrafted": baseline, "untrained_cnn": untrained, "contrastive_cnn": trained}
        metrics = {"run_id": run_id, "status": "complete", "best_epoch": best_epoch, "models": {},
                   "protocol": {"gallery": "training set only", "validation_queries": "validation split", "test_queries": "test split, evaluated after checkpoint selection",
                                "relevance": "same noisy sampling_genre family; a weak proxy, not human similarity",
                                "ap_at_10_denominator": "min(number of relevant gallery items, 10)",
                                "ci": "95% artist-credit-group bootstrap interval for Precision@10, 1000 resamples",
                                "test_status": "exploratory test consumed by this pilot; future tuning needs a new evaluation plan"},
                   "limitations": ["One training seed and a small, popularity-biased historical pilot.",
                                   "Sampling genres are noisy and overlapping; no listener study has been conducted.",
                                   "Artist credits are grouped, but collaborations/near duplicates are not fully resolved.",
                                   "Raw-waveform CNN is trained from scratch, not a pretrained foundation model.",
                                   "Similarity values are cosine scores, not calibrated probabilities.",
                                   "No metadata labels are fed into the audio encoder; weak labels select checkpoints and train diagnostic linear probes."]}
        measurements = {}
        for name, vectors in all_vectors.items():
            validation, _ = retrieval_metrics(vectors, rows, "validation", seed, name == "random_ranking")
            test_summary, per_query = retrieval_metrics(vectors, rows, "test", seed, name == "random_ranking")
            metrics["models"][name] = {"validation": validation, "test": test_summary}
            measurements[name] = per_query
            if name != "random_ranking":
                metrics["models"][name]["test_linear_probe"] = probe(vectors, rows, "test")
        metrics["elapsed_seconds"] = time.perf_counter() - started
        write_json(destination / "metrics.json", metrics)
        write_json(destination / "per_query_metrics.json", measurements)
        np.savez(destination / "retrieval_index.npz", ids=np.array([row["id"] for row in rows]), baseline=baseline, cnn=trained,
                 scaler_mean=scaler.mean_, scaler_scale=scaler.scale_)
        with (destination / "training_history.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)
        from report_experiment import create_report
        create_report(destination, rows, baseline, trained, features)
        write_json(destination / "status.json", {"status": "complete", "run_id": run_id})
        write_json(ROOT / "research" / "runs" / "latest.json", {"run": str(destination.relative_to(ROOT))})
        if args.publish_report:
            publish = ROOT / "research" / "results" / run_id
            publish.mkdir(parents=True, exist_ok=False)
            for name in ("config.json", "metrics.json", "per_query_metrics.json", "training_history.csv", "training_history.json", "tests.txt", "listening_review.json", "presentation_notes.md"):
                shutil.copy2(destination / name, publish / name)
            shutil.copytree(destination / "figures", publish / "figures")
            write_json(ROOT / "research" / "results" / "latest.json", {"report": str(publish.relative_to(ROOT))})
        print(json.dumps({name: value["test"] for name, value in metrics["models"].items()}, indent=2), flush=True)
        print(f"Completed: {destination}", flush=True)
        return destination
    except Exception:
        write_json(destination / "status.json", {"status": "failed"})
        (destination / "error.txt").write_text(traceback.format_exc())
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "research/data/music4all")
    parser.add_argument("--cache", type=Path, default=ROOT / "research/data/model_cache")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--crop-seconds", type=float, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--publish-report", action="store_true", help="Copy metrics/plots, never audio or weights, to research/results")
    options = parser.parse_args()
    if options.epochs < 1 or options.batch_size < 2 or not 0 < options.crop_seconds <= 30:
        parser.error("Positive epochs, batch size >=2, and crop duration in (0, 30] required")
    run(options)
