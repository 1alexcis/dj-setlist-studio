"""Frozen external pretrained baseline on development data only; no tuning or test."""

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
import torch

from audio_ml import SAMPLE_RATE, build_cache, manifest_digest, retrieval_metrics
from pretrained_audio import embed_pretrained, load_encoder, verify_reference
from representations import identification_metrics
from run_experiment import ROOT, write_json


def run(download=False):
    started = time.perf_counter()
    torch.set_num_threads(4)
    reference = verify_reference(download)
    model = load_encoder()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_pretrained"
    destination = ROOT / "research/runs" / run_id
    destination.mkdir()
    rows_all, waveforms, _ = build_cache(ROOT / "research/data/music4all", ROOT / "research/data/model_cache")
    keep = np.array([i for i, row in enumerate(rows_all) if row["split"] != "test"])
    rows = [rows_all[i] for i in keep]
    # Copy only the development subset. No test recording enters inference.
    waves = np.asarray(waveforms[keep])
    del waveforms
    config = {"run_id": run_id, "model": "PANNs Cnn6", "reference": reference,
              "encoder_frozen": True, "fine_tuned": False, "model_selection": False, "test_evaluated": False,
              "pretraining": "External supervised AudioSet sound-event labels, unlike our self-supervised music encoder",
              "possible_pretraining_overlap": "Unknown. No claim of disjointness between AudioSet pretraining and Music4All recordings.",
              "protocol": "Same 800-song training gallery and 105 validation queries; three evenly spaced 5-second crops; 512-D normalized mean embedding; cosine ranking; fixed configuration",
              "frontend": "Original 16 kHz cache resampled to the reference 32 kHz frontend; no high-frequency information is restored. PANNs uses its original log-mel frontend and raw sample scaling, unlike the RMS-normalized waveform CNN.",
              "manifest_sha256": manifest_digest(rows_all), "development_manifest_sha256": manifest_digest(rows),
              "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
              "git_worktree_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()),
              "code_sha256": {name: hashlib.sha256((ROOT / "research" / name).read_bytes()).hexdigest() for name in ("benchmark_pretrained.py", "pretrained_audio.py", "audio_ml.py")},
              "software": {name: importlib.metadata.version(name) for name in ("numpy", "torch", "torchlibrosa", "librosa", "scipy")}}
    write_json(destination / "config.json", config)
    vectors = embed_pretrained(model, waves, progress=print)
    summary, per_query = retrieval_metrics(vectors, rows, "validation")
    indices = np.array([i for i, row in enumerate(rows) if row["split"] == "validation"])
    first = embed_pretrained(model, waves[indices, :5 * SAMPLE_RATE])
    last = embed_pretrained(model, waves[indices, -5 * SAMPLE_RATE:])
    identification = identification_metrics(first, last, [rows[i]["id"] for i in indices])
    metrics = {"run_id": run_id, "validation": summary, "identification": identification,
               "elapsed_seconds": time.perf_counter() - started,
               "limitations": ["Validation-only descriptive comparison, not an independent final test.",
                               "Externally supervised pretraining and a different frontend/architecture make this a transfer-learning reference, not a controlled contrastive-objective ablation.",
                               "External pretraining overlap with these songs is unknown.",
                               "Does not replace the selected development model or change the blinded listening study."]}
    write_json(destination / "metrics.json", metrics)
    write_json(destination / "per_query_metrics.json", per_query)
    np.savez(destination / "retrieval_index.npz", ids=np.array([row["id"] for row in rows]), vectors=vectors)
    report = ROOT / "research/results" / run_id
    report.mkdir()
    for name in ("config.json", "metrics.json", "per_query_metrics.json"):
        shutil.copy2(destination / name, report / name)
    create_figure(report, summary, identification)
    write_json(ROOT / "research/results/pretrained_latest.json", {"report": str(report.relative_to(ROOT))})
    write_json(ROOT / "research/runs/pretrained_latest.json", {"run": str(destination.relative_to(ROOT))})
    print(json.dumps({"validation": summary, "identification_recall_at_1": identification["recall_at_1"], "seconds": metrics["elapsed_seconds"]}, indent=2), flush=True)


def create_figure(report, summary, identification):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    development = ROOT / json.loads((ROOT / "research/results/development_latest.json").read_text())["report"]
    scores = json.loads((development / "metrics.json").read_text())
    names = ["Handcrafted", "Our CNN", "Our hybrid", "Frozen PANNs"]
    selected = scores["selected"]
    comparison = [scores["validation_retrieval"][name] for name in ("standard", "cnn_seed42", selected)] + [summary]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, metric, title in ((axes[0], "precision_at_10", "Weak-genre Precision@10"), (axes[1], "map_at_10", "Weak-genre mAP@10")):
        ax.bar(names, [row[metric] for row in comparison], color=["#347f78", "#b26635", "#4188a3", "#92608f"])
        ax.set(title=title, ylim=(0, .65), ylabel="Validation score")
        ax.tick_params(axis="x", rotation=15)
    fig.suptitle("External pretrained reference on the same development queries/gallery")
    fig.text(.5, .01, "PANNs uses external supervised pretraining · Source overlap unknown · Development comparison only", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .04, 1, .95))
    (report / "figures").mkdir()
    fig.savefig(report / "figures/10_pretrained_reference.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    run(args.download)
