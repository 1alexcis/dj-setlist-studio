"""Fixed development experiment: temporal context, distillation, and embedding geometry.

The original test and presentation models are preserved. All choices use development
scores, so this is exploratory evidence and not a new independent test.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import torch

from audio_ml import SAMPLE_RATE, build_cache, manifest_digest, retrieval_metrics
from context_encoder import ContextEncoder, EmbeddingTransform, embed_context, teacher_loss
from contrastive import contrastive_loss, crop_view
from representations import fuse
from run_experiment import ROOT, write_json


def load_index(pointer):
    folder = ROOT / json.loads((ROOT / f"research/runs/{pointer}.json").read_text())["run"]
    with np.load(folder / "retrieval_index.npz", allow_pickle=False) as index:
        return folder, {key: index[key].copy() for key in index.files}


def train(kind, rows, waves, teacher, destination, epochs):
    torch.manual_seed(42)
    model = ContextEncoder()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=.0001)
    training = np.array([i for i, row in enumerate(rows) if row["split"] == "train"])
    best, best_epoch, history = -1., None, []
    for epoch in range(1, epochs + 1):
        started = time.perf_counter()
        model.train()
        rng = np.random.default_rng(42 + epoch)
        order, records = rng.permutation(training), []
        for offset in range(0, len(order), 32):
            batch = order[offset:offset + 32]
            if len(batch) < 2:
                continue
            a, b = [torch.from_numpy(np.stack([crop_view(waves[i], rng, 5 * SAMPLE_RATE) for i in batch])) for _ in range(2)]
            optimizer.zero_grad(set_to_none=True)
            ntx = contrastive_loss(model(a, project=True), model(b, project=True))
            distill = teacher_loss(model(a, teach=True), model(b, teach=True), torch.from_numpy(teacher[batch])) if kind == "context_distilled" else torch.tensor(0.)
            loss = ntx + 3 * distill
            if not torch.isfinite(loss):
                raise ValueError("Non-finite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            records.append((float(loss.detach()), float(ntx.detach()), float(distill.detach())))
        means = np.mean(records, axis=0)
        entry = {"epoch": epoch, "loss": float(means[0]), "contrastive_loss": float(means[1]),
                 "distillation_loss": float(means[2]), "validation_map_at_10": None, "seconds": time.perf_counter() - started}
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            vectors = embed_context(model, waves)
            score, _ = retrieval_metrics(vectors, rows, "validation")
            entry["validation_map_at_10"] = score["map_at_10"]
            if score["map_at_10"] > best:
                best, best_epoch = score["map_at_10"], epoch
                torch.save({"model_state": model.state_dict(), "architecture": "context-v1", "epoch": epoch,
                            "training_kind": kind, "crop_seconds": 5}, destination / f"{kind}.pt")
        history.append(entry)
        write_json(destination / f"{kind}_history.json", history)
        print(f"{kind} epoch {epoch}/{epochs}: loss={entry['loss']:.3f}, val mAP@10={entry['validation_map_at_10']}", flush=True)
    model.load_state_dict(torch.load(destination / f"{kind}.pt", weights_only=True, map_location="cpu")["model_state"])
    return embed_context(model, waves), best_epoch


def run(epochs=30):
    torch.set_num_threads(4)
    started = time.perf_counter()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_improvements"
    destination = ROOT / "research/runs" / run_id
    destination.mkdir()
    write_json(destination / "status.json", {"status": "running"})
    rows_all, waves_all, _ = build_cache(ROOT / "research/data/music4all", ROOT / "research/data/model_cache")
    keep = np.array([i for i, row in enumerate(rows_all) if row["split"] != "test"])
    rows, waves = [rows_all[i] for i in keep], np.asarray(waves_all[keep])
    del waves_all
    original_folder, original = load_index("latest")
    dev_folder, development = load_index("development_latest")
    teacher_folder, pretrained = load_index("pretrained_latest")
    ids = [r["id"] for r in rows]
    if pretrained["ids"].tolist() != ids or development["ids"].tolist() != ids or original["ids"].tolist() != [r["id"] for r in rows_all]:
        raise ValueError("Model indices and development manifest must align")
    train_mask = np.array([r["split"] == "train" for r in rows])
    config = {"run_id": run_id, "epochs": epochs, "seed": 42, "test_evaluated": False,
              "training_recordings": int(train_mask.sum()), "validation_recordings": len(rows) - int(train_mask.sum()),
              "manifest_sha256": manifest_digest(rows_all), "development_manifest_sha256": manifest_digest(rows),
              "architecture": "Original waveform frontend plus four residual dilated temporal convolutions (1,2,4,8), mean/std pooling, 128-D encoder, 64-D contrastive head",
              "context_receptive_field_samples": 66272, "context_receptive_field_seconds": 66272 / SAMPLE_RATE,
              "original_receptive_field_samples": 4832, "original_receptive_field_seconds": 4832 / SAMPLE_RATE,
              "training": {"optimizer": "AdamW", "learning_rate": .0003, "weight_decay": .0001, "batch_size": 32, "temperature": .2,
                           "distilled_loss": "NT-Xent + 3 * mean cosine distance to a detached centered frozen PANNs full-recording embedding; no manual genre training labels"},
              "teacher_origin": "External supervised AudioSet pretraining, possible source overlap unknown; student is not purely self-supervised",
              "selection": "Maximum validation weak-genre mAP@10; fixed candidate set below. No original test inference or labels.",
              "candidates": ["previous_hybrid", "pretrained_raw", "pretrained_centered", "pretrained_pca64", "centered_hc_50", "centered_hc_75", "context_scratch", "context_distilled"],
              "source_runs": {"original": str(original_folder.relative_to(ROOT)), "development": str(dev_folder.relative_to(ROOT)), "pretrained": str(teacher_folder.relative_to(ROOT))},
              "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
              "code_sha256": {name: hashlib.sha256((ROOT / "research" / name).read_bytes()).hexdigest() for name in ("context_encoder.py", "improve_models.py", "audio_ml.py", "contrastive.py")}}
    write_json(destination / "config.json", config)
    centered = EmbeddingTransform().fit(pretrained["vectors"][train_mask])
    whitened = EmbeddingTransform("pca64").fit(pretrained["vectors"][train_mask])
    centered.save(destination / "centered_transform.npz")
    whitened.save(destination / "pca64_transform.npz")
    centered_vectors = centered.transform(pretrained["vectors"])
    candidates = {"previous_hybrid": development["vectors"], "pretrained_raw": pretrained["vectors"],
                  "pretrained_centered": centered_vectors, "pretrained_pca64": whitened.transform(pretrained["vectors"]),
                  "centered_hc_50": fuse(centered_vectors, original["baseline"][keep], .5),
                  "centered_hc_75": fuse(centered_vectors, original["baseline"][keep], .75)}
    results, per_query = {}, {}
    for name, vectors in candidates.items():
        results[name], per_query[name] = retrieval_metrics(vectors, rows, "validation")
        print(name, "validation mAP@10:", round(results[name]["map_at_10"], 4), flush=True)
    best_epochs = {}
    for kind in ("context_scratch", "context_distilled"):
        candidates[kind], best_epochs[kind] = train(kind, rows, waves, centered_vectors, destination, epochs)
        results[kind], per_query[kind] = retrieval_metrics(candidates[kind], rows, "validation")
    winner = max(results, key=lambda name: results[name]["map_at_10"])
    metrics = {"run_id": run_id, "selected": winner, "validation": results, "best_epochs": best_epochs,
               "elapsed_seconds": time.perf_counter() - started,
               "limitations": ["Development-only selected scores, not an independent test or listener validation.",
                               "Only one seed for the new architecture and distilled student.",
                               "External teacher uses supervised pretraining and unknown recording overlap.",
                               "No source metadata enters the student encoder; noisy genre labels select checkpoints."]}
    specs = {"previous_hybrid": {"type": "previous_hybrid"}, "pretrained_raw": {"type": "pretrained"},
             "pretrained_centered": {"type": "pretrained_transform", "transform": "centered"},
             "pretrained_pca64": {"type": "pretrained_transform", "transform": "pca64"},
             "centered_hc_50": {"type": "pretrained_feature_fusion", "feature_weight": .5},
             "centered_hc_75": {"type": "pretrained_feature_fusion", "feature_weight": .75},
             "context_scratch": {"type": "context", "checkpoint": "context_scratch.pt"},
             "context_distilled": {"type": "context", "checkpoint": "context_distilled.pt"}}
    write_json(destination / "selected_model.json", {"name": winner, **specs[winner]})
    np.savez(destination / "retrieval_index.npz", ids=np.array(ids), vectors=candidates[winner],
             context_scratch=candidates["context_scratch"], context_distilled=candidates["context_distilled"])
    write_json(destination / "metrics.json", metrics)
    write_json(destination / "per_query_metrics.json", per_query)
    from report_improvements import create_report
    create_report(destination)
    report = ROOT / "research/results" / run_id
    report.mkdir()
    for path in destination.iterdir():
        if path.suffix in (".json", ".md") and path.name != "status.json":
            shutil.copy2(path, report / path.name)
    shutil.copytree(destination / "figures", report / "figures")
    write_json(destination / "status.json", {"status": "complete"})
    write_json(ROOT / "research/runs/improvement_latest.json", {"run": str(destination.relative_to(ROOT))})
    write_json(ROOT / "research/results/improvement_latest.json", {"report": str(report.relative_to(ROOT))})
    print("Completed:", run_id, "selected:", winner, json.dumps(results[winner]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("epochs must be positive")
    run(args.epochs)
