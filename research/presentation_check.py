"""Check the actual local demo prerequisites without training or network calls."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys
import time
import re
import zipfile

import nbformat
import numpy as np

from audio_ml import dataset_rows, manifest_digest
from listening_study import score_ratings


ROOT = Path(__file__).resolve().parents[1]


def check(verify_audio=False):
    started = time.perf_counter()
    rows = dataset_rows(ROOT / "research/data/music4all")
    lookup = {r["id"]: r for r in rows}
    fingerprint = manifest_digest(rows)
    manifest = json.loads((ROOT / "presentation/manifest.json").read_text())
    deck = ROOT / manifest["deck"]
    if hashlib.sha256(deck.read_bytes()).hexdigest() != manifest["deck_sha256"]:
        raise ValueError("Presentation file changed; refresh its recorded manifest")
    with zipfile.ZipFile(deck) as package:
        slide_count = sum(bool(re.fullmatch(r"ppt/slides/slide\d+\.xml", name)) for name in package.namelist())
        note_count = sum(bool(re.fullmatch(r"ppt/notesSlides/notesSlide\d+\.xml", name)) for name in package.namelist())
        if slide_count != manifest["slides"] or note_count != slide_count:
            raise ValueError("Presentation slide/notes count mismatch")
    for source, digest in manifest["source_sha256"].items():
        if hashlib.sha256((ROOT / source).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Presentation source report changed: {source}")
    if verify_audio:
        for row in rows:
            if hashlib.sha256(Path(row["resolved_audio_path"]).read_bytes()).hexdigest() != row["audio_sha256"]:
                raise ValueError(f"Changed audio file: {row['id']}")
    checked = {}
    for name, checkpoint, vector_key in (("latest", "encoder.pt", "cnn"), ("development_latest", None, "vectors"), ("pretrained_latest", None, "vectors")):
        pointer = ROOT / f"research/runs/{name}.json"
        if not pointer.exists():
            if name == "pretrained_latest":
                continue
            raise FileNotFoundError(f"Missing local model pointer: {name}")
        folder = ROOT / json.loads(pointer.read_text())["run"]
        config = json.loads((folder / "config.json").read_text())
        if config["manifest_sha256"] != fingerprint:
            raise ValueError(f"Dataset/model fingerprint mismatch: {name}")
        with np.load(folder / "retrieval_index.npz", allow_pickle=False) as index:
            ids = index["ids"].tolist()
            if len(set(ids)) != len(ids) or any(i not in lookup for i in ids):
                raise ValueError(f"Invalid model index IDs: {name}")
            if not np.isfinite(index[vector_key]).all():
                raise ValueError(f"Non-finite model vectors: {name}")
        if name != "latest" and any(lookup[i]["split"] == "test" for i in ids):
            raise ValueError(f"Original test song entered development index: {name}")
        if checkpoint and not (folder / checkpoint).is_file():
            raise FileNotFoundError(f"Missing checkpoint: {name}")
        if name == "development_latest":
            spec = json.loads((folder / "selected_model.json").read_text())
            if spec["type"] in ("feature", "fusion") and not (folder / "feature_transform.npz").exists():
                raise FileNotFoundError("Missing hybrid feature transform")
            if spec["type"] in ("cnn", "fusion") and not (folder / f"encoder_seed{spec['cnn_seed']}.pt").exists():
                raise FileNotFoundError("Missing hybrid CNN checkpoint")
        if name == "pretrained_latest":
            from pretrained_audio import verify_reference
            verify_reference()
        checked[name] = {"index_recordings": len(ids), "run": folder.name}
    notebooks = {}
    for name in ("LAB_NOTEBOOK.ipynb", "PRESENTATION_DEMO.ipynb"):
        notebook = nbformat.read(ROOT / name, as_version=4)
        nbformat.validate(notebook)
        cells = [c for c in notebook.cells if c.cell_type == "code"]
        for cell in cells:
            if cell.execution_count is None:
                raise ValueError(f"Unexecuted saved cell: {name}")
            for output in cell.outputs:
                if output.output_type == "error":
                    raise ValueError(f"Saved notebook error: {name}")
                data = output.get("data", {})
                if any(k.startswith("audio/") for k in data) or "<audio" in str(data.get("text/html", "")):
                    raise ValueError(f"Clear embedded audio before publication: {name}")
        notebooks[name] = {"executed_code_cells": len(cells), "errors": 0, "embedded_audio": False}
    pointer = ROOT / "research/data/listening_reviews/latest.json"
    study_path = ROOT / json.loads(pointer.read_text())["study"]
    study = json.loads((study_path / "tasks.json").read_text())
    with (study_path / "ratings.csv").open(newline="") as stream:
        listening = score_ratings(study, json.loads((study_path / "answer_key.json").read_text()), list(csv.DictReader(stream)))
    if listening["rated_listener_task_pairs"] != manifest["human_ratings_completed"]:
        raise ValueError("Listening ratings changed; refresh the pending-rating statement in the slides")
    result = {"status": "ready", "tracks": len(rows), "splits": dict(Counter(r["split"] for r in rows)),
              "deck": {"slides": slide_count, "speaker_note_pages": note_count, "source_reports_unchanged": True},
              "manifest_sha256": fingerprint, "audio_hashes_verified": verify_audio,
              "models": checked, "notebooks": notebooks, "human_ratings_completed": listening["rated_listener_task_pairs"],
              "limitations": ["Ready means the local prerequisites and saved notebooks passed checks, not that human similarity is validated.",
                              "Playback hardware, projector connection, and presentation timing still need a personal rehearsal."],
              "elapsed_seconds": time.perf_counter() - started}
    (ROOT / "presentation/preflight.json").write_text(json.dumps(result, indent=2) + "\n")
    if verify_audio:
        (ROOT / "presentation/full_integrity_check.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-audio", action="store_true", help="Recheck all 1,000 audio SHA-256 hashes")
    args = parser.parse_args()
    try:
        result = check(args.verify_audio)
        print(json.dumps(result, indent=2))
    except Exception as error:
        print(f"Presentation check needs attention: {error}", file=sys.stderr)
        sys.exit(1)
