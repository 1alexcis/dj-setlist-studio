"""Query saved audio similarity vectors or encode a local audio file."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from audio_ml import MAX_SECONDS, SAMPLE_RATE, dataset_rows, extract_features, nearest, normalized, read_audio
from contrastive import AudioEncoder, embed_audio
from representations import FeatureRepresentation, fuse


ROOT = Path(__file__).resolve().parents[1]


def query(song=None, artist=None, audio=None, model="baseline", k=5, exclude_artist=False, run=None):
    if model not in ("baseline", "cnn", "hybrid", "pretrained", "improved", "context_scratch", "context_distilled", "benchmark", "genre_metric") or k < 1 or (song is None) == (audio is None):
        raise ValueError("Choose exactly one song/audio, a supported model, and positive k")
    if model in ("improved", "context_scratch", "context_distilled", "benchmark", "genre_metric"):
        from demo_engine import DemoEngine
        engine = DemoEngine()
        if model not in engine.models:
            raise FileNotFoundError("Complete the broader comparison in research/BROAD_BENCHMARK.md" if model in ('benchmark', 'genre_metric') else "Run research/improve_models.py to build the new models first")
        if run is not None:
            raise ValueError("These model routes use their saved latest pointers; omit --run")
        if audio is not None:
            result = engine.recommend(model=model, samples=read_audio(audio), audio_hash=hashlib.sha256(Path(audio).read_bytes()).hexdigest(), k=k, source_path=audio)
            selected = str(audio)
        else:
            exact = [row for row in engine.rows if (row["id"] == song or row["title"].casefold() == song.casefold()) and (not artist or artist.casefold() in row["artist"].casefold())]
            matches = exact or [row for row in engine.rows if song.casefold() in row["title"].casefold() and (not artist or artist.casefold() in row["artist"].casefold())]
            if len(matches) != 1:
                raise ValueError(f"Expected one development-library song; found {len(matches)}. Add artist or use an ID.")
            result = engine.recommend(model=model, track_id=matches[0]["id"], exclude_artist=exclude_artist, k=k)
            selected = {key: result["query"][key] for key in ("id", "artist", "title")}
        return {"model": model, "query": selected, "score_note": result["score_note"],
                "matches": [{"id": row["id"], "artist": row["artist"], "title": row["title"], "source_genres": row["genres"], "cosine_similarity": row["score"]} for row in result["matches"]]}
    if model == "pretrained":
        return query_pretrained(song, artist, audio, k, exclude_artist, run)
    if model == "hybrid":
        return query_development(song, artist, audio, k, exclude_artist, run)
    if run is None:
        pointer = ROOT / "research/runs/latest.json"
        if not pointer.exists():
            raise FileNotFoundError("Run research/run_experiment.py first to build the local model/index.")
        run = ROOT / json.loads(pointer.read_text())["run"]
    rows = dataset_rows(ROOT / "research/data/music4all")
    index = np.load(run / "retrieval_index.npz", allow_pickle=False)
    if list(index["ids"]) != [row["id"] for row in rows]:
        raise ValueError("Dataset/index mismatch; rerun the experiment against the current manifest.")
    vectors = index["baseline" if model == "baseline" else "cnn"]
    if audio is not None:
        waveform = read_audio(audio)
        if model == "baseline":
            features = extract_features(waveform)
            vector = normalized(((features - index["scaler_mean"]) / index["scaler_scale"])[None, :])[0]
        else:
            encoder = AudioEncoder()
            checkpoint = torch.load(run / "encoder.pt", map_location="cpu", weights_only=True)
            encoder.load_state_dict(checkpoint["model_state"])
            crop_seconds = checkpoint["config"]["training_crop_seconds"]
            if len(waveform) < crop_seconds * SAMPLE_RATE:
                raise ValueError(f"The CNN needs at least {crop_seconds} seconds of audio.")
            vector = embed_audio(encoder, waveform[None, :], torch.device("cpu"), crop_seconds)[0]
        scores = vectors @ vector
        audio_hash = hashlib.sha256(Path(audio).read_bytes()).hexdigest()
        ranking = [i for i in np.argsort(-scores, kind="stable") if rows[i]["audio_sha256"] != audio_hash][:k]
        return {"query": str(audio), "model": model, "score_note": "Cosine similarity, not confidence or a probability", "matches": [{"id": rows[i]["id"], "artist": rows[i]["artist"], "title": rows[i]["title"], "cosine_similarity": float(scores[i])} for i in ranking]}
    exact = [i for i, row in enumerate(rows) if (row["title"].casefold() == song.casefold() or row["id"] == song) and (not artist or artist.casefold() in row["artist"].casefold())]
    matches = exact or [i for i, row in enumerate(rows) if song.casefold() in row["title"].casefold() and (not artist or artist.casefold() in row["artist"].casefold())]
    if len(matches) != 1:
        options = [{"id": rows[i]["id"], "artist": rows[i]["artist"], "title": rows[i]["title"]} for i in matches[:20]]
        raise ValueError(f"Expected one matching song, found {len(matches)}. Add --artist or use the ID. Options: {options}")
    selected = matches[0]
    return {"query": {"id": rows[selected]["id"], "artist": rows[selected]["artist"], "title": rows[selected]["title"]}, "model": model,
            "score_note": "Cosine similarity, not confidence or a probability", "matches": nearest(vectors, selected, rows, k, exclude_artist)}


def query_development(song, artist, audio, k, exclude_artist, run):
    if run is None:
        pointer = ROOT / "research/runs/development_latest.json"
        if not pointer.exists():
            raise FileNotFoundError("Run research/develop_similarity.py first.")
        run = ROOT / json.loads(pointer.read_text())["run"]
    run = Path(run)
    spec = json.loads((run / "selected_model.json").read_text())
    all_rows = dataset_rows(ROOT / "research/data/music4all")
    lookup = {row["id"]: row for row in all_rows}
    with np.load(run / "retrieval_index.npz", allow_pickle=False) as index:
        ids, vectors = index["ids"].tolist(), index["vectors"].copy()
    rows = [lookup[track_id] for track_id in ids]
    if any(row["split"] == "test" for row in rows):
        raise ValueError("Development search index must exclude the original test songs")
    info = {"model": "hybrid", "selected_representation": spec["name"], "index_scope": spec["index_scope"],
            "score_note": "Cosine similarity, not confidence or a probability; development-selected model"}
    if audio is not None:
        waveform = read_audio(audio)
        if spec["type"] in ("fusion", "feature"):
            feature = FeatureRepresentation.load(run / "feature_transform.npz").transform(extract_features(waveform)[None, :])
        if spec["type"] in ("fusion", "cnn"):
            if len(waveform) < 5 * SAMPLE_RATE:
                raise ValueError("The development CNN needs at least five seconds of audio")
            encoder = AudioEncoder()
            encoder.load_state_dict(torch.load(run / f"encoder_seed{spec['cnn_seed']}.pt", map_location="cpu", weights_only=True)["model_state"])
            cnn = embed_audio(encoder, waveform[None, :], torch.device("cpu"))
        vector = fuse(feature, cnn, spec["feature_weight"])[0] if spec["type"] == "fusion" else (feature if spec["type"] == "feature" else cnn)[0]
        scores = vectors @ vector
        audio_hash = hashlib.sha256(Path(audio).read_bytes()).hexdigest()
        ranking = [i for i in np.argsort(-scores, kind="stable") if rows[i]["audio_sha256"] != audio_hash][:k]
        return {**info, "query": str(audio), "matches": [{"id": rows[i]["id"], "artist": rows[i]["artist"], "title": rows[i]["title"], "cosine_similarity": float(scores[i])} for i in ranking]}
    exact = [i for i, row in enumerate(rows) if (row["title"].casefold() == song.casefold() or row["id"] == song) and (not artist or artist.casefold() in row["artist"].casefold())]
    matches = exact or [i for i, row in enumerate(rows) if song.casefold() in row["title"].casefold() and (not artist or artist.casefold() in row["artist"].casefold())]
    if len(matches) != 1:
        raise ValueError(f"Expected one development-library song, found {len(matches)}. Add artist or use an ID. Original test songs are excluded from this index.")
    selected = matches[0]
    return {**info, "query": {"id": rows[selected]["id"], "artist": rows[selected]["artist"], "title": rows[selected]["title"]},
            "matches": nearest(vectors, selected, rows, k, exclude_artist)}


def query_pretrained(song, artist, audio, k, exclude_artist, run):
    from pretrained_audio import embed_pretrained, load_encoder
    if run is None:
        pointer = ROOT / "research/runs/pretrained_latest.json"
        if not pointer.exists():
            raise FileNotFoundError("Run research/benchmark_pretrained.py first")
        run = ROOT / json.loads(pointer.read_text())["run"]
    run = Path(run)
    lookup = {r["id"]: r for r in dataset_rows(ROOT / "research/data/music4all")}
    with np.load(run / "retrieval_index.npz", allow_pickle=False) as index:
        rows, vectors = [lookup[i] for i in index["ids"].tolist()], index["vectors"].copy()
    if any(r["split"] == "test" for r in rows):
        raise ValueError("Pretrained development index must exclude original test songs")
    info = {"model": "pretrained", "representation": "Frozen external PANNs Cnn6, supervised AudioSet pretraining",
            "index_scope": "800 training + 105 validation; original test excluded",
            "score_note": "Cosine similarity, not confidence; pretraining overlap with these recordings is unknown"}
    if audio is not None:
        vector = embed_pretrained(load_encoder(), read_audio(audio)[None, :])[0]
        scores = vectors @ vector
        audio_hash = hashlib.sha256(Path(audio).read_bytes()).hexdigest()
        ranking = [i for i in np.argsort(-scores, kind="stable") if rows[i]["audio_sha256"] != audio_hash][:k]
        return {**info, "query": str(audio), "matches": [{"id": rows[i]["id"], "artist": rows[i]["artist"], "title": rows[i]["title"], "cosine_similarity": float(scores[i])} for i in ranking]}
    exact = [i for i, r in enumerate(rows) if (r["title"].casefold() == song.casefold() or r["id"] == song) and (not artist or artist.casefold() in r["artist"].casefold())]
    matches = exact or [i for i, r in enumerate(rows) if song.casefold() in r["title"].casefold() and (not artist or artist.casefold() in r["artist"].casefold())]
    if len(matches) != 1:
        raise ValueError(f"Expected one development-library song, found {len(matches)}. Add artist or use an ID.")
    i = matches[0]
    return {**info, "query": {key: rows[i][key] for key in ("id", "artist", "title")}, "matches": nearest(vectors, i, rows, k, exclude_artist)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    selector = parser.add_mutually_exclusive_group(required=True)
    selector.add_argument("--song")
    selector.add_argument("--audio", type=Path)
    parser.add_argument("--artist")
    parser.add_argument("--model", choices=("baseline", "cnn", "hybrid", "pretrained", "improved", "context_scratch", "context_distilled", "benchmark", "genre_metric"), default="baseline")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--exclude-artist", action="store_true")
    parser.add_argument("--run", type=Path)
    parser.add_argument("--explain", action="store_true", help="Add independent excerpt tempo, tonal, and brightness comparisons")
    args = parser.parse_args()
    if args.k < 1:
        parser.error("k must be positive")
    result = query(args.song, args.artist, args.audio, args.model, args.k, args.exclude_artist, args.run)
    if args.explain:
        from catalog import explain_matches
        result = explain_matches(result)
    print(json.dumps(result, indent=2))
