"""Cached real-audio retrieval for the local live demo. No synthetic catalog."""

from functools import lru_cache
import hashlib
import json
from pathlib import Path
import threading

import numpy as np
import torch

from audio_ml import dataset_rows, extract_features, manifest_digest, normalized, read_audio
from context_encoder import ContextEncoder, EmbeddingTransform, embed_context
from contrastive import AudioEncoder, embed_audio
from pretrained_audio import embed_pretrained, load_encoder
from representations import FeatureRepresentation, fuse


ROOT = Path(__file__).resolve().parents[1]


class DemoEngine:
    def __init__(self):
        torch.set_num_threads(2)
        self.lock = threading.RLock()
        self.all_rows = dataset_rows(ROOT / "research/data/music4all")
        self.rows = [r for r in self.all_rows if r["split"] != "test"]
        self.lookup = {r["id"]: r for r in self.rows}
        self.positions = {r["id"]: i for i, r in enumerate(self.rows)}
        self.models, self.encoders = {}, {}
        self.fingerprint = manifest_digest(self.all_rows)
        self.original, original = self.load_run("latest", all_songs=True)
        self.scaler_mean, self.scaler_scale = original["scaler_mean"], original["scaler_scale"]
        self.add_model("baseline", "Audio features", original["baseline"], "Handcrafted timbre, harmony, and rhythm features", self.original)
        self.add_model("cnn", "Original waveform CNN", original["cnn"], "Original self-supervised waveform encoder", self.original)
        self.development, development = self.load_run("development_latest")
        self.hybrid_spec = json.loads((self.development / "selected_model.json").read_text())
        self.add_model("hybrid", "Earlier hybrid", development["vectors"], "Original selected feature/CNN combination", self.development)
        self.pretrained, pretrained = self.load_run("pretrained_latest")
        self.add_model("pretrained", "Pretrained reference", pretrained["vectors"], "Frozen external PANNs, supervised pretraining", self.pretrained)
        self.default_model = "pretrained"
        path = ROOT / "research/data/music4all/descriptor_catalog.jsonl"
        self.descriptors = {r["id"]: r for r in (json.loads(x) for x in path.read_text().splitlines())} if path.exists() else {}
        self.wave_cache = np.load(ROOT / "research/data/model_cache/waveforms.npy", mmap_mode="r")
        self.wave_positions = {r["id"]: i for i, r in enumerate(self.all_rows)}
        self.improvement_stamp = None
        self.refresh_improvements()
        self.broad_stamp = None
        self.refresh_broad()

    def refresh_broad(self):
        pointer = ROOT / 'research/runs/broad_latest.json'
        if not pointer.exists() or pointer.stat().st_mtime_ns == self.broad_stamp:
            return
        with self.lock:
            folder, values = self.load_run('broad_latest')
            spec = json.loads((folder / 'selected_model.json').read_text())
            from broad_runtime import BroadRuntime
            self.broad_runtime = BroadRuntime(folder, spec['spec'])
            self.add_model('benchmark', 'Music model · fresh-song comparison', values['vectors'],
                           'Selected using artist-separated training folds, then checked on 222 new songs', folder)
            selection = json.loads((folder / 'selection.json').read_text())
            supervised = selection['candidates'][selection['selected']['supervised']]
            self.genre_runtime = BroadRuntime(folder, supervised, role='supervised')
            self.genre_runtime.encoders = self.broad_runtime.encoders
            self.add_model('genre_metric', 'Genre-trained distance model', np.load(folder / 'supervised/vectors.npy')[:len(self.rows)],
                           'Explicitly learns from training genre labels; a separate comparison control', folder)
            if spec['promoted']: self.default_model = 'benchmark'
            self.broad_stamp = pointer.stat().st_mtime_ns

    def load_run(self, pointer, all_songs=False):
        folder = ROOT / json.loads((ROOT / f"research/runs/{pointer}.json").read_text())["run"]
        config = json.loads((folder / "config.json").read_text())
        if config["manifest_sha256"] != self.fingerprint:
            raise ValueError(f"Dataset/model mismatch: {pointer}")
        with np.load(folder / "retrieval_index.npz", allow_pickle=False) as index:
            values = {key: index[key].copy() for key in index.files}
        expected = [r["id"] for r in (self.all_rows if all_songs else self.rows)]
        if values["ids"].tolist() != expected:
            raise ValueError(f"Dataset/index order mismatch: {pointer}")
        if all_songs:
            keep = [i for i, row in enumerate(self.all_rows) if row["split"] != "test"]
            for key in ("ids", "baseline", "cnn"):
                values[key] = values[key][keep]
        return folder, values

    def add_model(self, name, title, vectors, note, folder):
        if len(vectors) != len(self.rows) or not np.isfinite(vectors).all():
            raise ValueError(f"Invalid vectors for {name}")
        self.models[name] = {"title": title, "vectors": normalized(vectors), "note": note, "run": folder.name}

    def refresh_improvements(self):
        pointer = ROOT / "research/runs/improvement_latest.json"
        if not pointer.exists() or pointer.stat().st_mtime_ns == self.improvement_stamp:
            return
        with self.lock:
            try:
                folder, values = self.load_run("improvement_latest")
            except json.JSONDecodeError:
                return  # An experiment may be atomically finishing its pointer.
            self.improvement_folder = folder
            self.improvement_spec = json.loads((folder / "selected_model.json").read_text())
            self.add_model("improved", "Selected development model", values["vectors"], {"centered_hc_50": "Balances pretrained audio patterns with timbre, harmony, and rhythm", "centered_hc_75": "Emphasizes pretrained audio patterns with supporting acoustic features", "pretrained_centered": "Pretrained audio with a common background pattern removed", "pretrained_pca64": "Compact pretrained audio representation", "pretrained_raw": "Frozen external audio representation", "context_scratch": "Longer-context waveform encoder trained without genre inputs", "context_distilled": "Waveform student guided by a frozen external teacher", "previous_hybrid": "Earlier acoustic-feature and waveform combination"}[self.improvement_spec["name"]], folder)
            self.add_model("context_scratch", "New contextual CNN", values["context_scratch"], "Longer temporal context and statistics pooling", folder)
            self.add_model("context_distilled", "Teacher-trained student", values["context_distilled"], "Contextual waveform student with external teacher supervision", folder)
            self.default_model = "improved"
            self.improvement_stamp = pointer.stat().st_mtime_ns

    def status(self):
        self.refresh_improvements()
        self.refresh_broad()
        return {"songs": len(self.rows), "genres": sorted({r["sampling_genre"] for r in self.rows}),
                "default_model": self.default_model,
                "models": [{"id": name, "name": m["title"], "note": m["note"], "run": m["run"]} for name, m in self.models.items()],
                "library_note": "Historical real-song excerpts. Original test songs stay outside this demo library.",
                "score_note": "Scores rank audio similarity. They are not confidence values or listener ratings."}

    def track(self, track_id, waveform=False):
        if track_id not in self.lookup:
            raise ValueError("Song is not in this demo library")
        row = self.lookup[track_id]
        desc = self.descriptors.get(track_id, {})
        if desc and desc["audio_sha256"] != row["audio_sha256"]:
            desc = {}
        result = {"id": track_id, "artist": row["artist"], "title": row["title"], "year": row["release_year"],
                  "genres": row["genres"], "genre_family": row["sampling_genre"], "audio_url": f"/api/audio/{track_id}",
                  "duration": row["audio"]["duration_seconds"], "source_bpm": row.get("bpm"), "source_key": row.get("key"),
                  "estimated_bpm": desc.get("estimated_bpm"), "estimated_key": desc.get("tonal_estimate", {}).get("key")}
        if waveform:
            result["peaks"] = self.peaks(track_id)
        return result

    @lru_cache(maxsize=256)
    def peaks(self, track_id):
        samples = self.wave_cache[self.wave_positions[track_id]]
        values = np.array([np.sqrt(np.mean(np.asarray(chunk, dtype=np.float64) ** 2)) for chunk in np.array_split(samples, 112)])
        return np.round(values / max(float(values.max()), 1e-8), 4).tolist()

    def search(self, text="", genre="", limit=50):
        rows = [r for r in self.rows if text.casefold() in f"{r['artist']} {r['title']}".casefold() and (not genre or r["sampling_genre"] == genre)]
        rows.sort(key=lambda r: (-(r.get("historical_popularity") or 0), r["id"]))
        return {"total": len(rows), "tracks": [self.track(r["id"]) for r in rows[:max(1, min(100, limit))]]}

    def get_encoder(self, name):
        if name not in self.encoders:
            if name == "pretrained":
                encoder = load_encoder()
            elif name in ("context_scratch", "context_distilled"):
                encoder = ContextEncoder()
                encoder.load_state_dict(torch.load(self.improvement_folder / f"{name}.pt", map_location="cpu", weights_only=True)["model_state"])
            else:
                encoder = AudioEncoder()
                path = self.original / "encoder.pt" if name == "cnn" else self.development / f"encoder_seed{self.hybrid_spec['cnn_seed']}.pt"
                encoder.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model_state"])
            self.encoders[name] = encoder.eval()
        return self.encoders[name]

    def encode(self, samples, model, source_path=None):
        if model in ('benchmark', 'genre_metric'):
            runtime = self.broad_runtime if model == 'benchmark' else self.genre_runtime
            return runtime.encode(samples, self, source_path)
        if model == "baseline":
            return normalized(((extract_features(samples) - self.scaler_mean) / self.scaler_scale)[None, :])
        if model == "cnn":
            return embed_audio(self.get_encoder("cnn"), samples[None, :], torch.device("cpu"))
        if model == "hybrid":
            spec = self.hybrid_spec
            if spec["type"] in ("feature", "fusion"):
                feature = FeatureRepresentation.load(self.development / "feature_transform.npz").transform(extract_features(samples)[None, :])
            if spec["type"] in ("cnn", "fusion"):
                cnn = embed_audio(self.get_encoder("hybrid"), samples[None, :], torch.device("cpu"))
            return fuse(feature, cnn, spec["feature_weight"]) if spec["type"] == "fusion" else feature if spec["type"] == "feature" else cnn
        if model == "pretrained":
            return embed_pretrained(self.get_encoder("pretrained"), samples[None, :])
        if model in ("context_scratch", "context_distilled"):
            return embed_context(self.get_encoder(model), samples[None, :])
        if model == "improved":
            spec = self.improvement_spec
            if spec["type"] == "previous_hybrid": return self.encode(samples, "hybrid")
            if spec["type"] == "context": return self.encode(samples, Path(spec["checkpoint"]).stem)
            raw = self.encode(samples, "pretrained")
            if spec["type"] == "pretrained": return raw
            kind = spec.get("transform", "centered")
            transformed = EmbeddingTransform.load(self.improvement_folder / f"{kind}_transform.npz").transform(raw)
            return fuse(transformed, self.encode(samples, "baseline"), spec["feature_weight"]) if spec["type"] == "pretrained_feature_fusion" else transformed
        raise ValueError("Unknown model")

    def recommend(self, model=None, track_id=None, samples=None, audio_hash=None, exclude_artist=True, k=6, source_path=None):
        model = model or self.default_model
        if model not in self.models or not isinstance(k, int) or not 1 <= k <= 12:
            raise ValueError("Choose an available model and between 1 and 12 results")
        if (track_id is None) == (samples is None):
            raise ValueError("Choose one library song or one audio clip")
        with self.lock:
            if track_id is not None:
                if track_id not in self.positions: raise ValueError("Song is not in this library")
                i = self.positions[track_id]
                vector, query_row = self.models[model]["vectors"][i], self.rows[i]
            else:
                if len(samples) < 5 * 16000: raise ValueError("Please use at least five seconds of audio")
                vector, query_row = self.encode(samples, model, source_path=source_path)[0], None
            scores = self.models[model]["vectors"] @ vector
            allowed = [i for i, row in enumerate(self.rows) if (query_row is None or row["audio_sha256"] != query_row["audio_sha256"])
                       and (not audio_hash or row["audio_sha256"] != audio_hash)
                       and (not exclude_artist or query_row is None or row["split_group"] != query_row["split_group"])]
            ranking = sorted(allowed, key=lambda i: (-float(scores[i]), self.rows[i]["id"]))[:k]
            matches = [{**self.track(self.rows[i]["id"]), "score": round(float(scores[i]), 6)} for i in ranking]
            return {"model": model, "model_name": self.models[model]["title"], "model_note": self.models[model]["note"],
                    "query": self.track(track_id, waveform=True) if track_id else None, "matches": matches,
                    "score_note": "Cosine similarity is a ranking score, not a confidence or listener rating."}
