"""Audio-only feature extraction, dataset validation, and retrieval evaluation."""

from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path

import librosa
import numpy as np
from scipy.signal import fftconvolve, resample_poly
import soundfile as sf
from sklearn.preprocessing import StandardScaler


SAMPLE_RATE = 16000
MAX_SECONDS = 30
FEATURE_VERSION = "mfcc-logmel-chroma-rhythm-v1"


def normalized(matrix):
    matrix = np.asarray(matrix, dtype=np.float32)
    return matrix / np.maximum(np.linalg.norm(matrix, axis=-1, keepdims=True), 1e-8)


def read_audio(path, sample_rate=SAMPLE_RATE):
    samples, rate = sf.read(path, dtype="float32", always_2d=True)
    samples = samples.mean(axis=1)
    if not samples.size or not np.isfinite(samples).all():
        raise ValueError(f"Empty or invalid audio: {path}")
    if rate != sample_rate:
        divisor = math.gcd(rate, sample_rate)
        samples = resample_poly(samples, sample_rate // divisor, rate // divisor).astype(np.float32)
    samples = samples[:MAX_SECONDS * sample_rate]
    samples -= samples.mean()
    if np.sqrt(np.mean(samples.astype(np.float64) ** 2)) < 1e-5:
        raise ValueError(f"Silent audio: {path}")
    return samples


def extract_features(samples, sample_rate=SAMPLE_RATE):
    """Fixed handcrafted baseline; no source BPM, key, artist, or genre inputs."""
    magnitude = np.abs(librosa.stft(samples, n_fft=1024, hop_length=512))
    power = magnitude ** 2
    mel = librosa.feature.melspectrogram(S=power, sr=sample_rate, n_fft=1024, n_mels=64, fmin=40, fmax=sample_rate / 2)
    logmel = librosa.power_to_db(mel, ref=np.max)
    mfcc = librosa.feature.mfcc(S=logmel, n_mfcc=20)
    chroma = librosa.feature.chroma_stft(S=power, sr=sample_rate, n_fft=1024, hop_length=512, tuning=0)
    statistics = [
        librosa.feature.spectral_centroid(S=magnitude, sr=sample_rate),
        librosa.feature.spectral_flatness(S=magnitude),
        librosa.feature.zero_crossing_rate(samples, frame_length=1024, hop_length=512),
        librosa.feature.rms(S=magnitude, frame_length=1024, hop_length=512),
    ]
    groups = [logmel, mfcc, chroma, *statistics]
    pooled = [value for group in groups for value in (group.mean(axis=-1), group.std(axis=-1))]
    # A compact periodicity profile derived from spectral change, not supplied BPM.
    flux = np.maximum(np.diff(logmel, axis=1), 0).mean(axis=0)
    flux = flux - flux.mean()
    autocorrelation = fftconvolve(flux, flux[::-1], mode="full")[len(flux) - 1:]
    autocorrelation /= max(float(autocorrelation[0]), 1e-8)
    lags = 60 * sample_rate / (512 * np.geomspace(40, 240, 32))
    rhythm = np.interp(lags, np.arange(len(autocorrelation)), autocorrelation)
    features = np.concatenate([*pooled, rhythm]).astype(np.float32)
    if not np.isfinite(features).all():
        raise ValueError("Non-finite extracted features")
    return features


def dataset_rows(data):
    rows = [json.loads(line) for line in (data / "pilot.jsonl").read_text().splitlines()]
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate track IDs")
    for key in ("audio_sha256", "split_group"):
        groups = defaultdict(set)
        for row in rows:
            groups[row[key]].add(row["split"])
        if any(len(splits) > 1 for splits in groups.values()):
            raise ValueError(f"Data leakage across partitions: {key}")
    if set(row["split"] for row in rows) != {"train", "validation", "test"}:
        raise ValueError("Expected nonempty train/validation/test partitions")
    for row in rows:
        candidate = data / row["audio_relative_path"]
        if not candidate.is_file():
            raise FileNotFoundError(f"Collect the dataset first: {candidate}")
        row["resolved_audio_path"] = str(candidate.resolve())
    return rows


def manifest_digest(rows):
    records = [{key: row[key] for key in ("id", "audio_sha256", "split", "split_group", "sampling_genre")} for row in rows]
    return hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()


def build_cache(data, cache, progress=print):
    rows = dataset_rows(data)
    fingerprint = {"manifest_sha256": manifest_digest(rows), "sample_rate": SAMPLE_RATE,
                   "max_seconds": MAX_SECONDS, "feature_version": FEATURE_VERSION}
    cache.mkdir(parents=True, exist_ok=True)
    stamp = cache / "fingerprint.json"
    if stamp.exists() and json.loads(stamp.read_text()) == fingerprint and all((cache / name).exists() for name in ("waveforms.npy", "features.npy")):
        progress("Using matching audio/feature cache", flush=True)
        return rows, np.load(cache / "waveforms.npy", mmap_mode="r"), np.load(cache / "features.npy")
    waves = np.lib.format.open_memmap(cache / "waveforms.part.npy", mode="w+", dtype="float32", shape=(len(rows), SAMPLE_RATE * MAX_SECONDS))
    features = []
    for index, row in enumerate(rows):
        path = Path(row["resolved_audio_path"])
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["audio_sha256"]:
            raise ValueError(f"Source audio changed: {row['id']}")
        samples = read_audio(path)
        waves[index] = 0
        waves[index, :len(samples)] = samples
        features.append(extract_features(samples))
        if (index + 1) % 50 == 0:
            progress(f"Extracted audio features {index + 1}/{len(rows)}", flush=True)
    waves.flush()
    del waves
    (cache / "waveforms.part.npy").replace(cache / "waveforms.npy")
    matrix = np.stack(features)
    np.save(cache / "features.npy", matrix)
    stamp.write_text(json.dumps(fingerprint, indent=2) + "\n")
    return rows, np.load(cache / "waveforms.npy", mmap_mode="r"), matrix


def scaled_baseline(features, rows):
    train = np.array([row["split"] == "train" for row in rows])
    scaler = StandardScaler().fit(features[train])
    return normalized(scaler.transform(features)), scaler


def ranking_scores(ranked_relevance, total_relevant, k):
    relevance = np.asarray(ranked_relevance[:k], dtype=np.float64)
    if len(relevance) != k:
        raise ValueError("Gallery smaller than k")
    precision = float(relevance.mean())
    denominator = min(total_relevant, k)
    ap = float(np.sum(np.cumsum(relevance) / np.arange(1, k + 1) * relevance) / denominator) if denominator else None
    return precision, ap


def retrieval_metrics(vectors, rows, query_split, seed=42, random_rankings=False):
    gallery = np.array([i for i, row in enumerate(rows) if row["split"] == "train"])
    queries = np.array([i for i, row in enumerate(rows) if row["split"] == query_split])
    if query_split == "train" or len(gallery) < 10:
        raise ValueError("Evaluation requires held-out queries and at least 10 training candidates")
    similarities = vectors[queries] @ vectors[gallery].T
    rng = np.random.default_rng(seed)
    measurements = []
    for position, query in enumerate(queries):
        ranking = rng.permutation(len(gallery)) if random_rankings else np.argsort(-similarities[position], kind="stable")
        relevant = np.array([rows[i]["sampling_genre"] == rows[query]["sampling_genre"] for i in gallery])
        total = int(relevant.sum())
        p5, _ = ranking_scores(relevant[ranking], total, 5)
        p10, ap10 = ranking_scores(relevant[ranking], total, 10)
        measurements.append({"id": rows[query]["id"], "artist_group": rows[query]["split_group"], "genre": rows[query]["sampling_genre"],
                             "precision_at_5": p5, "precision_at_10": p10, "ap_at_10": ap10, "relevant_candidates": total})
    eligible = [row for row in measurements if row["ap_at_10"] is not None]
    summary = {"queries": len(queries), "gallery": len(gallery), "queries_without_relevant_candidates": len(measurements) - len(eligible),
               "precision_at_5": float(np.mean([row["precision_at_5"] for row in measurements])),
               "precision_at_10": float(np.mean([row["precision_at_10"] for row in measurements])),
               "map_at_10": float(np.mean([row["ap_at_10"] for row in eligible])) if eligible else None}
    # Cluster bootstrap by artist-credit/duplicate group, not individual songs.
    groups = sorted({row["artist_group"] for row in measurements})
    by_group = {group: [row for row in measurements if row["artist_group"] == group] for group in groups}
    bootstrap = []
    for _ in range(1000):
        sample = [row for group in rng.choice(groups, len(groups), replace=True) for row in by_group[group]]
        bootstrap.append(np.mean([row["precision_at_10"] for row in sample]))
    summary["precision_at_10_ci95"] = np.quantile(bootstrap, [0.025, 0.975]).tolist()
    return summary, measurements


def nearest(vectors, query_index, rows, k=5, exclude_artist=False):
    scores = vectors @ vectors[query_index]
    allowed = [i for i, row in enumerate(rows) if row["audio_sha256"] != rows[query_index]["audio_sha256"]
               and (not exclude_artist or row["split_group"] != rows[query_index]["split_group"])]
    ranking = sorted(allowed, key=lambda i: (-float(scores[i]), rows[i]["id"]))[:k]
    return [{"id": rows[i]["id"], "artist": rows[i]["artist"], "title": rows[i]["title"],
             "source_genres": rows[i]["genres"], "cosine_similarity": float(scores[i])} for i in ranking]
