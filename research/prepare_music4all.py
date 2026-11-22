"""Audit collected audio and produce reproducible, pitch-preserving training views."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

from music4all import write_jsonl


def audit_audio(path):
    samples, rate = sf.read(path, dtype="float32", always_2d=True)
    if not samples.size or not np.isfinite(samples).all():
        raise ValueError("Empty or non-finite audio")
    mono = samples.mean(axis=1)
    rms = float(np.sqrt(np.mean(mono.astype(np.float64) ** 2)))
    return {
        "duration_seconds": len(samples) / rate,
        "rms": rms,
        "peak": float(np.max(np.abs(samples))),
        "silent": rms < 1e-5,
        "near_full_scale_fraction": float(np.mean(np.abs(samples) >= 0.999)),
        "note": "Near-full-scale samples alone do not prove clipping.",
    }


def make_view(samples, source_rate, *, seed, seconds=20.0, target_rate=22050):
    """No time stretch, pitch shift, EQ, or claimed beat/bar alignment."""
    if source_rate <= 0 or target_rate <= 0 or seconds <= 0:
        raise ValueError("Rates and duration must be positive")
    mono = np.asarray(samples, dtype=np.float32)
    if mono.ndim == 2:
        mono = mono.mean(axis=1)
    if mono.ndim != 1 or not mono.size or not np.isfinite(mono).all():
        raise ValueError("Expected finite, nonempty mono or multichannel audio")
    if float(np.sqrt(np.mean(mono.astype(np.float64) ** 2))) < 1e-5:
        raise ValueError("Silent input is unsuitable for a contrastive training view")
    divisor = math.gcd(source_rate, target_rate)
    mono = resample_poly(mono, target_rate // divisor, source_rate // divisor).astype(np.float32)
    length = round(seconds * target_rate)
    rng = np.random.default_rng(seed)
    start = int(rng.integers(0, max(0, len(mono) - length) + 1))
    crop = mono[start:start + length].copy()
    padding = length - len(crop)
    if padding:
        crop = np.pad(crop, (0, padding))
    # Reserve headroom for very quiet noise instead of clipping at export.
    requested_gain_db = float(rng.uniform(-6, -1))
    peak = float(np.max(np.abs(crop)))
    # Sinc resampling can overshoot even when the original PCM fits in [-1, 1].
    # Reduce gain, never hard-clip the waveform or alter the source recording.
    gain_db = min(requested_gain_db, 20 * math.log10(0.95 / peak)) if peak else requested_gain_db
    crop *= 10 ** (gain_db / 20)
    snr_db = 45.0
    signal_rms = float(np.sqrt(np.mean(crop.astype(np.float64) ** 2)))
    crop += rng.normal(0, signal_rms / (10 ** (snr_db / 20)), crop.shape).astype(np.float32)
    if float(np.max(np.abs(crop))) >= 1:
        raise ValueError("Augmentation exceeded PCM headroom")
    return crop, {
        "seed": seed, "start_seconds": start / target_rate,
        "duration_seconds": seconds, "sample_rate": target_rate,
        "padding_seconds": padding / target_rate,
        "gain_db": gain_db, "requested_gain_db": requested_gain_db,
        "extra_headroom_attenuation": gain_db < requested_gain_db,
        "noise_snr_db": snr_db,
        "pitch_shift_semitones": 0, "time_stretch_rate": 1.0,
        "bar_alignment": "not estimated",
    }


def prepare(data, count=50, seconds=20.0):
    rows = [json.loads(line) for line in (data / "pilot.jsonl").read_text().splitlines()]
    audits = []
    def check(row):
        return {"id": row["id"], "split": row["split"], **audit_audio(row["audio_path"])}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for record in pool.map(check, rows):
            audits.append(record)
    write_jsonl(data / "audio_audit.jsonl", audits)
    exclusions_path = data / "quality_exclusions.json"
    exclusions = json.loads(exclusions_path.read_text()) if exclusions_path.exists() else {}
    for record in audits:
        if record["silent"]:
            exclusions[record["id"]] = {"reason": "RMS below 1e-5 (silent/unusable excerpt)", "rms": record["rms"]}
    exclusions_path.write_text(json.dumps(exclusions, indent=2) + "\n")
    by_id = {audit["id"]: audit for audit in audits}
    pools = {}
    for row in rows:
        if row["split"] == "train" and not by_id[row["id"]]["silent"]:
            pools.setdefault(row["sampling_genre"], []).append(row)
    selected = []
    while len(selected) < count and any(pools.values()):
        for pool in pools.values():
            if pool:
                selected.append(pool.pop(0))
            if len(selected) == count:
                break
    views = []
    destination = data / "training_views"
    destination.mkdir(exist_ok=True)
    for row in selected:
        samples, rate = sf.read(row["audio_path"], dtype="float32")
        for variant in ("a", "b"):
            seed = int(hashlib.sha256(f"music4all-view-v1:{row['id']}:{variant}".encode()).hexdigest()[:8], 16)
            audio, transform = make_view(samples, rate, seed=seed, seconds=seconds)
            path = destination / f"{row['id']}_{variant}.wav"
            sf.write(path, audio, transform["sample_rate"], subtype="PCM_16")
            views.append({
                "source_id": row["id"], "source_audio_sha256": row["audio_sha256"],
                "split": "train", "split_group": row["split_group"],
                "variant": variant, "audio_path": str(path.resolve()),
                "transform": transform,
            })
    write_jsonl(data / "training_views.jsonl", views)
    report = {
        "audited_tracks": len(audits),
        "silent_tracks": [r["id"] for r in audits if r["silent"]],
        "tracks_with_near_full_scale_samples": sum(r["near_full_scale_fraction"] > 0 for r in audits),
        "training_source_tracks_augmented": len(selected),
        "training_views_created": len(views),
        "augmented_source_split_counts": dict(Counter(row["split"] for row in selected)),
        "augmented_source_genre_counts": dict(Counter(row["sampling_genre"] for row in selected)),
        "unique_song_count_increased": False,
        "validation_test_augmented": False,
        "transform_note": "20-second random crops by default, mono 22,050 Hz, -6 to -1 dB requested gain with additional attenuation if resampling overshoots, 45 dB SNR noise. Pitch and tempo unchanged. Not bar-aligned.",
    }
    (data / "preparation_report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("research/data/music4all"))
    parser.add_argument("--augment-train-count", type=int, default=50)
    args = parser.parse_args()
    if args.augment_train_count < 0:
        parser.error("Augmentation count cannot be negative")
    print(json.dumps(prepare(args.data, args.augment_train_count), indent=2))
