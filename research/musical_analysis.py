"""Explainable excerpt descriptors and beat-counted windows; no source metadata inputs.

Tempo, tonal center, and 4/4 bar counts are estimates, not verified annotations.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import librosa
import numpy as np

from audio_ml import SAMPLE_RATE, dataset_rows, manifest_digest, read_audio


ROOT = Path(__file__).resolve().parents[1]
VERSION = "excerpt-descriptors-v1"
NOTES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
# Krumhansl–Kessler profiles, rotated from tonic C. This is a simple correlation
# heuristic over STFT chroma, not the Essentia HPCP extractor or a trained key model.
PROFILES = {"major": np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]),
            "minor": np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])}


def tonal_estimate(chroma):
    chroma = np.asarray(chroma, dtype=float)
    if chroma.shape != (12,) or not np.isfinite(chroma).all():
        raise ValueError("Expected 12 finite pitch-class values")
    if chroma.std() < 1e-8:
        return {"key": None, "profile_correlation": None, "runner_up": None, "correlation_margin": 0.}
    candidates = []
    for mode, profile in PROFILES.items():
        for tonic in range(12):
            score = float(np.corrcoef(chroma, np.roll(profile, tonic))[0, 1])
            candidates.append((score, f"{NOTES[tonic]} {mode}"))
    candidates.sort(reverse=True)
    return {"key": candidates[0][1], "profile_correlation": candidates[0][0], "runner_up": candidates[1][1],
            "correlation_margin": candidates[0][0] - candidates[1][0]}


def beat_window(beat_times, duration, bars=8):
    beats = np.asarray(beat_times, dtype=float)
    if bars < 1 or len(beats) and (np.diff(beats) <= 0).any():
        raise ValueError("Positive bar count and strictly increasing beat times required")
    count = bars * 4
    if len(beats) < count + 1:
        return None
    options = []
    for i in range(len(beats) - count):
        selected = beats[i:i + count + 1]
        if selected[0] < 0 or selected[-1] > duration:
            continue
        intervals = np.diff(selected)
        options.append((float(intervals.std() / max(intervals.mean(), 1e-8)), i))
    if not options:
        return None
    cv, i = min(options)
    return {"start_seconds": float(beats[i]), "end_seconds": float(beats[i + count]), "beats": count,
            "bars_if_4_4": bars, "interval_cv": cv, "downbeat_verified": False,
            "note": "Beat-counted window; 4/4 assumed. Starting beat is not an annotated downbeat."}


def analyze_samples(samples):
    hop, nfft = 256, 2048
    magnitude = np.abs(librosa.stft(samples, n_fft=nfft, hop_length=hop))
    power = magnitude ** 2
    mel = librosa.feature.melspectrogram(S=power, sr=SAMPLE_RATE, n_fft=nfft, n_mels=64)
    onset = librosa.onset.onset_strength(S=librosa.power_to_db(mel), sr=SAMPLE_RATE, hop_length=hop)
    tempo, beats = librosa.beat.beat_track(onset_envelope=onset, sr=SAMPLE_RATE, hop_length=hop, units="time")
    bpm = float(np.asarray(tempo).reshape(-1)[0])
    intervals = np.diff(beats)
    chroma = librosa.feature.chroma_stft(S=power, sr=SAMPLE_RATE, n_fft=nfft, hop_length=hop, tuning=0).mean(axis=1)
    rms = float(np.sqrt(np.mean(np.asarray(samples, dtype=np.float64) ** 2)))
    duration = len(samples) / SAMPLE_RATE
    return {"duration_seconds": duration, "estimated_bpm": bpm if bpm > 0 else None,
            "beat_times_seconds": beats.tolist(), "beat_count": len(beats),
            "beat_interval_cv": float(intervals.std() / intervals.mean()) if len(intervals) > 1 and intervals.mean() > 0 else None,
            "tonal_estimate": tonal_estimate(chroma), "pitch_class_energy": (chroma / max(float(chroma.sum()), 1e-8)).tolist(),
            "spectral_centroid_hz": float(librosa.feature.spectral_centroid(S=magnitude, sr=SAMPLE_RATE).mean()),
            "rms_dbfs": 20 * float(np.log10(max(rms, 1e-10))),
            "eight_bar_window": beat_window(beats, duration, 8), "sixteen_bar_window": beat_window(beats, duration, 16),
            "limitations": "Excerpt estimates; tempo can be half/double; tonal correlation is not confidence; RMS is not LUFS; no instrument/stem detection."}


def analyze_one(row):
    path = Path(row["resolved_audio_path"])
    if hashlib.sha256(path.read_bytes()).hexdigest() != row["audio_sha256"]:
        raise ValueError(f"Audio checksum mismatch: {row['id']}")
    result = analyze_samples(read_audio(path))
    return {"id": row["id"], "audio_sha256": row["audio_sha256"], "analysis_version": VERSION, **result}


def run(workers=2):
    started = time.perf_counter()
    data = ROOT / "research/data/music4all"
    rows = dataset_rows(data)
    output = data / "descriptor_catalog.jsonl"
    existing = {r["id"]: r for r in (json.loads(line) for line in output.read_text().splitlines())} if output.exists() else {}
    pending = [r for r in rows if r["id"] not in existing or existing[r["id"]]["audio_sha256"] != r["audio_sha256"] or existing[r["id"]]["analysis_version"] != VERSION]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, result in enumerate(pool.map(analyze_one, pending), 1):
            existing[result["id"]] = result
            if i % 25 == 0 or i == len(pending):
                temporary = output.with_suffix(".part")
                temporary.write_text("".join(json.dumps(existing[row["id"]], allow_nan=False) + "\n" for row in rows if row["id"] in existing))
                temporary.replace(output)
                print(f"Analyzed {i}/{len(pending)} pending excerpts", flush=True)
    records = [existing[row["id"]] for row in rows]
    report = {"analysis_version": VERSION, "manifest_sha256": manifest_digest(rows), "tracks": len(records),
              "eight_bar_windows": sum(r["eight_bar_window"] is not None for r in records),
              "sixteen_bar_windows": sum(r["sixteen_bar_window"] is not None for r in records),
              "elapsed_seconds": time.perf_counter() - started,
              "protocol": "Independent full-excerpt diagnostics, never model inputs or training labels; STFT chroma correlation, librosa onset/beat tracking; 4/4 assumed, downbeats unverified.",
              "sources": ["https://librosa.org/doc/latest/auto_tutorials/01-intro/06-rhythm.html", "https://essentia.upf.edu/reference/std_Key.html"]}
    # Source agreement is a consistency check against unverified metadata, not accuracy.
    tempo_errors, key_agreement = [], []
    for row, result in zip(rows, records):
        if row.get("bpm") and result["estimated_bpm"]:
            tempo_errors.append(min(abs(result["estimated_bpm"] * factor - row["bpm"]) / row["bpm"] for factor in (.5, 1., 2.)))
        if row.get("key") and result["tonal_estimate"]["key"]:
            key_agreement.append(row["key"] == result["tonal_estimate"]["key"])
    report["source_consistency"] = {"tempo_compared": len(tempo_errors), "tempo_octave_adjusted_within_5_percent": float(np.mean(np.array(tempo_errors) <= .05)) if tempo_errors else None,
                                    "key_compared": len(key_agreement), "exact_key_agreement": float(np.mean(key_agreement)) if key_agreement else None,
                                    "note": "Unverified source values are not ground truth; disagreement is expected for short sections and heuristic estimates."}
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_descriptors"
    destination = ROOT / "research/results" / run_id
    destination.mkdir()
    (destination / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    create_figures(destination, rows, records)
    (ROOT / "research/results/descriptors_latest.json").write_text(json.dumps({"report": str(destination.relative_to(ROOT))}, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


def create_figures(destination, rows, records):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figures = destination / "figures"
    figures.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    genres = sorted({row["sampling_genre"] for row in rows})
    values = [[r["estimated_bpm"] for row, r in zip(rows, records) if row["sampling_genre"] == genre and r["estimated_bpm"]] for genre in genres]
    axes[0].boxplot(values, orientation="horizontal", tick_labels=genres, showfliers=False)
    axes[0].set(xlabel="Estimated excerpt BPM (half/double ambiguity)", title="Audio-derived tempo by weak genre")
    count8 = sum(r["eight_bar_window"] is not None for r in records)
    count16 = sum(r["sixteen_bar_window"] is not None for r in records)
    axes[1].bar(["8 bars", "16 bars"], [count8, count16], color=["#347f78", "#b26635"])
    axes[1].set(ylim=(0, len(records) * 1.15), ylabel="Excerpts with enough tracked beats", title="How much fits inside a 30-second excerpt?")
    for i, count in enumerate((count8, count16)):
        axes[1].text(i, count + 15, str(count), ha="center")
    fig.text(.5, .01, "4/4 assumed · Beat-counted windows, not verified musical phrases · No downbeat annotations", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .04, 1, 1))
    fig.savefig(figures / "09_excerpt_descriptors.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    run(args.workers)
