"""Search actual song metadata, inspect excerpt analysis, and export local windows."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from audio_ml import dataset_rows


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research/data/music4all"


def descriptors():
    path = DATA / "descriptor_catalog.jsonl"
    if not path.exists():
        raise FileNotFoundError("Run research/musical_analysis.py to build excerpt descriptors first.")
    return {r["id"]: r for r in (json.loads(line) for line in path.read_text().splitlines())}


def checked_descriptor(row, analysis):
    result = analysis.get(row["id"])
    if result is None or result["audio_sha256"] != row["audio_sha256"]:
        raise ValueError(f"Missing or outdated audio analysis: {row['id']}")
    return result


def search(text="", genre=None, year_from=None, year_to=None, min_bpm=None, max_bpm=None, limit=20):
    if limit < 1:
        raise ValueError("limit must be positive")
    results = []
    for row in dataset_rows(DATA):
        if text.casefold() not in (row["artist"] + " " + row["title"] + " " + row["album"]).casefold():
            continue
        if genre and genre not in row["genre_families"]:
            continue
        year, bpm = row.get("release_year"), row.get("bpm")
        if year_from is not None and (year is None or year < year_from):
            continue
        if year_to is not None and (year is None or year > year_to):
            continue
        if min_bpm is not None and (bpm is None or bpm < min_bpm):
            continue
        if max_bpm is not None and (bpm is None or bpm > max_bpm):
            continue
        results.append({key: row[key] for key in ("id", "artist", "title", "release_year", "genres", "bpm", "key", "historical_popularity", "split")})
    results.sort(key=lambda row: (-(row["historical_popularity"] or 0), row["id"]))
    return {"total_matches": len(results), "songs": results[:limit], "note": "Year, BPM, key, and popularity here are historical source metadata, not verified excerpt estimates."}


def inspect(track_id):
    row = next((r for r in dataset_rows(DATA) if r["id"] == track_id), None)
    if row is None:
        raise ValueError(f"Unknown song ID: {track_id}; use the search command first.")
    return {"song": row, "excerpt_analysis": checked_descriptor(row, descriptors())}


def export_segment(track_id, bars=8, output_dir=None):
    if bars not in (8, 16):
        raise ValueError("Choose 8 or 16 bars")
    result = inspect(track_id)
    row, analysis = result["song"], result["excerpt_analysis"]
    window = analysis["eight_bar_window" if bars == 8 else "sixteen_bar_window"]
    if window is None:
        raise ValueError(f"Not enough tracked beats for {bars} assumed 4/4 bars in this excerpt. Use fewer bars or another song.")
    source = Path(row["resolved_audio_path"])
    if hashlib.sha256(source.read_bytes()).hexdigest() != row["audio_sha256"]:
        raise ValueError("Audio checksum changed")
    samples, rate = sf.read(source, dtype="float32", always_2d=True)
    start, end = [round(window[k] * rate) for k in ("start_seconds", "end_seconds")]
    if not 0 <= start < end <= len(samples):
        raise ValueError("Invalid analysis window")
    directory = output_dir or DATA / "segments"
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / f"{track_id}_{bars}bars_assumed.flac"
    if output.exists():
        raise FileExistsError(f"Existing segment retained: {output}")
    sf.write(output, samples[start:end], rate, format="FLAC", subtype="PCM_16")
    provenance = {"source_id": track_id, "source_audio_sha256": row["audio_sha256"], "source_window": window,
                  "export_sha256": hashlib.sha256(output.read_bytes()).hexdigest(), "sample_rate": rate,
                  "duration_seconds": (end - start) / rate,
                  "quality_note": "FLAC preserves the selected 16-bit research WAV samples; source was originally compressed. This does not recover a lossless master or verify a downbeat/phrase."}
    output.with_suffix(".json").write_text(json.dumps(provenance, indent=2) + "\n")
    return {"file": str(output), **provenance}


def explain_matches(result):
    if not isinstance(result["query"], dict):
        result["explanation_note"] = "Pairwise excerpt explanations currently require a library-song query."
        return result
    analysis = descriptors()
    query = analysis[result["query"]["id"]]
    for match in result["matches"]:
        other = analysis[match["id"]]
        first, second = query["estimated_bpm"], other["estimated_bpm"]
        a, b = np.array(query["pitch_class_energy"]), np.array(other["pitch_class_energy"])
        match["audio_comparison"] = {"estimated_bpm": second, "estimated_key": other["tonal_estimate"]["key"],
                                     "tempo_relative_difference_allowing_half_double": min(abs(first - second * f) / first for f in (.5, 1., 2.)) if first and second else None,
                                     "pitch_class_cosine": float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-8)),
                                     "spectral_centroid_difference_hz": abs(query["spectral_centroid_hz"] - other["spectral_centroid_hz"])}
    result["query_excerpt_analysis"] = {"estimated_bpm": query["estimated_bpm"], "estimated_key": query["tonal_estimate"]["key"]}
    result["explanation_note"] = "Descriptive comparisons, not causal explanations of the model. Key/tempo are uncertain, pitch-class overlap is not chord equivalence, and spectral centroid is only a brightness descriptor."
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    finder = sub.add_parser("search")
    finder.add_argument("--text", default="")
    finder.add_argument("--genre")
    finder.add_argument("--year-from", type=int)
    finder.add_argument("--year-to", type=int)
    finder.add_argument("--min-bpm", type=float)
    finder.add_argument("--max-bpm", type=float)
    finder.add_argument("--limit", type=int, default=20)
    detail = sub.add_parser("inspect")
    detail.add_argument("id")
    exporter = sub.add_parser("segment")
    exporter.add_argument("id")
    exporter.add_argument("--bars", type=int, choices=(8, 16), default=8)
    exporter.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.command == "search":
        result = search(args.text, args.genre, args.year_from, args.year_to, args.min_bpm, args.max_bpm, args.limit)
    elif args.command == "inspect":
        result = inspect(args.id)
    else:
        result = export_segment(args.id, args.bars, args.output_dir)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
