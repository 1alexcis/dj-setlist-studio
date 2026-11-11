"""Prepare FMA-small manifests without downloading audio or installing ML packages."""

import argparse
import csv
import json
from pathlib import Path


SPLITS = {"training": "train", "validation": "validation", "test": "test"}
REQUIRED_COLUMNS = {
    ("set", "subset"), ("set", "split"), ("artist", "id"),
    ("artist", "name"), ("track", "title"), ("track", "genre_top"),
}


def prepare(metadata: Path, audio_root: Path, *, skip_missing: bool = False) -> dict:
    """Validate metadata and file presence; genre is evaluation-only metadata.

    This checks file presence, not whether MP3 audio can be decoded. That check
    belongs in the forthcoming audio preprocessing stage.
    """
    audio_root = audio_root.resolve(strict=True)
    if not audio_root.is_dir():
        raise ValueError("Audio root must be the extracted fma_small directory.")
    manifests = {split: [] for split in SPLITS.values()}
    seen = set()
    missing = []
    artist_splits: dict[int, set[str]] = {}
    with metadata.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.reader(source)
        groups = next(reader, [])
        fields = next(reader, [])
        if len(groups) != len(fields):
            raise ValueError("FMA metadata must have two matching header rows.")
        columns = list(zip(groups, fields))
        if not REQUIRED_COLUMNS.issubset(columns):
            raise ValueError("Expected the original FMA tracks.csv with two header rows.")
        for row in reader:
            # pandas writes an index-name row after the two column headers.
            if not row or row[0] == "track_id":
                continue
            if len(row) != len(columns):
                raise ValueError("Malformed metadata row: column count differs from header.")
            values = dict(zip(columns, row))
            if values[("set", "subset")] != "small":
                continue
            track_id = int(row[0])
            if track_id <= 0 or track_id in seen:
                raise ValueError(f"Invalid or duplicate track ID: {track_id}")
            seen.add(track_id)
            raw_split = values[("set", "split")]
            if raw_split not in SPLITS:
                raise ValueError(f"Unknown split for track {track_id}: {raw_split}")
            split = SPLITS[raw_split]
            artist_id = int(values[("artist", "id")])
            artist_splits.setdefault(artist_id, set()).add(split)
            padded_id = f"{track_id:06d}"
            audio_path = audio_root / padded_id[:3] / f"{padded_id}.mp3"
            if not audio_path.is_file():
                missing.append(track_id)
                continue
            manifests[split].append({
                "track_id": track_id,
                "audio_path": str(audio_path),
                "split": split,
                "artist_id": artist_id,
                "artist": values[("artist", "name")],
                "title": values[("track", "title")],
                "evaluation_genre": values[("track", "genre_top")],
            })
    if not seen:
        raise ValueError("No FMA-small tracks found in metadata.")
    if missing and not skip_missing:
        raise ValueError(
            f"Missing {len(missing)} audio files (first IDs: {missing[:5]}). "
            "Use the extracted fma_small root, or --skip-missing for an explicit pilot."
        )
    if not any(manifests.values()):
        raise ValueError("No audio files matched the FMA-small metadata.")
    for tracks in manifests.values():
        tracks.sort(key=lambda track: track["track_id"])
    # Record overlap instead of claiming the supplied split is artist-disjoint.
    overlap = sorted(artist for artist, splits in artist_splits.items() if len(splits) > 1)
    return {
        "manifests": manifests,
        "report": {
            "dataset": "fma_small", "metadata_tracks": len(seen),
            "counts": {split: len(tracks) for split, tracks in manifests.items()},
            "missing_track_ids": sorted(missing),
            "artists_in_multiple_splits": overlap,
            "pilot": bool(missing),
            "audio_decoding_checked": False,
            "label_usage": "evaluation_only",
        },
    }


def write_manifests(result: dict, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    for split, tracks in result["manifests"].items():
        with (output / f"{split}.jsonl").open("w", encoding="utf-8") as stream:
            for track in tracks:
                stream.write(json.dumps(track, ensure_ascii=False) + "\n")
    (output / "report.json").write_text(
        json.dumps(result["report"], indent=2) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True, help="FMA tracks.csv")
    parser.add_argument("--audio-root", type=Path, required=True, help="Extracted fma_small folder")
    parser.add_argument("--output", type=Path, default=Path("research/data/manifests"))
    parser.add_argument("--skip-missing", action="store_true", help="Allow a partial local pilot")
    args = parser.parse_args()
    try:
        result = prepare(args.metadata, args.audio_root, skip_missing=args.skip_missing)
        write_manifests(result, args.output)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Could not prepare FMA: {error}\n")
    print(json.dumps(result["report"], indent=2))


if __name__ == "__main__":
    main()
