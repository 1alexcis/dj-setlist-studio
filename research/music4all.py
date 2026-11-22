"""Normalization and deterministic sampling for a local Music4All research pilot."""

import csv
import hashlib
import json
import math
from pathlib import Path
import re
import unicodedata


GENRES = {
    "pop": {"pop", "dance pop", "electropop", "indie pop", "synthpop", "k-pop"},
    "electronic": {"electronic", "house", "deep house", "tech house", "techno", "trance", "edm", "electro", "dubstep", "drum and bass", "dance"},
    "country": {"country", "alt-country", "country rock", "bluegrass", "americana"},
    "hip-hop": {"hip hop", "hip-hop", "hiphop", "rap", "trap", "underground hip hop", "emo rap"},
    "rock": {"rock", "alternative rock", "indie rock", "classic rock", "hard rock", "pop rock"},
    "rnb-soul": {"r&b", "rnb", "rhythm and blues", "soul", "neo-soul", "funk"},
    "jazz": {"jazz", "smooth jazz", "jazz fusion", "vocal jazz", "bebop", "swing"},
    "metal": {"metal", "heavy metal", "death metal", "black metal", "metalcore", "progressive metal", "thrash metal"},
}
PITCH_CLASSES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def number(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def normalize_text(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def recording_title(value):
    return " ".join(re.sub(r"[^\w\s]", " ", normalize_text(value)).split())


def key_name(pitch, mode):
    pitch, mode = number(pitch), number(mode)
    if pitch is None or mode not in (0, 1) or pitch != int(pitch) or not 0 <= pitch <= 11:
        return None
    return f"{PITCH_CLASSES[int(pitch)]} {'major' if mode == 1 else 'minor'}"


def read_table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        result = {}
        for row in csv.DictReader(stream, delimiter="\t"):
            if None in row or not re.fullmatch(r"[A-Za-z0-9]{16}", row.get("id", "")):
                raise ValueError(f"Malformed row in {path.name}")
            if row["id"] in result:
                raise ValueError(f"Duplicate ID in {path.name}: {row['id']}")
            result[row["id"]] = row
    return result


def load_catalog(raw):
    info = read_table(raw / "id_information.csv")
    genres = read_table(raw / "id_genres.csv")
    metadata = read_table(raw / "id_metadata.csv")
    tags = read_table(raw / "id_tags.csv")
    languages = read_table(raw / "id_lang.csv")
    catalog = []
    for track_id, row in info.items():
        meta = metadata.get(track_id, {})
        raw_genres = list(dict.fromkeys(g.strip() for g in genres.get(track_id, {}).get("genres", "").split(",") if g.strip()))
        genre_set = {normalize_text(g) for g in raw_genres}
        year = number(meta.get("release"))
        tempo = number(meta.get("tempo"))
        catalog.append({
            "id": track_id, "artist": row["artist"], "title": row["song"],
            "album": row.get("album_name") or None,
            "genres": raw_genres,
            "genre_families": [name for name, aliases in GENRES.items() if genre_set & aliases],
            "tags": list(dict.fromkeys(t.strip() for t in tags.get(track_id, {}).get("tags", "").split(",") if t.strip())),
            "language": languages.get(track_id, {}).get("lang") or None,
            "release_year": int(year) if year is not None and year == int(year) and 1800 <= year <= 2100 else None,
            "release_date": None, "record_labels": None,
            "bpm": tempo if tempo and 0 < tempo < 400 else None,
            "key": key_name(meta.get("key"), meta.get("mode")),
            "historical_popularity": number(meta.get("popularity")),
            "spotify_id": meta.get("spotify_id") or None,
            "full_track_duration_ms": number(meta.get("duration_ms")),
            "metadata_source": "Music4All historical snapshot",
            "bpm_key_source": "Music4All supplied Spotify-derived analysis; unverified against this excerpt",
            "date_precision": "year" if year else None,
        })
    return catalog


def select_pilot(catalog, audio_index, count=1000, max_per_artist=5):
    if count < len(GENRES) or max_per_artist < 1:
        raise ValueError("Count must cover all genre families; artist cap must be positive.")
    files = {Path(item["path"]).stem: item for item in audio_index if item["path"].endswith(".wav")}
    pools = {}
    for family in GENRES:
        pools[family] = sorted(
            (row for row in catalog if row["id"] in files and family in row["genre_families"]),
            key=lambda row: (-(row["historical_popularity"] or 0), row["id"]),
        )
    # Take turns across genres; favor known recordings without letting one artist dominate.
    selected, ids, recordings, artists = [], set(), set(), {}
    counts = dict.fromkeys(GENRES, 0)
    while len(selected) < count:
        added = False
        for family, pool in pools.items():
            while pool:
                row = pool.pop(0)
                artist = normalize_text(row["artist"])
                recording = (artist, recording_title(row["title"]))
                if row["id"] in ids or recording in recordings or artists.get(artist, 0) >= max_per_artist:
                    continue
                selected.append({**row, "sampling_genre": family, "remote_audio": files[row["id"]]})
                ids.add(row["id"])
                recordings.add(recording)
                artists[artist] = artists.get(artist, 0) + 1
                counts[family] += 1
                added = True
                break
            if len(selected) == count:
                break
        if not added:
            break
    return selected


def assign_splits(rows):
    """Keep normalized artist credits and identical audio in one partition."""
    parent = {}

    def root(value):
        parent.setdefault(value, value)
        if parent[value] != value:
            parent[value] = root(parent[value])
        return parent[value]

    def union(a, b):
        a, b = root(a), root(b)
        parent[max(a, b)] = min(a, b)

    for row in rows:
        union("artist:" + normalize_text(row["artist"]), "audio:" + row["audio_sha256"])
    result = []
    for row in rows:
        group = root("artist:" + normalize_text(row["artist"]))
        bucket = int(hashlib.sha256(("music4all-pilot-v1:" + group).encode()).hexdigest()[:8], 16) % 100
        split = "train" if bucket < 80 else "validation" if bucket < 90 else "test"
        result.append({**row, "split": split, "split_group": group})
    return result


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    with temporary.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)
