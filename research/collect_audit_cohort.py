"""Collect a new, sealed evaluation cohort without changing the original pilot."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

from collect_music4all import AUDIO_REVISION, METADATA_REVISION, collect_one
from music4all import GENRES, normalize_text, recording_title, write_jsonl
from prepare_music4all import audit_audio


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "research/data/fresh_audit_v1"


def artist_components(credit):
    # Conservative lexical exclusion, not a claim of complete artist identity.
    value = normalize_text(credit)
    parts = re.split(r"\s+(?:feat\.?|ft\.?|featuring|with|and|x)\s+|\s*[,&;/]\s*", value)
    return {value, *[p.strip(' ()[]') for p in parts if len(p.strip(' ()[]')) >= 3]}


def select_candidates(catalog, index, previous, per_genre=30):
    excluded_names = set().union(*(artist_components(r["artist"]) for r in previous))
    excluded_hashes = {r["audio_sha256"] for r in previous}
    excluded_ids = {r["id"] for r in previous}
    files = {Path(r["path"]).stem: r for r in index}
    eligible = [r for r in catalog if r["id"] in files and r["id"] not in excluded_ids
                and not artist_components(r["artist"]) & excluded_names
                and files[r["id"]].get("lfs", {}).get("oid") not in excluded_hashes]
    eligible.sort(key=lambda r: (-(r.get("historical_popularity") or 0), r["id"]))
    pools = {genre: [r for r in eligible if genre in r["genre_families"]] for genre in GENRES}
    chosen, used_ids, used_names = [], set(), set()
    # Fill scarce families first. The pinned mirror has only 12 new country
    # recordings after the strict artist exclusion, so preserve that limitation.
    for genre in sorted(GENRES, key=lambda g: len(pools[g])):
        for _ in range(per_genre):
            row = next((r for r in pools[genre] if r["id"] not in used_ids and not artist_components(r["artist"]) & used_names), None)
            if row is None:
                break
            chosen.append({**row, "sampling_genre": genre, "remote_audio": files[row["id"]]})
            used_ids.add(row["id"])
            used_names.update(artist_components(row["artist"]))
    counts = Counter(r["sampling_genre"] for r in chosen)
    if any(counts[g] < 8 for g in GENRES):
        raise ValueError("Audit cohort needs at least eight artist-separated tracks per genre")
    return chosen


def collect():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    previous = [json.loads(x) for x in (ROOT / "research/data/music4all/pilot.jsonl").read_text().splitlines()]
    catalog = [json.loads(x) for x in (ROOT / "research/data/music4all/catalog.jsonl").read_text().splitlines()]
    index = json.loads((ROOT / "research/data/raw/music4all/audio_index.json").read_text())["files"]
    plan_path = OUTPUT / "collection_plan.json"
    if plan_path.exists():
        selected = json.loads(plan_path.read_text())["selected"]
    else:
        selected = select_candidates(catalog, index, previous)
        plan_path.write_text(json.dumps({"created_utc": datetime.now(timezone.utc).isoformat(), "selection": "Up to 30 per genre, scarce families first, historical popularity order, no shared lexical artist components or exact audio hashes with original 1,000 songs or other selected credits", "selected": selected}, indent=2) + "\n")
    def obtain(row):
        result = collect_one(row, OUTPUT)
        quality = audit_audio(Path(result["audio_path"]))
        if quality["silent"] or quality["duration_seconds"] < 10:
            raise ValueError(f"Unusable audit recording: {row['id']}")
        return {**result, "split": "audit", "split_group": "artist:" + normalize_text(row["artist"]), "quality": quality}
    records = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i, result in enumerate(pool.map(obtain, selected), 1):
            records.append(result)
            if i % 20 == 0: print(f"Fresh audit collection {i}/{len(selected)}", flush=True)
    assert not {r["audio_sha256"] for r in records} & {r["audio_sha256"] for r in previous}
    assert len({r["audio_sha256"] for r in records}) == len(records)
    write_jsonl(OUTPUT / "audit.jsonl", records)
    manifest = {"cohort": "fresh_audit_v1", "created_utc": datetime.now(timezone.utc).isoformat(),
                "metadata_revision": METADATA_REVISION, "audio_revision": AUDIO_REVISION,
                "tracks": len(records), "genre_counts": dict(Counter(r["sampling_genre"] for r in records)),
                "original_ids_sha256": hashlib.sha256(json.dumps(sorted(r["id"] for r in previous)).encode()).hexdigest(),
                "exclusion": "All original 1,000 IDs, exact audio hashes, normalized artist credits and parsed collaborator tokens; conservative lexical grouping, aliases/near duplicates not fully resolved",
                "use": "Sealed audit after candidate selection; never fit transforms, train models, rerank candidates or retune using these labels. Only the protocol's predeclared binary promotion check is allowed; it consumes the audit and remains exploratory.",
                "records": [{k: r[k] for k in ("id", "audio_sha256", "sampling_genre", "split", "split_group")} for r in records]}
    path = ROOT / "research/manifests/fresh_audit_v1.json"
    if path.exists() and json.loads(path.read_text())["records"] != manifest["records"]:
        raise ValueError("Existing frozen audit manifest differs; do not silently replace it")
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"tracks": len(records), "genre_counts": manifest["genre_counts"], "artist_credits": len({r["artist"] for r in records})}, indent=2), flush=True)


if __name__ == "__main__": collect()
