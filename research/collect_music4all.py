"""Collect a version-pinned, genre-balanced Music4All audio pilot from public mirrors."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import wave

from music4all import GENRES, assign_splits, load_catalog, select_pilot, write_jsonl


METADATA_REPO = "Leon299/music4all"
METADATA_REVISION = "a391160e3e17f351d5ab2d05439a7d3d7f0440eb"
AUDIO_REPO = "nicolaus625/cmi"
AUDIO_REVISION = "915068b9fdc7df0b26e9771f8db85470415f0bbd"
TABLES = ("id_information.csv", "id_genres.csv", "id_metadata.csv", "id_tags.csv", "id_lang.csv")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url, destination, expected_hash=None, expected_size=None):
    destination.parent.mkdir(parents=True, exist_ok=True)
    def valid(path):
        return (path.is_file() and path.stat().st_size > 0
                and (expected_size is None or path.stat().st_size == expected_size)
                and (expected_hash is None or sha256(path) == expected_hash))
    if valid(destination):
        return
    temporary = destination.with_suffix(destination.suffix + ".part")
    command = ["curl", "--fail", "--location", "--silent", "--show-error", "--retry", "2",
               "--connect-timeout", "15", "--max-time", "120", url, "--output", str(temporary)]
    subprocess.run(command, check=True, capture_output=True)
    if not valid(temporary):
        temporary.unlink(missing_ok=True)
        raise ValueError(f"Checksum or size validation failed for {destination.name}")
    temporary.replace(destination)


def audio_index(raw):
    destination = raw / "audio_index.json"
    if destination.exists():
        cached = json.loads(destination.read_text())
        if cached.get("revision") == AUDIO_REVISION:
            return cached["files"]
    url = f"https://huggingface.co/api/datasets/{AUDIO_REPO}/tree/{AUDIO_REVISION}/music4all/audios?limit=1000"
    files = []
    while url:
        headers = raw / "index-headers.tmp"
        response = subprocess.run(["curl", "-fLsS", "--retry", "2", "--max-time", "120", "-D", str(headers), url], check=True, capture_output=True)
        files.extend(item for item in json.loads(response.stdout) if item.get("type") == "file")
        url = None
        for line in headers.read_text().splitlines():
            if line.lower().startswith("link:"):
                for part in line[5:].split(","):
                    if 'rel="next"' in part:
                        url = part.split("<")[1].split(">")[0]
        print(f"Indexed {len(files)} audio files", flush=True)
    destination.write_text(json.dumps({"repository": AUDIO_REPO, "revision": AUDIO_REVISION, "files": files}, indent=2))
    (raw / "index-headers.tmp").unlink(missing_ok=True)
    return files


def validate_audio(path):
    # wave parses headers; ffmpeg decodes the complete clip and catches truncated data.
    subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-i", str(path), "-f", "null", "-"], check=True, capture_output=True)
    with wave.open(str(path)) as audio:
        frames, rate = audio.getnframes(), audio.getframerate()
        duration = frames / rate
        if not 8 <= duration <= 90:
            raise ValueError(f"Unexpected excerpt duration: {duration:.2f}s")
        if len(audio.readframes(frames)) != frames * audio.getnchannels() * audio.getsampwidth():
            raise ValueError("Incomplete PCM payload")
        return {"duration_seconds": duration, "sample_rate": rate, "channels": audio.getnchannels(), "sample_width_bytes": audio.getsampwidth()}


def collect_one(row, output):
    remote = row["remote_audio"]
    path = output / "audio" / (row["id"] + ".wav")
    url = f"https://huggingface.co/datasets/{AUDIO_REPO}/resolve/{AUDIO_REVISION}/{remote['path']}"
    download(url, path, remote.get("lfs", {}).get("oid"), remote.get("size"))
    details = validate_audio(path)
    result = {k: v for k, v in row.items() if k != "remote_audio"}
    return {**result, "audio_path": str(path.resolve()), "audio_relative_path": "audio/" + path.name,
            "audio_url": url, "audio_sha256": sha256(path), "audio": details,
            "approximate_bars_at_source_bpm": round(details["duration_seconds"] * row["bpm"] / 240, 2) if row["bpm"] else None,
            "meter_assumption": "4/4 for approximate bar count only; no downbeat annotation",
            "source_audio_quality": "WAV research mirror of originally MP3 Music4All excerpts; lossless master provenance not established"}


def write_browser(output, rows):
    # textContent is used for every remote metadata value; never interpolate it as HTML.
    payload = json.dumps([{k: row.get(k) for k in ("id", "artist", "title", "sampling_genre", "genres", "release_year", "bpm", "key", "audio_relative_path")} for row in rows], ensure_ascii=False).replace("<", "\\u003c")
    html = '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Music4All research collection</title>
<style>body{font:16px system-ui;background:#f5f5f2;color:#18251e;max-width:1100px;margin:40px auto;padding:0 24px}h1{font-size:36px;margin-bottom:12px}.notice{color:#526057;line-height:1.5}input,select{font:inherit;padding:12px;border:1px solid #b9c9be;border-radius:8px;margin:10px 8px 10px 0}input{width:min(420px,80%)}article{background:white;border:1px solid #d8e1da;border-radius:12px;padding:20px;margin:12px 0}h2{font-size:19px;margin:0 0 6px}.meta{color:#526057}audio{display:block;width:min(100%,550px);margin-top:14px}button{font:inherit;padding:10px 20px;cursor:pointer}#count{font-weight:600}</style>
<h1>Music4All research collection</h1><p class="notice">Real recordings across eight genre families. These are short research excerpts, not verified lossless masters. BPM and key are supplied historical estimates. Exact release dates and record labels are not supplied. All audio is kept local.</p>
<label>Find a song <input id="query" placeholder="Search artist or title"></label><label>Genre <select id="genre"><option value="">All genres</option></select></label><p id="count"></p><section id="results"></section><button id="more">Show more</button>
<script>const tracks=PAYLOAD;const q=document.querySelector('#query'),g=document.querySelector('#genre'),out=document.querySelector('#results');let limit=30;
for(const genre of [...new Set(tracks.map(t=>t.sampling_genre))].sort()){const o=document.createElement('option');o.value=genre;o.textContent=genre;g.append(o)}
function render(){out.replaceChildren();const filtered=tracks.filter(t=>(!g.value||t.sampling_genre===g.value)&&(t.artist+' '+t.title).toLowerCase().includes(q.value.toLowerCase()));document.querySelector('#count').textContent=filtered.length+' recordings';for(const t of filtered.slice(0,limit)){const card=document.createElement('article'),title=document.createElement('h2'),artist=document.createElement('p'),meta=document.createElement('p'),audio=document.createElement('audio');title.textContent=t.title;artist.textContent=t.artist;meta.className='meta';meta.textContent=[t.sampling_genre,t.release_year||'year unknown',t.bpm?Math.round(t.bpm)+' BPM':'BPM unknown',t.key||'key unknown'].join(' · ');audio.controls=true;audio.preload='none';audio.src=t.audio_relative_path;card.append(title,artist,meta,audio);out.append(card)}document.querySelector('#more').hidden=limit>=filtered.length}
q.oninput=g.onchange=()=>{limit=30;render()};document.querySelector('#more').onclick=()=>{limit+=30;render()};render();</script></html>'''.replace("PAYLOAD", payload)
    (output / "index.html").write_text(html, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--raw", type=Path, default=Path("research/data/raw/music4all"))
    parser.add_argument("--output", type=Path, default=Path("research/data/music4all"))
    parser.add_argument("--snapshot", type=Path, help="Reproduce a frozen cohort of IDs, audio hashes, and partitions")
    args = parser.parse_args()
    args.raw.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)
    for name in TABLES:
        url = f"https://huggingface.co/datasets/{METADATA_REPO}/resolve/{METADATA_REVISION}/{name}"
        download(url, args.raw / name)
    readme_url = f"https://huggingface.co/datasets/{AUDIO_REPO}/resolve/{AUDIO_REVISION}/music4all/readme.txt"
    download(readme_url, args.raw / "source_readme.txt")
    catalog = load_catalog(args.raw)
    index = audio_index(args.raw)
    available = {Path(item["path"]).stem for item in index}
    write_jsonl(args.output / "catalog.jsonl", ({**row, "audio_available_in_mirror": row["id"] in available} for row in catalog))
    exclusions_path = args.output / "quality_exclusions.json"
    exclusions = json.loads(exclusions_path.read_text()) if exclusions_path.exists() else {}
    snapshot = json.loads(args.snapshot.read_text()) if args.snapshot else None
    if snapshot:
        if snapshot["metadata_revision"] != METADATA_REVISION or snapshot["audio_revision"] != AUDIO_REVISION:
            raise ValueError("Snapshot and collector source revisions differ")
        by_id = {row["id"]: row for row in catalog}
        audio_by_id = {Path(item["path"]).stem: item for item in index}
        records = snapshot["records"]
        if len({row["id"] for row in records}) != len(records):
            raise ValueError("Duplicate IDs in frozen snapshot")
        selected = []
        for record in records:
            row = by_id[record["id"]]
            remote = audio_by_id[record["id"]]
            if remote.get("lfs", {}).get("oid") != record["audio_sha256"]:
                raise ValueError(f"Frozen audio hash mismatch: {record['id']}")
            selected.append({**row, "sampling_genre": record["sampling_genre"], "remote_audio": remote})
        args.count = len(selected)
        exclusions.update(snapshot.get("quality_exclusions", {}))
    else:
        selected = select_pilot([row for row in catalog if row["id"] not in exclusions], index, args.count)
    write_jsonl(args.output / "selected.jsonl", selected)
    print(f"Catalog: {len(catalog)}; mirror audio: {len(available)}; selected: {len(selected)}", flush=True)
    rows, failures = [], []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(collect_one, row, args.output): row for row in selected}
        for completed, future in enumerate(as_completed(futures), 1):
            row = futures[future]
            try:
                rows.append(future.result())
            except Exception as error:
                failures.append({"id": row["id"], "error": str(error)})
            if completed % 25 == 0 or completed == len(selected):
                print(f"Processed {completed}/{len(selected)}; valid {len(rows)}; failures {len(failures)}", flush=True)
    rows.sort(key=lambda row: (list(GENRES).index(row["sampling_genre"]), -(row["historical_popularity"] or 0), row["id"]))
    rows = assign_splits(rows)
    if snapshot:
        expected = {row["id"]: row["split"] for row in snapshot["records"]}
        if any(row["split"] != expected[row["id"]] for row in rows):
            raise ValueError("Recomputed partitions differ from frozen snapshot")
    write_jsonl(args.output / "pilot.jsonl", rows)
    for split in ("train", "validation", "test"):
        # Training inputs intentionally exclude Spotify-derived metadata.
        write_jsonl(args.output / "splits" / f"{split}.jsonl", (
            {k: row[k] for k in ("id", "audio_path", "audio_sha256", "split", "split_group")}
            for row in rows if row["split"] == split
        ))
    write_browser(args.output, rows)
    report = {
        "collected_at_utc": datetime.now(timezone.utc).isoformat(),
        "metadata_tracks": len(catalog), "available_audio_tracks": len(available),
        "requested_pilot_tracks": args.count, "selected_tracks": len(selected),
        "quality_exclusions": exclusions,
        "validated_audio_tracks": len(rows), "failures": failures,
        "sampling_genre_counts": dict(Counter(row["sampling_genre"] for row in rows)),
        "split_counts": dict(Counter(row["split"] for row in rows)),
        "unique_artist_credits": len({row["artist"] for row in rows}),
        "unique_audio_hashes": len({row["audio_sha256"] for row in rows}),
        "audio_hours": sum(row["audio"]["duration_seconds"] for row in rows) / 3600,
        "audio_bytes": sum((args.output / row["audio_relative_path"]).stat().st_size for row in rows),
        "field_coverage": {key: sum(row.get(key) is not None for row in rows) for key in ("artist", "title", "genres", "release_year", "release_date", "record_labels", "bpm", "key")},
        "metadata_repository": METADATA_REPO, "metadata_revision": METADATA_REVISION,
        "audio_repository": AUDIO_REPO, "audio_revision": AUDIO_REVISION,
        "metadata_checksums": {name: sha256(args.raw / name) for name in TABLES},
        "rights_status": "Public third-party research mirrors; original audio copyright retained. Redistribution/training permissions not independently established; no royalty-free claim.",
        "limitations": ["Originally lossy excerpts; WAV does not establish lossless master provenance.",
                        "Genre labels are noisy/multilabel; sampling families are curation labels, not ground truth.",
                        "Popularity and BPM/key are historical supplied values, not current or independently measured.",
                        "Release year may describe the listed release; exact release dates and record labels are unknown.",
                        "Artist-credit grouping does not resolve individual artists inside every collaboration.",
                        "The mirror subset and popularity-biased pilot are not representative of all music."]}
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("validated_audio_tracks", "sampling_genre_counts", "split_counts", "field_coverage")}, indent=2), flush=True)
    if failures or len(rows) < args.count:
        sys.exit(2)


if __name__ == "__main__":
    main()
