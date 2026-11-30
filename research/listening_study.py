"""Create a reproducible blinded local listening comparison and score real ratings.

No audio is copied or uploaded. Model identity is hidden from the listening view;
the answer key is local and should not be shown to participants.
"""

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from audio_ml import dataset_rows, manifest_digest


ROOT = Path(__file__).resolve().parents[1]
FIELDS = ("task_id", "listener_id", "a_similarity", "b_similarity", "preference", "notes")


def create_study(per_genre=2, seed=1729):
    if per_genre < 1:
        raise ValueError("per_genre must be positive")
    original = ROOT / json.loads((ROOT / "research/runs/latest.json").read_text())["run"]
    development = ROOT / json.loads((ROOT / "research/runs/development_latest.json").read_text())["run"]
    rows = dataset_rows(ROOT / "research/data/music4all")
    lookup = {row["id"]: row for row in rows}
    with np.load(original / "retrieval_index.npz", allow_pickle=False) as source:
        base_ids, base_vectors = source["ids"].tolist(), source["baseline"].copy()
    with np.load(development / "retrieval_index.npz", allow_pickle=False) as source:
        dev_ids, dev_vectors = source["ids"].tolist(), source["vectors"].copy()
    if base_ids != [row["id"] for row in rows] or any(i not in lookup for i in dev_ids):
        raise ValueError("Index/manifest mismatch")
    base_lookup, dev_lookup = {v: i for i, v in enumerate(base_ids)}, {v: i for i, v in enumerate(dev_ids)}
    gallery = [row["id"] for row in rows if row["split"] == "train"]
    rng = np.random.default_rng(seed)
    by_genre = defaultdict(list)
    for row in rows:
        if row["split"] == "validation" and row["id"] in dev_lookup:
            by_genre[row["sampling_genre"]].append(row)
    tasks, answer_key = [], {}
    for genre in sorted(by_genre):
        pool = sorted(by_genre[genre], key=lambda r: r["id"])
        selected = rng.choice(len(pool), min(per_genre, len(pool)), replace=False)
        for query in [pool[i] for i in selected]:
            lists = {}
            allowed = [track for track in gallery if lookup[track]["audio_sha256"] != query["audio_sha256"] and lookup[track]["split_group"] != query["split_group"]]
            for name, ids, vectors, mapping in (("handcrafted", base_ids, base_vectors, base_lookup), ("development", dev_ids, dev_vectors, dev_lookup)):
                scores = vectors @ vectors[mapping[query["id"]]]
                lists[name] = sorted(allowed, key=lambda i: (-float(scores[mapping[i]]), i))[:2]
            if any(len(v) != 2 for v in lists.values()):
                raise ValueError("Not enough unique candidate recordings")
            assignment = list(rng.permutation(["handcrafted", "development"]))
            task_id = f"Q{len(tasks) + 1:02d}"
            tasks.append({"task_id": task_id, "query_id": query["id"], "A": lists[assignment[0]], "B": lists[assignment[1]],
                          "same_recommendation_lists": lists[assignment[0]] == lists[assignment[1]]})
            answer_key[task_id] = {"A": assignment[0], "B": assignment[1], "genre": genre, "artist_group": query["split_group"]}
    study_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_blind"
    destination = ROOT / "research/data/listening_reviews" / study_id
    destination.mkdir(parents=True)
    study = {"study_id": study_id, "seed": seed, "manifest_sha256": manifest_digest(rows), "tasks": tasks,
             "source_runs": {"handcrafted": str(original.relative_to(ROOT)), "development": str(development.relative_to(ROOT))},
             "excerpt_seconds": 8, "instructions": "Listen to the query, then both lists. Rate each list 1 (very different) to 5 (very similar). Consider rhythm, sound/instruments, energy and harmony. Choose A, B, tie or unsure. Judge what you hear; do not infer model identity. You may leave tasks unfilled.",
             "limitations": "Model order randomized independently by task. Two suggestions per list from the same training-only gallery. Same tracks can occur in both lists. Track identity may be recognized; model identities remain hidden. This is a small exploratory comparison, not a population study."}
    (destination / "tasks.json").write_text(json.dumps(study, indent=2) + "\n")
    (destination / "answer_key.json").write_text(json.dumps(answer_key, indent=2) + "\n")
    with (destination / "ratings.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows({"task_id": task["task_id"]} for task in tasks)
    (ROOT / "research/data/listening_reviews/latest.json").write_text(json.dumps({"study": str(destination.relative_to(ROOT))}, indent=2) + "\n")
    print(f"Created {len(tasks)} blinded tasks. Ratings are blank. Local study: {destination.relative_to(ROOT)}")
    return destination


def score_ratings(study, key, ratings, seed=1729):
    valid_ids = {task["task_id"] for task in study["tasks"]}
    seen, completed, skipped = set(), [], 0
    for row in ratings:
        task_id = row.get("task_id")
        if task_id not in valid_ids or task_id not in key:
            raise ValueError(f"Unknown task: {task_id}")
        fields = [row.get(name, "").strip() for name in ("listener_id", "a_similarity", "b_similarity", "preference")]
        if not any(fields):
            skipped += 1
            continue
        listener, a, b, preference = fields
        if not all(fields):
            raise ValueError(f"Incomplete rating: {task_id}; all four rating fields are required")
        if (task_id, listener) in seen:
            raise ValueError(f"Duplicate listener/task pair: {task_id}")
        seen.add((task_id, listener))
        try:
            a, b = float(a), float(b)
        except ValueError as error:
            raise ValueError(f"Invalid numeric ratings: {task_id}") from error
        if not np.isfinite([a, b]).all() or any(v < 1 or v > 5 or not v.is_integer() for v in (a, b)):
            raise ValueError(f"Similarity ratings must be integers 1–5: {task_id}")
        if preference not in ("A", "B", "tie", "unsure"):
            raise ValueError(f"Preference must be A, B, tie or unsure: {task_id}")
        scores = {key[task_id]["A"]: a, key[task_id]["B"]: b}
        completed.append({"task_id": task_id, "listener": listener, "artist_group": key[task_id]["artist_group"],
                          "difference": scores["development"] - scores["handcrafted"],
                          "preference": key[task_id][preference] if preference in ("A", "B") else preference})
    summary = {"study_id": study["study_id"], "rated_listener_task_pairs": len(completed),
               "rated_queries": len({r["task_id"] for r in completed}), "listeners": len({r["listener"] for r in completed}),
               "unfilled_rows": skipped, "mean_rating_difference_development_minus_handcrafted": None,
               "rating_difference_ci95": None, "preference_counts": None,
               "note": "No ratings means no measured human result. Intervals cluster by query artist group and are exploratory with few groups/listeners."}
    if not completed:
        return summary
    # Average listeners within query, then average queries (avoid repeated votes
    # giving one query more weight). Bootstrap artist groups, not rating rows.
    per_query = defaultdict(list)
    for row in completed:
        per_query[row["task_id"]].append(row)
    query_scores = [{"artist_group": values[0]["artist_group"], "difference": float(np.mean([v["difference"] for v in values]))} for values in per_query.values()]
    summary["mean_rating_difference_development_minus_handcrafted"] = float(np.mean([v["difference"] for v in query_scores]))
    groups = sorted({row["artist_group"] for row in query_scores})
    if len(groups) >= 2:
        rng = np.random.default_rng(seed)
        by_group = {group: [r["difference"] for r in query_scores if r["artist_group"] == group] for group in groups}
        bootstrap = [np.mean([value for g in rng.choice(groups, len(groups), replace=True) for value in by_group[g]]) for _ in range(2000)]
        summary["rating_difference_ci95"] = np.quantile(bootstrap, [.025, .975]).tolist()
    summary["preference_counts"] = {name: sum(r["preference"] == name for r in completed) for name in ("handcrafted", "development", "tie", "unsure")}
    return summary


def show_task(destination, task_id, play=False):
    from IPython.display import Audio, display
    import soundfile as sf
    study = json.loads((destination / "tasks.json").read_text())
    task = next((r for r in study["tasks"] if r["task_id"] == task_id), None)
    if task is None:
        raise ValueError(f"Unknown task: {task_id}")
    print(study["instructions"])
    print(f"Task {task_id}: query, A1/A2, B1/B2. Model identities hidden.")
    if not play:
        print("Playback disabled; set PLAY_LISTENING=True locally. Clear audio outputs before sharing.")
        return
    lookup = {r["id"]: r for r in dataset_rows(ROOT / "research/data/music4all")}
    for label, track_id in [("Query", task["query_id"]), *[(f"{arm}{i + 1}", v) for arm in ("A", "B") for i, v in enumerate(task[arm])]]:
        samples, rate = sf.read(lookup[track_id]["resolved_audio_path"])
        print(label)
        display(Audio(samples[:round(study["excerpt_seconds"] * rate)].T, rate=rate))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--create", action="store_true")
    mode.add_argument("--score", type=Path)
    parser.add_argument("--per-genre", type=int, default=2)
    args = parser.parse_args()
    if args.create:
        create_study(args.per_genre)
    else:
        study = json.loads((args.score / "tasks.json").read_text())
        key = json.loads((args.score / "answer_key.json").read_text())
        with (args.score / "ratings.csv").open(newline="") as stream:
            summary = score_ratings(study, key, list(csv.DictReader(stream)))
        (args.score / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
