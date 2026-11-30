"""Static scientific figures and presentation evidence for one completed run."""

from collections import Counter
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA

from audio_ml import nearest


def create_report(destination, rows, baseline, trained, features):
    figures = destination / "figures"
    figures.mkdir(exist_ok=True)
    metrics = json.loads((destination / "metrics.json").read_text())
    history = json.loads((destination / "training_history.json").read_text())
    plt.rcParams.update({"figure.dpi": 140, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    colors = plt.get_cmap("tab10").colors

    def save(name):
        plt.tight_layout()
        plt.savefig(figures / name, bbox_inches="tight")
        plt.close()

    counts = Counter(row["sampling_genre"] for row in rows)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].barh(list(counts), list(counts.values()), color=colors[:len(counts)])
    axes[0].set(title="Pilot genre sampling", xlabel="Recordings (weak source-derived categories)")
    years = [row["release_year"] for row in rows if row["release_year"]]
    axes[1].hist(years, bins=20, color="#347f78", edgecolor="white")
    axes[1].set(title="Source release years", xlabel="Listed release year", ylabel="Recordings")
    save("01_dataset.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot([row["epoch"] for row in history], [row["train_loss"] for row in history], color="#347f78")
    axes[0].set(title="Contrastive training", xlabel="Epoch", ylabel="NT-Xent loss (lower is better)")
    evaluated = [row for row in history if row["validation_map_at_10"] is not None]
    axes[1].plot([row["epoch"] for row in evaluated], [row["validation_map_at_10"] for row in evaluated], marker="o", color="#b26635", label="Trained CNN")
    for name, color in (("handcrafted", "#347f78"), ("untrained_cnn", "#7a7a7a")):
        axes[1].axhline(metrics["models"][name]["validation"]["map_at_10"], color=color, linestyle="--", label=name.replace("_", " "))
    axes[1].axvline(metrics["best_epoch"], color="#b26635", alpha=0.3, label="Chosen checkpoint")
    axes[1].set(title="Validation-only checkpoint selection", xlabel="Epoch", ylabel="Weak-genre mAP@10")
    axes[1].legend(fontsize=8)
    save("02_learning.png")

    fig, ax = plt.subplots(figsize=(9, 4.5))
    names = list(metrics["models"])
    values = [metrics["models"][name]["test"]["precision_at_10"] for name in names]
    intervals = np.array([metrics["models"][name]["test"]["precision_at_10_ci95"] for name in names])
    errors = np.stack([np.maximum(0, np.array(values) - intervals[:, 0]), np.maximum(0, intervals[:, 1] - np.array(values))])
    ax.bar([name.replace("_", " ") for name in names], values, color=["#999999", "#347f78", "#bbab7b", "#b26635"], yerr=errors, capsize=5)
    ax.set(ylim=(0, max(0.6, float(intervals[:, 1].max()) + 0.08)), title="Held-out retrieval: same weak genre among top 10", ylabel="Precision@10 (higher is better)")
    fig.text(0.5, -0.01, "95% artist-group bootstrap intervals · genre agreement is not a listening-quality score", ha="center", fontsize=9)
    save("03_model_comparison.png")

    train = np.array([row["split"] == "train" for row in rows])
    labels = np.array([row["sampling_genre"] for row in rows])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, vectors, title in ((axes[0], baseline, "Handcrafted audio features"), (axes[1], trained, "Contrastively trained waveform CNN")):
        reducer = PCA(n_components=2, random_state=42).fit(vectors[train])
        coordinates = reducer.transform(vectors)
        for index, genre in enumerate(sorted(set(labels))):
            mask = labels == genre
            ax.scatter(coordinates[mask, 0], coordinates[mask, 1], s=9, alpha=0.6, color=colors[index], label=genre)
        ax.set(title=title, xlabel="Principal component 1", ylabel="Principal component 2")
    axes[1].legend(fontsize=7, loc="best")
    fig.suptitle("Two-dimensional projection; PCA fitted on training data only")
    save("04_embeddings.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, name in zip(axes, ("handcrafted", "contrastive_cnn")):
        probe = metrics["models"][name]["test_linear_probe"]
        matrix = np.array(probe["confusion_matrix"])
        image = ax.imshow(matrix, cmap="Blues")
        ax.set(xticks=range(len(probe["classes"])), yticks=range(len(probe["classes"])),
               xticklabels=probe["classes"], yticklabels=probe["classes"], xlabel="Predicted weak genre", ylabel="Source weak genre",
               title=f"{name.replace('_', ' ')} linear probe\nmacro F1 = {probe['macro_f1']:.3f}")
        plt.setp(ax.get_xticklabels(), rotation=65, ha="right")
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                ax.text(j, i, str(matrix[i, j]), ha="center", va="center", fontsize=7, color="white" if matrix[i, j] > matrix.max() / 2 else "black")
    save("05_confusion.png")

    review = []
    seen = set()
    for index, row in enumerate(rows):
        if row["split"] == "test" and row["sampling_genre"] not in seen:
            seen.add(row["sampling_genre"])
            review.append({"query_id": row["id"], "artist": row["artist"], "title": row["title"], "sampling_genre": row["sampling_genre"],
                           "baseline": nearest(baseline, index, rows, exclude_artist=True), "cnn": nearest(trained, index, rows, exclude_artist=True),
                           "listener_rating": None, "notes": "Unrated. Suggestions here use the full library for listening, unlike the training-only metric gallery."})
    (destination / "listening_review.json").write_text(json.dumps(review, indent=2) + "\n")
    base = metrics["models"]["handcrafted"]["test"]
    cnn = metrics["models"]["contrastive_cnn"]["test"]
    notes = f'''# Presentation evidence: {metrics['run_id']}

## Question
Can a small contrastively trained waveform encoder retrieve acoustically related music from short real-song excerpts?

## What was actually run
- {len(rows)} short recordings; {dict(Counter(row['split'] for row in rows))}.
- Audio-derived handcrafted features versus untrained and trained waveform CNNs, plus a seeded random-ranking control.
- Two independent crops of one training song form a positive pair. Genre/artist/source BPM/key are not encoder inputs.
- Checkpoint chosen at epoch {metrics['best_epoch']} using validation weak-genre mAP@10. The test split was opened after selection.

## Measured results
- Handcrafted test Precision@10: {base['precision_at_10']:.4f}; mAP@10: {base['map_at_10']:.4f}.
- Trained CNN test Precision@10: {cnn['precision_at_10']:.4f}; mAP@10: {cnn['map_at_10']:.4f}.
- A top-10 genre match is not proof that two songs sound similar to a listener.
- Human listening ratings are still empty; do not present them as measured results.

## Figures
1. Dataset balance and release years.
2. Training loss and validation-only checkpoint selection.
3. Held-out model comparison with artist-group bootstrap intervals.
4. Training-fitted PCA projections (a visualization, not an accuracy metric).
5. Supervised linear-probe confusion matrices on weak genre labels.

## Limitations to state aloud
One seed, a small historical pilot, noisy genre tags, incomplete collaboration/near-duplicate resolution, and unverified public-mirror redistribution/training permissions. Audio and local model weights are not included in the public report. This is an exploratory experiment, not evidence of state-of-the-art performance.

## Next evidence needed
Blind listening comparisons, a second seed, stronger artist identity auditing, and a pretrained audio-representation baseline. Future tuning should not repeatedly optimize against this consumed test set.
'''
    (destination / "presentation_notes.md").write_text(notes)
