"""Presentation figures for development experiments, clearly separated from test."""

import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def create_report(destination):
    metrics = json.loads((destination / "metrics.json").read_text())
    figures = destination / "figures"
    figures.mkdir(exist_ok=True)
    plt.rcParams.update({"figure.dpi": 140, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    results = metrics["validation_retrieval"]
    names = sorted(results, key=lambda name: results[name]["map_at_10"])
    fig, ax = plt.subplots(figsize=(10, 8))
    colors = ["#9a658f" if name == "supervised_lda" else "#b26635" if name == metrics["selected"] else "#347f78" for name in names]
    ax.barh([name.replace("_", " ") for name in names], [results[name]["map_at_10"] for name in names], color=colors)
    ax.set(xlabel="Validation weak-genre mAP@10", title="Development ablations — selection scores, not new test results")
    fig.text(0.5, 0.01, "Purple: supervised genre-label control · Orange: selected audio representation · No test labels evaluated", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .03, 1, 1))
    fig.savefig(figures / "06_development_ablations.png", bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    seeds = list(metrics["seeds"])
    axes[0].bar(seeds, [metrics["seeds"][s]["validation"]["map_at_10"] for s in seeds], color="#b26635")
    axes[0].axhline(results["standard"]["map_at_10"], linestyle="--", color="#347f78", label="Handcrafted baseline")
    axes[0].set(title="Same CNN and hyperparameters, three seeds", xlabel="Training seed", ylabel="Validation mAP@10", ylim=(0, .23))
    axes[0].legend(fontsize=8)
    for seed in seeds:
        path = destination / f"history_seed{seed}.json"
        if path.exists():
            history = json.loads(path.read_text())
            axes[1].plot([r["epoch"] for r in history], [r["loss"] for r in history], label=f"Seed {seed}")
    axes[1].set(title="Additional training runs", xlabel="Epoch", ylabel="NT-Xent loss")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(figures / "07_seed_stability.png", bbox_inches="tight")
    plt.close(fig)

    displayed = list(dict.fromkeys(["standard", "balanced", "cnn_seed42", "cnn_seed7", "cnn_seed2026", metrics["selected"]]))
    fig, ax = plt.subplots(figsize=(10, 4.5))
    x = np.arange(len(displayed))
    ax.bar(x - .18, [metrics["identification"][name]["recall_at_1"] for name in displayed], .36, label="Recall@1", color="#347f78")
    ax.bar(x + .18, [metrics["identification"][name]["recall_at_5"] for name in displayed], .36, label="Recall@5", color="#b26635")
    ax.axhline(1 / 105, color="gray", linestyle="--", label="Random Recall@1 (1/105)")
    ax.set(xticks=x, xticklabels=[name.replace("_", "\n") for name in displayed], ylim=(0, 1), ylabel="Correct song found", title="Match first 5 seconds to last 5 seconds — 105 validation songs")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figures / "08_cross_section_matching.png", bbox_inches="tight")
    plt.close(fig)
    winner = metrics["selected"]
    scores = [metrics["seeds"][seed]["validation"]["map_at_10"] for seed in seeds]
    baseline = results["standard"]["map_at_10"]
    selected = results[winner]["map_at_10"]
    notes = f'''# Development evidence: {metrics['run_id']}

## What changed
- Repeated 30-epoch raw-waveform contrastive training with seeds 7 and 2026; retained seed 42 as the original reference.
- Compared timbre, harmony, rhythm, equally weighted feature blocks, train-fitted whitened PCA, and fixed-weight audio/CNN fusion.
- Included a supervised LDA projection using training weak-genre labels as a clearly separate control. It is ineligible for the audio-only model selection.
- All transforms fit the 800 training recordings only. Selection uses the 105 validation recordings. The 95 original test songs are excluded from these experiments and the development search index.

## Actual development measurements
- CNN validation mAP@10 across three seeds: mean {np.mean(scores):.4f}, standard deviation {np.std(scores, ddof=1):.4f}; range {min(scores):.4f}–{max(scores):.4f}.
- Original handcrafted validation mAP@10: {baseline:.4f}.
- Selected representation: `{winner}`, validation mAP@10 {selected:.4f}.
- These selection scores are exploratory. They are not an unbiased estimate of future performance and must not be compared with the older test table as if measured on the same queries.

## A second task without genre relevance labels
Each validation song contributes its first five seconds as a query and its last five seconds as the matching gallery item. The 105 gallery excerpts all come from different sections than the queries. Relevance is exact song identity, not genre. This task measures within-song consistency rather than cross-song human similarity. It is a diagnostic, not the selection objective.

## Human evidence remains pending
Blind listening ratings must be supplied by real listeners. No human judgments were generated by the model. A pretrained encoder and independent future test/listening cohort remain useful comparisons.
'''
    (destination / "presentation_notes.md").write_text(notes)
