"""Plots and honest notes for the fixed model-improvement experiment."""

import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def create_report(folder):
    metrics = json.loads((folder / "metrics.json").read_text())
    figures = folder / "figures"
    figures.mkdir(exist_ok=True)
    names = list(metrics["validation"])
    colors = ["#347f78" if name != metrics["selected"] else "#b26635" for name in names]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    for ax, metric, title in ((axes[0], "precision_at_10", "Weak-genre Precision@10"), (axes[1], "map_at_10", "Weak-genre mAP@10")):
        ax.barh([name.replace("_", " ") for name in names], [metrics["validation"][name][metric] for name in names], color=colors)
        ax.set(title=title, xlabel="Validation score (selected development results)")
    fig.suptitle("Temporal context, teacher distillation, and train-fitted embedding transforms")
    fig.text(.5, .01, "105 validation queries / 800 training candidates · No original test evaluation · Orange: selected by validation mAP@10", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .04, 1, .96))
    fig.savefig(figures / "11_model_improvements.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for kind in ("context_scratch", "context_distilled"):
        history = json.loads((folder / f"{kind}_history.json").read_text())
        axes[0].plot([r["epoch"] for r in history], [r["contrastive_loss"] for r in history], label=kind)
        checks = [r for r in history if r["validation_map_at_10"] is not None]
        axes[1].plot([r["epoch"] for r in checks], [r["validation_map_at_10"] for r in checks], marker="o", label=kind)
    axes[0].set(title="Contrastive component of training loss", xlabel="Epoch", ylabel="NT-Xent")
    axes[1].set(title="Checkpoint selection", xlabel="Epoch", ylabel="Validation mAP@10")
    for ax in axes: ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figures / "12_context_training.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    winner = metrics["selected"]
    notes = f'''# Model improvement experiment: {metrics['run_id']}

## Hypotheses tested
The original encoder averages features with a local receptive field of about 0.30 seconds. Residual dilated context layers extend the theoretical receptive field to about 4.14 seconds; mean/std pooling retains temporal variation. A second student also learns to align with a frozen, train-centered external PANNs embedding. This is teacher supervision and is not purely self-supervised training. The teacher was pretrained externally with labels, with unknown song overlap.

## Fixed protocol
30 epochs by default, seed 42, same 800 training and 105 validation recordings, conservative five-second crop augmentation, and the same 800-song evaluation gallery. No original test song enters inference. Transforms fit training embeddings only. Eight candidate configurations are declared before measurement. Validation chooses checkpoints and the served model.

## Observed result
Selected: **{winner}**. Validation Precision@10: {metrics['validation'][winner]['precision_at_10']:.4f}; mAP@10: {metrics['validation'][winner]['map_at_10']:.4f}.

The report includes failed or weaker candidates. Selection scores are exploratory and require independent listener/future-cohort evaluation. One seed per new neural variant limits conclusions. Existing presentation, original test, and prepared blind study are preserved.
'''
    (folder / "presentation_notes.md").write_text(notes)
