"""Presentation-ready charts and an evidence summary from the frozen audit."""

import json
import csv
from pathlib import Path
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from broad_encoders import ROOT


NAMES = {'improved': 'Previous selected hybrid', 'baseline': 'Handcrafted audio features',
         'cnn': 'Original waveform CNN', 'context_scratch': 'Contextual waveform CNN',
         'context_distilled': 'Teacher-trained waveform student', 'pretrained': 'PANNs Cnn6 (old input)',
         'panns6_native_raw': 'PANNs Cnn6 (native input)', 'panns10_raw': 'PANNs Cnn10',
         'clmr_raw': 'Pretrained CLMR', 'mert_layer12_raw': 'MERT layer 12, raw cosine',
         'unsupervised': 'CV-selected audio representation', 'supervised': 'CV-selected genre-trained metric',
         'best_standalone_music': 'CV-selected standalone encoder', 'random': 'Random ranking'}


def report():
    folder = ROOT / json.loads((ROOT / 'research/results/broad_latest.json').read_text())['report']
    data = json.loads((folder / 'metrics.json').read_text())
    selection = json.loads((folder / 'selection.json').read_text())
    figures = folder / 'figures'
    figures.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.spines.top': False,
                         'axes.spines.right': False, 'figure.facecolor': 'white'})
    scores = data['fresh_audit']
    with (folder / 'model_comparison.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['model', 'macro_map_at_10', 'map_at_10', 'precision_at_10', 'family_overlap_at_10'])
        writer.writeheader()
        for name, score in scores.items():
            writer.writerow({'model': NAMES[name], **{k: score[k] for k in writer.fieldnames if k != 'model'}})
    order = sorted(scores, key=lambda n: scores[n]['macro_map_at_10'])
    fig, ax = plt.subplots(figsize=(12, 8))
    colors = ['#008674' if n == 'unsupervised' else '#d9872b' if n == 'improved' else '#71889b' for n in order]
    bars = ax.barh([NAMES[n] for n in order], [scores[n]['macro_map_at_10'] for n in order], color=colors)
    ax.bar_label(bars, fmt='%.3f', padding=5)
    ax.set_xlim(0, min(1, max(scores[n]['macro_map_at_10'] for n in order) + .12))
    ax.set_xlabel('Macro-genre mAP@10 (higher is better)')
    ax.set_title('Fresh-song comparison: one fixed 800-song gallery', loc='left', fontweight='bold')
    fig.text(.02, .015, '222 new excerpts; country 12, other genres 30 each. Genre relevance is a proxy for similarity.\nSelections frozen using training-only grouped CV. External pretraining overlap is unknown.', fontsize=9)
    fig.tight_layout(rect=(0, .065, 1, 1))
    fig.savefig(figures / '13_fresh_model_comparison.png', dpi=180)
    plt.close(fig)

    selected = ['improved', 'unsupervised', 'supervised']
    genres = sorted(scores['improved']['per_genre'])
    matrix = np.array([[scores[n]['per_genre'][g]['ap_at_10'] for g in genres] for n in selected])
    fig, ax = plt.subplots(figsize=(12, 4.3))
    im = ax.imshow(matrix, cmap='YlGnBu', vmin=0, vmax=1, aspect='auto')
    ax.set_xticks(range(len(genres)), genres, rotation=20, ha='right')
    ax.set_yticks(range(len(selected)), [NAMES[n] for n in selected])
    for i in range(len(selected)):
        for j in range(len(genres)): ax.text(j, i, f'{matrix[i,j]:.2f}', ha='center', va='center', color='white' if matrix[i,j] > .6 else 'black')
    ax.set_title('Where performance changes: fresh songs by genre', loc='left', fontweight='bold')
    fig.colorbar(im, ax=ax, label='mAP@10')
    fig.tight_layout()
    fig.savefig(figures / '14_genre_breakdown.png', dpi=180)
    plt.close(fig)

    cv = selection['cross_validation']
    ranked = sorted(cv, key=lambda n: cv[n]['macro_map_at_10'])
    fig, ax = plt.subplots(figsize=(12, 10))
    ax.barh(ranked, [cv[n]['macro_map_at_10'] for n in ranked], color=['#008674' if n == selection['selected']['unsupervised'] else '#71889b' for n in ranked])
    ax.set_xlabel('Mean fold macro-genre mAP@10')
    ax.set_title(f'Training-only artist-group CV: {len(cv)} configurations', loc='left', fontweight='bold')
    fig.tight_layout()
    fig.savefig(figures / '15_training_cv_grid.png', dpi=180)
    plt.close(fig)

    old, new = scores['improved'], scores['unsupervised']
    delta = data['paired_selected_minus_current']['macro_map_at_10']
    chosen_spec = selection['candidates'][selection['selected']['unsupervised']]
    pipeline = json.dumps(chosen_spec, sort_keys=True)
    lines = ['# Broader model comparison and fresh-song check', '',
             f"Run: `{data['run_id']}`. Frozen selection SHA256: `{data['selection_sha256']}`.", '',
             f"The preselected audio model is **{selection['selected']['unsupervised']}**. Its fresh-song macro-genre mAP@10 is **{new['macro_map_at_10']:.4f}**, compared with **{old['macro_map_at_10']:.4f}** for the previous selected hybrid.", '',
             f"Absolute change: **{delta['difference']:+.4f}**; paired artist-group bootstrap 95% interval **[{delta['ci95'][0]:+.4f}, {delta['ci95'][1]:+.4f}]**. Relative change: **{(new['macro_map_at_10']/old['macro_map_at_10']-1)*100:.1f}%**.", '',
             f"Precision@10 changes from **{old['precision_at_10']:.4f}** to **{new['precision_at_10']:.4f}**. This is the fraction of ten retrieved songs sharing the query's assigned source genre family, not a listener-approval rate.", '',
             f"Compared **{len(cv)} CV configurations**, with frozen PANNs Cnn6/Cnn10, CLMR, MERT (four fixed poolings), train-only transforms, three fixed blends, and two explicitly genre-supervised distance models. The audit also includes our three existing waveform models, handcrafted features and seeded random ranking.", '',
             f"Exact preselected pipeline: `{pipeline}`. For this run the cosine blend is 75% train-centered Cnn10, 12.5% train-centered original Cnn6 and 12.5% standardized handcrafted features. Genres select the configuration on CV but are not inputs to live audio queries.", '',
             'The standalone centered Cnn10 and selected blend are effectively tied on the fresh cohort. This comparison supports an improvement over the previous hybrid; it does not establish that the blend beats standalone Cnn10. MERT’s fresh reference below is explicitly last-layer raw cosine; its four pooling choices and transformed versions were all compared on training CV in figure 15.', '',
             '## Fresh audit', '', '| Model | Macro mAP@10 | Query mAP@10 | P@10 | Multi-label overlap P@10 |', '|---|---:|---:|---:|---:|']
    for name in reversed(order):
        s = scores[name]
        lines.append(f"| {NAMES[name]} | {s['macro_map_at_10']:.4f} | {s['map_at_10']:.4f} | {s['precision_at_10']:.4f} | {s['family_overlap_at_10']:.4f} |")
    lines += ['', '## How the comparison stays separated', '',
              '1. The initial 95-song test is not reopened.',
              '2. Three artist-group folds of the 800 original training songs select representations and transforms. Every mean, scaler and metric is refit inside a fold.',
              '3. The selection file is written before the separate audit command computes fresh-cohort scores.',
              '4. All fresh queries search the same 800-song gallery. The 905-song live-demo library has a different role and size.',
              '5. The previous 105-song validation set is reported descriptively and never chooses this run’s winner.', '',
              '## Model decision', '',
              ('The preselected audio representation passes the predeclared improvement check. It may become the local demo default. This is an exploratory promotion that consumes the audit, not an independent post-promotion test.' if data['promoted'] else 'The preselected audio representation does not pass the predeclared improvement check. The previous hybrid remains the local demo default; do not switch to another model by scanning the fresh scores.'), '',
              f"The separately selected supervised control is `{selection['selected']['supervised']}`. Its training genre labels are explicit supervision, so it is not silently substituted for the audio-only representation.", '',
              '## Interpretation and limits', ''] + ['- ' + s for s in data['limitations']] + ['',
              'The bootstrap interval reflects this cohort’s sampling variation; it does not account for unknown external pretraining overlap, the whole model search, or dataset bias. No best-possible performance claim is supported.', '',
              '## Research and reproduction', '',
              'See `research/BENCHMARK_RESEARCH.md` for primary sources and alternatives considered. See `research/BROAD_BENCHMARK.md` for commands. Figures 13–15 and section 13 of `LAB_NOTEBOOK.ipynb` can be used in the presentation.', '']
    (folder / 'presentation_notes.md').write_text('\n'.join(lines))
    latency = ROOT / 'research/data/broad_cache/latency.json'
    if latency.exists(): shutil.copyfile(latency, folder / 'latency.json')
    presentation = ROOT / 'presentation/model-comparison'
    presentation.mkdir(exist_ok=True)
    (presentation / 'README.md').write_text('\n'.join(lines))
    for image in figures.glob('*.png'): shutil.copyfile(image, presentation / image.name)
    print(folder / 'presentation_notes.md')


if __name__ == '__main__': report()
