"""Create the living, executable lab notebook without embedding copyrighted audio."""

from pathlib import Path
import nbformat as nbf


ROOT = Path(__file__).resolve().parents[1]


def build():
    notebook = nbf.v4.new_notebook()
    cells = []
    def md(text):
        cells.append(nbf.v4.new_markdown_cell(text.strip()))
    def code(text):
        cells.append(nbf.v4.new_code_cell(text.strip()))

    md('''# Music Similarity Through Audio Representation Learning

**Living lab notebook — DJ Setlist Studio**

This is the central record for the data-science project: question, dataset,
methods, test evidence, measured results, figures, listening examples, and limitations.
The web interface is not needed to run this work.

**Main question:** Can an audio encoder trained on two crops of the same song
learn a useful representation for retrieving related recordings?

**Current evidence:** one exploratory pilot with noisy genre-based relevance.
These metrics do not establish human-perceived musical similarity.

## Run this yourself
1. Open the repository folder in VS Code. Install the Microsoft Python and Jupyter extensions if needed.
2. In a terminal, run `bash scripts/setup_research.sh` once. Python 3.12+ is required.
3. Open this notebook and choose **DJ Setlist Studio (.venv)** as the kernel.
4. Click **Run All** to reproduce the saved report. Set `RUN_NEW_EXPERIMENT = True`
   below to retrain against the local dataset.

The dataset is already downloaded on the project computer. On a different machine,
collect it using the command in the data section first. Downloaded audio, caches,
and model weights stay local; GitHub contains code, metrics, figures, and this notebook.
''')
    code('''from pathlib import Path
import json, sys, subprocess, os
from IPython.display import display, Markdown, Image, Audio

ROOT = next((p for p in [Path.cwd(), *Path.cwd().parents] if (p / "research" / "run_experiment.py").exists()), None)
assert ROOT is not None, "Open this notebook from inside the dj-setlist-studio repository."
sys.path.insert(0, str(ROOT / "research"))
RUN_NEW_EXPERIMENT = False
EPOCHS = 30
SEED = 42
DATA = ROOT / "research/data/music4all"
print("Repository:", ROOT.name)
print("Project virtual environment kernel:", str(ROOT / ".venv") in sys.executable)
print("Local audio available:", (DATA / "pilot.jsonl").exists())''')
    md('''## 1. Research log and reproducibility

Every new experiment receives a timestamped folder in `research/runs/`. It records
the configuration, code hashes, dataset fingerprint, software versions, tests,
checkpoint, model index, training history, and failure status if applicable.
`research/results/` contains shareable reports and figures. Reading a saved report
does not rerun training or create new test measurements.

The initial collection contains 1,000 distinct excerpts sampled across eight genre
families, with artist-credit and exact-audio groups kept inside one partition.
Source labels are noisy. Release year, supplied BPM/key, popularity, artist name,
and title are not fed into the audio encoder.

On a new machine, data collection is:
```sh
python3 research/collect_music4all.py --snapshot research/manifests/pilot_snapshot.json
```
This uses the frozen IDs and partitions rather than silently choosing a new cohort.
''')
    code('''if RUN_NEW_EXPERIMENT:
    assert (DATA / "pilot.jsonl").exists(), "Collect the dataset first."
    subprocess.run([sys.executable, str(ROOT / "research/run_experiment.py"),
                    "--epochs", str(EPOCHS), "--seed", str(SEED), "--publish-report"], cwd=ROOT, check=True)

pointer = ROOT / "research/results/latest.json"
assert pointer.exists(), "No report exists yet. Set RUN_NEW_EXPERIMENT=True after collecting the data."
REPORT = ROOT / json.loads(pointer.read_text())["report"]
metrics = json.loads((REPORT / "metrics.json").read_text())
config = json.loads((REPORT / "config.json").read_text())
collection = json.loads((ROOT / "research/collection_status.json").read_text())
print("Report:", REPORT.relative_to(ROOT))
print("Run:", metrics["run_id"], "| seed:", config["seed"], "| device:", config["device"])
print("Manifest fingerprint:", config["manifest_sha256"])
print("Recorded code state:", config["git_commit"], "| dirty:", config["git_worktree_dirty"])
print("Software:", json.dumps(config["software"], indent=2))''')
    md('''## 2. Dataset evidence

The clips are approximately 30 seconds, with 125 selected per broad genre family.
They are research-mirror WAV conversions of originally compressed excerpts, not
verified lossless masters. Exact dates and labels are missing. The snapshot is
historical and not a current chart collection.

The full collection metadata and any rights limitations are in
`research/collection_status.json`. Public availability is not a blanket grant of
redistribution or training rights.
''')
    code('''print("Distinct recordings:", collection["unique_audio_hashes"])
print("Artist credits:", collection["unique_artist_credits"])
print("Splits used:", config["split_counts"])
print("Metadata coverage:", json.dumps(collection["field_coverage"], indent=2))
display(Image(filename=str(REPORT / "figures/01_dataset.png")))''')
    md('''## 3. Methods and controls

**Handcrafted baseline:** 232 audio-derived features describing log-mel spectra,
MFCCs, chroma, spectral statistics, and rhythmic periodicity. Standardization is
fitted on the training set only. Vectors are normalized and compared with cosine similarity.

**Waveform CNN:** four 1-D convolution blocks with group normalization and GELU,
global temporal mean pooling, a 128-dimensional encoder representation, and a
64-dimensional contrastive projection head. It is trained from scratch.

**Contrastive task:** two independently cropped/augmented views of one training
recording form a positive pair; other recordings in the batch form negatives.
NT-Xent encourages agreement between positive pairs. Genre labels are not used
in this training objective. Independent crops can contain different song sections,
and different songs can be false negatives; these are limitations of this simple pilot.

**Controls:** one seeded random ranking and an untrained CNN of the same architecture.
The CNN checkpoint is selected using validation weak-genre mAP@10. Test scores
are computed after that selection, not used to choose a checkpoint.

All models use audio only. The diagnostic linear probes use training genre labels;
they are separate supervised evaluations, not the contrastive training objective.
''')
    code('''from contrastive import AudioEncoder
model_description = AudioEncoder()
print(model_description)
print("Trainable parameters:", sum(p.numel() for p in model_description.parameters()))
print("Training crop seconds:", config["training_crop_seconds"])
print("Epochs:", config["epochs"], "| chosen epoch:", metrics["best_epoch"])
print("Feature dimensions:", config["feature_dimensions"])
display(Image(filename=str(REPORT / "figures/02_learning.png")))''')
    md('''## 4. Evaluation protocol and measured results

The retrieval gallery is the **training partition only**. Validation and test
queries come from their respective held-out partitions. A relevant candidate has
the same broad, noisy source-derived genre family as the query.

- **Precision@10:** fraction of the first ten results with that weak genre label.
- **mAP@10:** average precision across queries, normalized by `min(relevant gallery items, 10)`.
- **95% intervals:** artist-credit/duplicate-group bootstrap intervals for Precision@10.
- **Linear probe macro F1:** an additional genre-classification diagnostic.

These are weak-label proxies, not listener ratings, song identification accuracy,
or probabilities that a DJ transition will work.
''')
    code('''table = ["| Model | Validation mAP@10 | Test P@10 | Test mAP@10 | Test linear-probe macro F1 |",
         "|---|---:|---:|---:|---:|"]
for name, result in metrics["models"].items():
    probe = result.get("test_linear_probe", {}).get("macro_f1")
    probe_text = f"{probe:.3f}" if probe is not None else "—"
    table.append(f"| {name} | {result['validation']['map_at_10']:.3f} | {result['test']['precision_at_10']:.3f} | {result['test']['map_at_10']:.3f} | {probe_text} |")
display(Markdown("\\n".join(table)))
display(Image(filename=str(REPORT / "figures/03_model_comparison.png")))''')
    md('''## 5. Visual diagnostics

PCA is fitted on training vectors and then applied to all recordings. A visually
separated cluster does not establish recommendation quality. Confusion matrices
show where the separately fitted supervised linear probes confuse weak genres.
''')
    code('''display(Image(filename=str(REPORT / "figures/04_embeddings.png")))
display(Image(filename=str(REPORT / "figures/05_confusion.png")))''')
    md('''## 6. Run recommendations yourself

This section queries local saved vectors without the web interface. It excludes
the selected recording and exact audio duplicates; `exclude_artist=True` also
removes the same artist-credit/duplicate group. Interactive results use the full
local library, unlike the training-only gallery used for quantitative evaluation.

If the checkpoint/index is not on this computer, run a new experiment first.
The public report remains readable without the private local weights/audio.
''')
    code('''from query import query
local_pointer = ROOT / "research/runs/latest.json"
if local_pointer.exists() and (DATA / "pilot.jsonl").exists():
    for method in ("baseline", "cnn"):
        result = query(song="Summer", artist="Calvin Harris", model=method, exclude_artist=True)
        print("\\n", method.upper(), "—", result["query"])
        for rank, match in enumerate(result["matches"], 1):
            print(f"{rank}. {match['artist']} — {match['title']} | cosine {match['cosine_similarity']:.3f}")
else:
    print("Saved report loaded. Collect data and run an experiment to enable live queries.")''')
    md('''### Optional local playback and your own audio file

Set `PLAY_AUDIO=True` to listen locally. Playback is off in the saved public
notebook so it does not embed copyrighted recordings in GitHub outputs. Clear
playback outputs before sharing the notebook.

For a local WAV/FLAC file, set `YOUR_AUDIO_PATH` below. The first 30 seconds are
analyzed; the CNN requires at least the configured crop duration. Cosine scores
are relative distances, not calibrated confidence.
''')
    code('''PLAY_AUDIO = False
YOUR_AUDIO_PATH = None  # Example: ROOT / "my_song.wav"
if YOUR_AUDIO_PATH is not None:
    print(json.dumps(query(audio=Path(YOUR_AUDIO_PATH), model="cnn"), indent=2))
if PLAY_AUDIO and (DATA / "pilot.jsonl").exists():
    from audio_ml import dataset_rows
    lookup = {row["id"]: row for row in dataset_rows(DATA)}
    result = query(song="Summer", artist="Calvin Harris", model="cnn", exclude_artist=True)
    for track_id in [result["query"]["id"], *[m["id"] for m in result["matches"][:3]]]:
        row = lookup[track_id]
        print(row["artist"], "—", row["title"])
        display(Audio(filename=row["resolved_audio_path"]))
else:
    print("Audio embedding disabled; original recordings remain local.")''')
    md('''## 7. Tests, presentation notes, and remaining work

The test record below belongs to this run. It covers preprocessing, integrity,
split separation, train-only scaling, retrieval denominators, self-exclusion,
contrastive pairing, gradients, and checkpoint round-tripping.

`listening_review.json` contains suggestions for eight held-out queries with
**empty human ratings**. Do not claim that a listening study has happened.

After inspecting this exploratory test report, do not repeatedly tune against
these same test results. Plan a new held-out/listening evaluation for future changes.
''')
    code('''print((REPORT / "tests.txt").read_text())
display(Markdown((REPORT / "presentation_notes.md").read_text()))
print("Human-rated queries:", sum(r["listener_rating"] is not None for r in json.loads((REPORT / "listening_review.json").read_text())))
print("Archived runs:")
for folder in sorted((ROOT / "research/results").glob("*/metrics.json")):
    run_metrics = json.loads(folder.read_text())
    print(run_metrics["run_id"], "chosen epoch", run_metrics["best_epoch"])''')
    md('''## References and attribution

- [Music4All creators](https://sites.google.com/view/contact4music4all): original dataset.
- [Public audio research mirror](https://huggingface.co/datasets/nicolaus625/cmi/tree/main/music4all): pinned in the collector.
- [CLMR](https://github.com/Spijkervet/CLMR): raw-waveform contrastive-learning reference. This project's small CNN is an independent pilot, not a reproduction of CLMR's reported results.
- [SimCLR](https://arxiv.org/abs/2002.05709): paired-view contrastive objective and projection-head motivation.
- [librosa MFCC documentation](https://librosa.org/doc/0.11.0/generated/librosa.feature.mfcc.html): baseline feature reference.

Remaining evidence: a second training seed, a pretrained encoder baseline,
better collaboration/near-duplicate auditing, and blind human listening judgments.
''')
    notebook.cells = cells
    notebook.metadata = {"kernelspec": {"display_name": "DJ Setlist Studio (.venv)", "language": "python", "name": "dj-setlist-studio"},
                         "language_info": {"name": "python", "version": "3.13"}}
    destination = ROOT / "LAB_NOTEBOOK.ipynb"
    nbf.write(notebook, destination)
    print(destination)


if __name__ == "__main__":
    build()
