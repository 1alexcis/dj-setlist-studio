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
    print(run_metrics["run_id"], "chosen epoch", run_metrics.get("best_epoch", "development study"))''')
    md('''## 8. Development experiments: repeated seeds and feature ablations

The original test table above is archived. Follow-up work uses **only 800 training
and 105 validation songs**. The original 95 test recordings are excluded from the
new experiment and its search index. Validation selects representations and fusion
weights; these development scores are not an independent new test result.

We repeat the same 30-epoch CNN experiment with seeds 7 and 2026, retaining seed 42
as the reference. We also compare timbre, harmony, rhythm, equal feature-block
weighting, train-fitted PCA whitening, and three fixed feature/CNN fusion weights.
A supervised LDA projection uses training weak-genre labels and is reported as a
separate control; it cannot win audio-only representation selection.

The second diagnostic asks whether the first five seconds of a validation song
can retrieve its final five seconds among 105 songs. These sections do not overlap.
Relevance is song identity, so it needs no genre annotations. Strong performance
on this task does not imply that different-song recommendations sound alike.
''')
    code('''development_pointer = ROOT / "research/results/development_latest.json"
if development_pointer.exists():
    DEVELOPMENT = ROOT / json.loads(development_pointer.read_text())["report"]
    development = json.loads((DEVELOPMENT / "metrics.json").read_text())
    print("Selected representation:", development["selected"])
    print("Test evaluated:", development["protocol"]["test_evaluated"])
    table = ["| Representation | Development P@10 | Development mAP@10 | Cross-section Recall@1 |",
             "|---|---:|---:|---:|"]
    for name, score in development["validation_retrieval"].items():
        identity = development["identification"][name]["recall_at_1"]
        table.append(f"| {name} | {score['precision_at_10']:.3f} | {score['map_at_10']:.3f} | {identity:.3f} |")
    display(Markdown("\\n".join(table)))
    for filename in ("06_development_ablations.png", "07_seed_stability.png", "08_cross_section_matching.png"):
        display(Image(filename=str(DEVELOPMENT / "figures" / filename)))
    display(Markdown((DEVELOPMENT / "presentation_notes.md").read_text()))
else:
    print("Run research/develop_similarity.py to create the development study.")''')
    md('''## 9. Musical descriptors and real excerpt windows

The new catalog provides independent audio-derived tempo, beat times, pitch-class
energy, tonal-profile estimates, and spectral brightness. These are descriptive
diagnostics, not instrument detection or calibrated confidence. They are not fed
into the CNN. Tempo can be half/double; tonal estimates can change by song section.

An eight-bar export uses 32 detected beat intervals and assumes 4/4. It does not
identify a verified downbeat or phrase. If a requested window does not fit, export
refuses rather than inventing missing audio. FLAC export preserves the selected
16-bit research WAV samples; it cannot recover the original lossless master.
''')
    code('''descriptor_pointer = ROOT / "research/results/descriptors_latest.json"
if descriptor_pointer.exists():
    DESCRIPTORS = ROOT / json.loads(descriptor_pointer.read_text())["report"]
    excerpt_summary = json.loads((DESCRIPTORS / "summary.json").read_text())
    print("Analyzed recordings:", excerpt_summary["tracks"])
    print("8-bar windows (4/4 assumed):", excerpt_summary["eight_bar_windows"])
    print("16-bar windows (4/4 assumed):", excerpt_summary["sixteen_bar_windows"])
    print("Source consistency, NOT verified accuracy:", json.dumps(excerpt_summary["source_consistency"], indent=2))
    display(Image(filename=str(DESCRIPTORS / "figures/09_excerpt_descriptors.png")))
if (DATA / "descriptor_catalog.jsonl").exists() and (ROOT / "research/runs/development_latest.json").exists():
    from catalog import explain_matches
    result = explain_matches(query(song="7 rings", artist="Ariana Grande", model="hybrid", exclude_artist=True))
    print("\\nLive development query:", result["selected_representation"])
    print(json.dumps({"query_analysis": result["query_excerpt_analysis"], "matches": result["matches"][:3],
                      "limitations": result["explanation_note"]}, indent=2))''')
    md('''## 10. Blind listening evaluation — ready for your ratings

This is the remaining evidence only a listener can supply. The local study has
randomized A/B lists, two recommendations per model, a shared training-only
gallery, and queries sampled across all eight genres from validation. Model
identities are hidden in the listening view. A separate local answer key must not
be shown to participants. Familiarity with a song is possible; model order is blind.

Rate each list from **1 (very different) to 5 (very similar)** to the query, and
choose A, B, tie, or unsure. Consider rhythm, sound/instruments, energy, and harmony.
Fill `listener_id`, `a_similarity`, `b_similarity`, and `preference` in the study's
`ratings.csv`. Use a nickname; no identifying details are needed. You can leave
tasks unfilled. One row per listener/task; copy a row with a new listener nickname
for additional listeners.

Set `PLAY_LISTENING=True` below and choose a task to listen locally. **Clear audio
outputs before sharing the notebook.** No audio is embedded in the saved notebook.
The scorer rejects invalid, partial, and duplicate votes. It averages listeners
within each query and bootstraps query artist groups for an exploratory interval.
Blank ratings produce no human result.
''')
    code('''PLAY_LISTENING = False
LISTENING_TASK = "Q01"
study_pointer = ROOT / "research/data/listening_reviews/latest.json"
if study_pointer.exists():
    import csv
    from listening_study import show_task, score_ratings
    STUDY = ROOT / json.loads(study_pointer.read_text())["study"]
    study = json.loads((STUDY / "tasks.json").read_text())
    print("Study:", STUDY.relative_to(ROOT), "| Tasks:", len(study["tasks"]))
    print("Fill ratings here:", (STUDY / "ratings.csv").relative_to(ROOT))
    show_task(STUDY, LISTENING_TASK, play=PLAY_LISTENING)
    with (STUDY / "ratings.csv").open(newline="") as stream:
        listening_result = score_ratings(study, json.loads((STUDY / "answer_key.json").read_text()), list(csv.DictReader(stream)))
    print(json.dumps(listening_result, indent=2))
else:
    print("After the development run, execute research/listening_study.py --create.")''')
    md('''## 11. Frozen external pretrained reference

PANNs Cnn6 is a separate transfer-learning reference. Its encoder was trained
externally with AudioSet sound-event labels and stays frozen here. It is not our
self-supervised model. The benchmark uses the same 800-song training gallery and
105 validation queries, with the same three five-second crop positions. It uses
the reference log-mel frontend at 32 kHz after resampling our 16 kHz cache, which
does not restore lost high-frequency information. No source metadata enters it.

The fixed configuration is not fine-tuned or selected on this pilot. Pretraining
overlap with our songs is unknown. These development results do not establish an
independent test result or isolate the effect of a training objective. The earlier
selected hybrid and blind listening study remain unchanged.

References: [PANNs paper](https://arxiv.org/abs/1912.10211),
[official checkpoint](https://zenodo.org/records/3987831), and
`research/pretrained_reference.json` with pinned reference code and SHA-256 hashes.
''')
    code('''pretrained_pointer = ROOT / "research/results/pretrained_latest.json"
if pretrained_pointer.exists():
    PRETRAINED = ROOT / json.loads(pretrained_pointer.read_text())["report"]
    pretrained_metrics = json.loads((PRETRAINED / "metrics.json").read_text())
    pretrained_config = json.loads((PRETRAINED / "config.json").read_text())
    print("Frozen external reference:", pretrained_config["model"])
    print("Test evaluated:", pretrained_config["test_evaluated"])
    print("Validation:", json.dumps(pretrained_metrics["validation"], indent=2))
    print("Cross-section Recall@1:", pretrained_metrics["identification"]["recall_at_1"])
    print("Limitations:", json.dumps(pretrained_metrics["limitations"], indent=2))
    display(Image(filename=str(PRETRAINED / "figures/10_pretrained_reference.png")))
else:
    print("Optional benchmark: install requirements-pretrained.txt, then run research/benchmark_pretrained.py --download.")''')
    md('''## 12. Model improvements and live browser demo

The next experiment tests a longer temporal receptive field, mean/std pooling,
and optional teacher supervision. The original waveform frontend has a local
receptive field of about 0.30 seconds. Four residual dilated layers extend it to
about 4.14 seconds before pooling. One student uses only the contrastive objective.
The other also aligns with a train-centered frozen PANNs embedding, using
`NT-Xent + 3 × cosine distillation loss`. That student inherits external teacher
supervision and is not purely self-supervised.

The fixed eight-candidate comparison also tests train-only centering/PCA and
fixed-weight fusion of pretrained and handcrafted representations. All fitting
uses 800 training songs. The 105 validation songs select checkpoints and the
served model. Original test songs remain excluded. These are exploratory,
selection-biased development measurements and require independent follow-up.

The browser demo uses real local song files and cached model vectors. Launch
**Start Sound Lab.command** at the repository root, or run
`bash scripts/start_live_demo.sh`. It supports library search, audio playback,
local file input, artist exclusion, and seven model choices. Its full 905-song
search index differs from the 800-song gallery used in the reports.
''')
    code('''improvement_pointer = ROOT / "research/results/improvement_latest.json"
if improvement_pointer.exists():
    IMPROVEMENTS = ROOT / json.loads(improvement_pointer.read_text())["report"]
    improvements = json.loads((IMPROVEMENTS / "metrics.json").read_text())
    improvement_config = json.loads((IMPROVEMENTS / "config.json").read_text())
    print("Selected demo model:", improvements["selected"])
    print("Original test evaluated:", improvement_config["test_evaluated"])
    lines = ["| Model | Development P@10 | Development mAP@10 |", "|---|---:|---:|"]
    for name, score in improvements["validation"].items():
        lines.append(f"| {name} | {score['precision_at_10']:.3f} | {score['map_at_10']:.3f} |")
    display(Markdown("\\n".join(lines)))
    for filename in ("11_model_improvements.png", "12_context_training.png"):
        display(Image(filename=str(IMPROVEMENTS / "figures" / filename)))
    display(Markdown((IMPROVEMENTS / "presentation_notes.md").read_text()))
    print("Live demo: http://127.0.0.1:8879 (start the local launcher first)")
else:
    print("Run research/improve_models.py to reproduce the additional development experiment.")''')
    md('''## 13. Broader model comparison and fresh-song audit

This follow-up compares official frozen MERT, CLMR and PANNs checkpoints,
train-only centering/regularized PCA, fixed blends and two genre-supervised
distance models. Training-only three-fold artist-group CV freezes the choices.
Only then does a separate command evaluate 222 newly collected excerpts against
the original 800-song gallery. The original 95-song test is not reopened.

Country has 12 eligible new songs; the other seven families have 30 each.
Macro-genre mAP@10 gives each genre equal weight. Genre overlap is a proxy, not
listener preference. External pretrained recording overlap remains unknown.
The previous 105 validation songs are descriptive only. Any audit-based promotion
consumes this fresh set; it cannot support another round of tuning.

Primary research sources and alternatives are recorded in
`research/BENCHMARK_RESEARCH.md`. Commands are in `research/BROAD_BENCHMARK.md`.
Reading this cell only displays saved results and never reruns model selection.
''')
    code('''broad_pointer = ROOT / "research/results/broad_latest.json"
if broad_pointer.exists():
    BROAD = ROOT / json.loads(broad_pointer.read_text())["report"]
    broad = json.loads((BROAD / "metrics.json").read_text())
    broad_selection = json.loads((BROAD / "selection.json").read_text())
    print("Training-CV configurations:", len(broad_selection["cross_validation"]))
    print("Frozen audio candidate:", broad["selected"]["unsupervised"])
    print("Frozen supervised control:", broad["selected"]["supervised"])
    print("Original test reopened: False")
    display(Markdown((BROAD / "presentation_notes.md").read_text()))
    for filename in ("13_fresh_model_comparison.png", "14_genre_breakdown.png", "15_training_cv_grid.png"):
        display(Image(filename=str(BROAD / "figures" / filename)))
    latency_path = BROAD / "latency.json"
    if latency_path.exists():
        latency = json.loads(latency_path.read_text())
        print("Warm CPU seconds per excerpt (three-song sample):")
        for name, timing in latency["models"].items():
            print(f"  {name}: {timing['median_seconds']:.3f}")
        print(latency["note"])
else:
    print("No completed broader comparison yet. See research/BROAD_BENCHMARK.md.")''')
    md('''## Session verification

This test record includes the additional representation, beat-window, and listening
scorer checks. Synthetic ratings exist only in tests and never enter the study.
''')
    code('''session_tests = ROOT / "research/results/session_tests.txt"
if session_tests.exists():
    print(session_tests.read_text())''')
    md('''## References and attribution

- [Music4All creators](https://sites.google.com/view/contact4music4all): original dataset.
- [Public audio research mirror](https://huggingface.co/datasets/nicolaus625/cmi/tree/main/music4all): pinned in the collector.
- [CLMR](https://github.com/Spijkervet/CLMR): raw-waveform contrastive-learning reference. This project's small CNN is an independent pilot, not a reproduction of CLMR's reported results.
- [SimCLR](https://arxiv.org/abs/2002.05709): paired-view contrastive objective and projection-head motivation.
- [librosa MFCC documentation](https://librosa.org/doc/0.11.0/generated/librosa.feature.mfcc.html): baseline feature reference.

Remaining evidence: better collaboration/near-duplicate auditing, an independent
future evaluation cohort, and actual blind human listening judgments.
''')
    notebook.cells = cells
    notebook.metadata = {"kernelspec": {"display_name": "DJ Setlist Studio (.venv)", "language": "python", "name": "dj-setlist-studio"},
                         "language_info": {"name": "python", "version": "3.13"}}
    destination = ROOT / "LAB_NOTEBOOK.ipynb"
    nbf.write(notebook, destination)
    print(destination)


if __name__ == "__main__":
    build()
