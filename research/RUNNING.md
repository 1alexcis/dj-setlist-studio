# Run the data-science project

## Fast path on the project computer

The 1,000-song pilot is already downloaded under `research/data/music4all`.
Open the project folder in VS Code, then open `LAB_NOTEBOOK.ipynb` at the root.
Select **DJ Setlist Studio (.venv)** and click **Run All**. If the kernel is missing,
run `bash scripts/setup_research.sh` from the project terminal first.

Run All loads the archived results and runs example queries using the saved local
index. It does not retrain by default. Set `RUN_NEW_EXPERIMENT = True` in the
configuration cell if you want to train again. CPU is supported; the runner picks
CUDA or Apple MPS when available. Timings depend on the computer.

## New computer

Clone <https://github.com/1alexcis/dj-setlist-studio>, install Python 3.12+,
and install ffmpeg (`brew install ffmpeg` on a Mac with Homebrew). From the
repository directory:

```sh
bash scripts/setup_research.sh
python3 research/collect_music4all.py --snapshot research/manifests/pilot_snapshot.json
.venv/bin/python research/run_experiment.py --epochs 30 --publish-report
```

The frozen snapshot records the exact 1,000 IDs, audio hashes, source revisions,
and partitions used in this pilot. It avoids silently comparing different cohorts.
The data source is a public third-party research mirror with unresolved use-rights
limitations; see `research/README.md`. The raw audio is about 1.4 GB; the working
waveform cache is about 1.9 GB. Allow extra space for Python packages and runs.

## Query the backend without a website

```sh
.venv/bin/python research/query.py --song "Summer" --artist "Calvin Harris" --model baseline --exclude-artist
.venv/bin/python research/query.py --song "Summer" --artist "Calvin Harris" --model cnn --exclude-artist
.venv/bin/python research/query.py --audio /absolute/path/to/song.wav --model cnn
```

The audio-file query uses up to the first 30 seconds. The CNN requires at least
five seconds in the default experiment. Cosine scores are not confidence values.
When a title is ambiguous, add `--artist` or use the printed Music4All ID.

## Experiments and presentation materials

- `LAB_NOTEBOOK.ipynb`: executable central lab record with saved outputs.
- `research/runs/<UTC timestamp>_seed<N>/`: local configuration, code hashes,
  tests, training history, checkpoint, retrieval vectors, metrics, and plots.
- `research/results/<run ID>/`: shareable copies of metrics, figures, tests,
  presentation notes, and an unfilled listening-review record. No audio/weights.
- `research/results/latest.json`: points the notebook to the latest public report.
- `research/runs/latest.json`: points live queries to the local model/index.

Every new run gets a separate directory. Existing runs are not overwritten.
Run IDs use UTC, which can differ from the local calendar date.

The main metrics use held-out queries against the **training gallery only**.
Interactive listening uses the whole local library and therefore has a different
candidate pool. Do not compare those results as if the protocols were identical.
The report states when the test split was consumed; repeated test-driven tuning
would require a new holdout or listening evaluation.

## Verification

```sh
.venv/bin/python -m unittest discover -s research -p 'test_*.py' -v
.venv/bin/python research/execute_lab.py
```

The second command executes every code cell and saves the populated notebook.
It writes the kernel definition inside `.venv`, not into your global Python.
Local sockets are required for the Jupyter kernel.

Audio playback is disabled in committed notebook outputs. Enable `PLAY_AUDIO`
locally to listen; clear those outputs before sharing. No listening-study ratings
have been invented or filled automatically.

## Development models and musical analysis

For the later contextual CNN, teacher-student, and train-fitted embedding
experiments, run `.venv/bin/python research/improve_models.py --epochs 30` after
the earlier development and pretrained benchmarks. It preserves those runs and
the archived test, writing separate `improvement_latest.json` pointers. Query the
new results with `--model improved`, `--model context_scratch`, or
`--model context_distilled` (up to 12 results). Notebook section 12 records the
experiment and its limitations. The student teacher uses external supervised
pretraining, while the contextual contrastive-only encoder does not use genre
labels in its training objective.

The local browser app launches with `bash scripts/start_live_demo.sh`; see
`docs/live-demo/README.md` for usage and verification. It serves saved vectors
for library queries and actual model inference for file inputs. It does not
perform training during the demo.

The archived test results remain unchanged. The follow-up experiment adds two
30-epoch CNN training seeds, feature ablations, PCA whitening, a supervised genre
control, feature/CNN fusion, and cross-section song matching. It uses the 800
training songs and 105 validation songs only; it does not reopen the original test.
Selection scores are development measurements, not unbiased new test scores.
It creates its own run/report pointers without replacing the original experiment.

```sh
.venv/bin/python research/develop_similarity.py --device cpu
.venv/bin/python research/musical_analysis.py --workers 2
.venv/bin/python research/query.py --song "7 rings" --artist "Ariana Grande" --model hybrid --exclude-artist --explain
```

`hybrid` loads whichever audio-only representation wins the development comparison,
which may be a fusion, feature model, or CNN. The supervised genre control is
ineligible. This index contains 905 training/development songs; original test songs
are excluded. The same model accepts `--audio /path/to/song.wav`. `--explain`
adds independent estimated tempo, tonal overlap, and spectral brightness comparisons
for library-song queries; these are descriptive, not a causal explanation of the model.

Search actual songs, inspect metadata versus excerpt estimates, and export a local
beat-counted segment using an ID returned by search:

```sh
.venv/bin/python research/catalog.py search --text "Calvin Harris"
.venv/bin/python research/catalog.py search --genre country --year-from 1990 --year-to 2010 --limit 10
.venv/bin/python research/catalog.py inspect MUSIC4ALL_ID
.venv/bin/python research/catalog.py segment MUSIC4ALL_ID --bars 8
```

Segment export defaults to the ignored local `research/data/music4all/segments/`
folder and includes a provenance JSON sidecar. It counts detected beat intervals,
assumes 4/4, and has no verified downbeat/phrase annotation. It refuses insufficient
windows and existing output files. FLAC does not reconstruct the original lossless
master from these compressed-source excerpts. Key-profile correlation is not a
probability; source BPM/key agreement is not accuracy against ground truth.

## Real listening ratings

After development training, create a blinded comparison:

```sh
.venv/bin/python research/listening_study.py --create
```

The local study is stored under `research/data/listening_reviews/`. Its latest
pointer identifies the folder. Notebook section 10 plays one task at a time with
model identities hidden; set `PLAY_LISTENING=True` and select `LISTENING_TASK`.
Fill its `ratings.csv` using the instructions in the notebook. Keep `answer_key.json`
hidden from participants. Blank ratings remain unmeasured. To score:

```sh
.venv/bin/python research/listening_study.py --score research/data/listening_reviews/STUDY_ID
```

Only real, valid ratings count. Multiple listeners may add rows with distinct
nicknames. The scorer rejects duplicate listener/task votes and incomplete ratings,
and reports a paired rating difference with an artist-group bootstrap interval when
at least two groups are rated. The same task should be rated only once by one
listener. No model, audio, answer key, or raw listener record is uploaded.

## Optional Colab

The notebook is a standard Jupyter file, so it can be opened in Colab. The tested
route is VS Code on the existing computer. A fresh Colab session also needs the
repository, a compatible Python 3.12+ runtime, dependencies, the frozen dataset,
and a new training run; local checkpoints do not appear automatically in Colab.
This cloud route has not yet been executed end-to-end.

## Presentation and external reference

Open `PRESENTATION_DEMO.ipynb` for a short, executed live demo without training or
network calls on this computer. The slides, extracted speaker notes, ten-minute
talk route, five-minute alternative, and Q&A are under `presentation/`.

```sh
.venv/bin/python research/presentation_check.py
.venv/bin/python research/execute_lab.py --notebook PRESENTATION_DEMO.ipynb
```

The full check can also reverify all audio with `--verify-audio`. It does not
replace testing your actual speakers/projector and rehearsing the talk.

A fixed frozen PANNs Cnn6 reference is also available. It uses external supervised
AudioSet pretraining, not the project's contrastive training. Code/checkpoint
sources and hashes are pinned in `pretrained_reference.json`; the official code,
license, checkpoint, and vectors stay in ignored local folders. To reproduce on
a new computer after collecting the dataset and running the main/development work:

```sh
.venv/bin/python -m pip install -r research/requirements-pretrained.txt
.venv/bin/python research/benchmark_pretrained.py --download
.venv/bin/python research/query.py --song "7 rings" --artist "Ariana Grande" --model pretrained --exclude-artist
```

This benchmark uses only the 800 training and 105 validation recordings, with
the same three five-second crop positions. It preserves the external frontend,
freezes all parameters, and does no fine-tuning or model/weight selection. The
external training corpus may overlap these recordings; this is unknown. Reports
live under their own `pretrained_latest.json` pointers. The selected hybrid and
blinded listening study remain unchanged.
