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

## Optional Colab

The notebook is a standard Jupyter file, so it can be opened in Colab. The tested
route is VS Code on the existing computer. A fresh Colab session also needs the
repository, a compatible Python 3.12+ runtime, dependencies, the frozen dataset,
and a new training run; local checkpoints do not appear automatically in Colab.
This cloud route has not yet been executed end-to-end.
