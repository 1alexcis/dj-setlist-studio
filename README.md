# DJ Setlist Studio

## Data science workspace — start here

**Live browser demo:** double-click **Start Sound Lab.command** or run
`bash scripts/start_live_demo.sh`. Open <http://127.0.0.1:8879> to search real
songs, play clips, upload local audio, and compare the saved model variants.
See [the live demo guide](docs/live-demo/README.md). This runs entirely locally.

**For the presentation:** start with [the presenter guide](presentation/README.md)
and [PRESENTATION_DEMO.ipynb](PRESENTATION_DEMO.ipynb). The kit includes editable
slides, speaker notes, a working offline demo, evidence links, and likely Q&A.
Run `.venv/bin/python research/presentation_check.py` to verify local readiness.

Open **[LAB_NOTEBOOK.ipynb](LAB_NOTEBOOK.ipynb)** in VS Code for the research
question, methods, saved metrics, figures, test records, live audio-similarity
queries, and presentation notes. The backend runs independently of the web UI.

**Broader model comparison:** notebook section 13 compares official MERT, CLMR,
PANNs and our existing models, including training-only grouped CV and a separate
222-song fresh audit. See [research and rationale](research/BENCHMARK_RESEARCH.md),
[reproduction commands](research/BROAD_BENCHMARK.md), and the
[presentation addendum](presentation/model-comparison/README.md).

```sh
bash scripts/setup_research.sh
# If the dataset is not already on this computer:
python3 research/collect_music4all.py --snapshot research/manifests/pilot_snapshot.json
# Train/evaluate and archive a new experiment:
.venv/bin/python research/run_experiment.py --epochs 30 --publish-report
# Get recommendations from the saved local model:
.venv/bin/python research/query.py --song "Summer" --artist "Calvin Harris" --model cnn --exclude-artist
```

Choose **DJ Setlist Studio (.venv)** as the notebook kernel and click **Run All**
to inspect the existing report. Change `RUN_NEW_EXPERIMENT` to `True` to retrain.
The tested local setup uses Python 3.13; pinned dependencies require Python 3.12+.
See [the backend guide](research/RUNNING.md) for commands and output locations.

Each experiment compares handcrafted audio features, an untrained waveform CNN,
a contrastively trained waveform CNN, and random rankings. Labels are weak genre
proxies, not human similarity judgments. Downloaded audio, caches, and model
weights remain local; shareable metrics and figures are in `research/results/`.

The follow-up backend adds three-seed CNN comparisons, feature ablations and fusion,
cross-section song identification, and independent tempo/tonal/beat-window analysis
for all 1,000 songs. Notebook sections 8–10 keep these development scores separate
from the original test results and provide a blind listening exercise ready for
real ratings. Search songs and export local 8-bar beat-counted windows with
`research/catalog.py`; use `research/query.py --model hybrid` for the selected
development representation. See the running guide for exact commands and limits.

DJ Setlist Studio is a local-first webapp for planning EDM DJ sets from a natural-language brief, DJ style references, harmonic-mixing constraints, BPM ramps, phrase-ready transitions, open catalog discovery, and DJ-library-friendly exports.

## Quick Start

```bash
npm install
npm run dev
```

Open http://localhost:5173.

For a walkthrough of what the current prototype demonstrates, see
[the mentor demo guide](docs/mentor-demo.md). The default catalog and waveform
illustrations are synthetic; this is not yet a trained audio-similarity model.

## Audio Similarity Research

The new project direction is **Music Similarity Through Audio Representation
Learning**: waveform-based CNN embeddings, contrastive training, and evaluation
against traditional audio-feature retrieval. The current setlist app remains
available while this Python research track is developed.

- [Milestones and evaluation plan](docs/audio-similarity-roadmap.md)
- [Real-song collection and audio preparation](research/README.md)

The research collector joins Music4All metadata and downloads a balanced pilot of
short real-song excerpts across pop, electronic, country, hip-hop, rock, R&B/soul,
jazz, and metal. It validates audio integrity, keeps artist/duplicate groups within
one partition, and prepares training-only augmented views. FMA preparation remains
available as an optional baseline. Neither collection step trains a neural network.

The current collection's actual counts and metadata gaps are recorded in
`research/data/music4all/report.json`. A local searchable listening browser can
be opened separately from the sample setlist planner; see the research README.

## Sources and Export

The app can search free/non-SoundCloud sources from the Sources rail:

- Audius, Internet Archive, and ccMixter work without credentials.
- Jamendo search needs a developer client ID. Set `JAMENDO_CLIENT_ID` in `.env`.
- SoundCloud export is still available on the API server, but it is no longer the default workflow.

Setlists can be exported as CSV, M3U, or JSON so they can move into DJ-library workflows without requiring a streaming-platform playlist.

## SoundCloud Export

Create a SoundCloud developer app and set:

```bash
cp .env.example .env
```

Then fill in `SOUNDCLOUD_CLIENT_ID`, `SOUNDCLOUD_CLIENT_SECRET`, and the redirect URI registered with SoundCloud. The app uses OAuth 2.1 with PKCE, stores the token only in the local dev server process, and calls SoundCloud to create a playlist from tracks that have SoundCloud IDs.

The demo catalog includes placeholder SoundCloud IDs for UI testing. Real export requires replacing demo tracks with authenticated SoundCloud search results or imported library metadata.

## Core Algorithm

The planner combines:

- Prompt parsing for genre, duration, crowd, speed, key policy, DJ references, and energy arc.
- Track feature scoring across BPM, Camelot key, energy, density, vocal level, groove, intro/outro bars, popularity, and waveform shape.
- A pairwise logistic transition model trained from reference DJ-style sequences with random negative transitions.
- Beam search over whole-set candidates to optimize duration, harmonic compatibility, energy arc, style similarity, genre movement, and transition readiness.

See [docs/research.md](docs/research.md) for the research notes behind the model.
See [docs/non-soundcloud-source-strategy.md](docs/non-soundcloud-source-strategy.md) for the research notes on free/non-SoundCloud catalog, promo, and setlist sources.
