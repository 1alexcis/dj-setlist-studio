# Live audio demo

Open **http://127.0.0.1:8879** while the demo is running. This is a local app on
your Mac, backed by actual song excerpts and saved model weights.

## Start it yourself

Double-click **Start Sound Lab.command** in the project folder. Keep the terminal
window open. It opens the demo in your browser. If it is already running, the
launcher opens the existing demo instead of starting a second copy.

From the project terminal, the same command is:

```sh
bash scripts/start_live_demo.sh
```

Use `--port 8880` if another app occupies the default port. Stop the terminal's
server with **Ctrl+C** when you are finished. The usual dataset, research environment,
saved experiment files, and ffmpeg must be present on the computer. This project
computer already has them. Audio and weights are not distributed through GitHub.

## Use it in the presentation

1. Search a song or artist, or filter the library by its broad source genre.
2. Click a song. Play the query and a few of the recommendations.
3. Change the model selector to compare the selected model, new CNNs, earlier
   hybrid, pretrained reference, and handcrafted features. All use the same
   905-song demo library, excluding original test songs.
4. Leave **Explore other artists** checked to exclude the query's artist-credit
   group. Exact copies of the query recording are excluded regardless.
5. Try **Choose an audio file** with a local WAV, FLAC, MP3, M4A, or OGG file under
   25 MB. It analyzes up to 30 seconds and needs at least five seconds. Uploads
   remain temporary on this Mac during the demo session. The original upload is
   deleted after conversion; the playback clip is cleaned up on a normal Ctrl+C shutdown.

Only one player plays at a time. The waveform is an energy envelope measured
from the real clip. **Compare audio traits** shows independent estimated tempo
and tonal information. Those descriptions are not explanations of the model's
internal decisions. Artist filtering is unavailable for uploads whose artist
has not been identified. A byte-identical library file is excluded from its own
uploaded-file results.

## What the models actually do

- **Music model · fresh-song comparison:** the frozen audio representation chosen
  using three artist-group folds of the training set. Its comparison with the
  previous hybrid uses 222 new excerpts. It becomes the default only if it passes
  the predeclared fresh-score check. The report identifies the exact encoder,
  transform and blend; no genre label is supplied for a live audio query.
- **Selected development model:** the highest validation-mAP configuration from
  the fixed improvement experiment. Currently it blends train-centered frozen
  PANNs representations with handcrafted audio features at equal cosine weight.
- **Genre-trained distance model:** the separately selected LDA/NCA control. Its
  genre supervision is explicit; better genre retrieval is not evidence that
  listeners prefer its recommendations.
- **New contextual CNN:** a waveform CNN with longer temporal context and
  mean/std pooling, trained with the same contrastive objective.
- **Teacher-trained student:** the contextual CNN with an additional target
  from a frozen external encoder. It inherits external teacher supervision.
- **Earlier hybrid / pretrained reference / original CNN / audio features:**
  the prior methods, retained for comparison.

The new CNNs each use one seed. The earlier development experiment selected on
105 validation queries. The broader comparison instead freezes choices using
training-only grouped CV, then checks 222 new excerpts. Both quantitative protocols
use an 800-song training gallery. Live search has 905 candidates, so its lists and the metrics
are different protocols. Cosine scores are not confidence percentages. Broad,
noisy source genres and unknown external-pretraining overlap limit conclusions.
Real listener ratings remain pending.

## Verification

The running app is checked for search, all available model choices, artist exclusion,
real file inference, playback byte ranges, malformed uploads, and unknown paths.
The actual local results and timing are in `verification.json`. Recheck with:

```sh
.venv/bin/python research/check_live_demo.py
```

The full experiment, training curves, metrics, code hashes, and presentation
notes are in the lab notebook and the versioned improvement report under
`research/results/`. The existing 18-slide presentation is preserved. Its original
figures remain valid for the earlier experiments; use notebook sections 12–13 and
`presentation/model-comparison/` for the later results. Native-bandwidth uploads
are decoded at 24kHz for the music encoder; older model routes still analyze
their original 16kHz representation. Direct Python callers supplying only a 16kHz
waveform cannot restore discarded high frequencies.
