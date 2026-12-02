# Presentation kit

**Three-minute maximum, including demo:** use the [five-slide PowerPoint](lightning/output/ucla-three-minute-demo.pptx)
and [timed speaker card](lightning/output/three-minute-speaker-card.pdf). The plan
targets 2:25, including 45 seconds of demo, with 35 seconds of buffer. Four
technical backups are hidden from the slideshow. See [the short-talk kit](lightning/README.md).

**UCLA club talk:** use the [shorter PowerPoint](club/output/ucla-club-music-similarity.pptx)
and [matching speaker guide](club/output/ucla-club-speaker-guide.pdf). It has
10 main slides for about 7–8 minutes, plain-language analogies and four optional
technical backups. See [the club kit](club/README.md). The earlier cloud deck
remains unchanged.

**Current methodology talk:** use the new saved presentation from the Codex chat
and [its speaker guide](methodology/output/pdf/methodology-speaker-guide.pdf).
It has 15 main slides plus four backups, the latest fresh-song comparison, and
scripts in every slide's speaker notes. See [the methodology kit](methodology/README.md).

## Open these first

**New local browser option:** double-click **Start Sound Lab.command** at the
repository root, then use <http://127.0.0.1:8879>. It adds song search, playback,
audio uploads, and model comparisons by switching the selector.
See [the live demo guide](../docs/live-demo/README.md). The slide deck and short
notebook below preserve the earlier presentation checkpoint. New experiments
appear separately in lab-notebook sections 12–13. The broader model comparison
has a [presentation addendum](model-comparison/README.md) with fresh-song results
and three reusable charts; the earlier slide deck retains its original evidence.

1. **[music-similarity-presentation.pptx](output/music-similarity-presentation.pptx)**: editable offline slides with speaker notes.
   The saved live deck is also available in this chat. There are 14 main slides
   and four optional technical backup slides.
2. **PRESENTATION_DEMO.ipynb**, in the repository root: the short live demo.
   Open in VS Code, choose **DJ Setlist Studio (.venv)**, and click **Run All**.
3. **SPEAKER_NOTES.md**: the actual notes extracted from the slide export.
4. **LAB_NOTEBOOK.ipynb**, in the repository root: detailed methods, ten figures,
   measured results, tests, and the listening exercise.

The short notebook and its saved outputs work on the project computer without
internet access or retraining. Another computer also needs the local dataset and
model files, which are deliberately excluded from GitHub. The slides themselves
and saved notebook outputs remain readable without those files.

## Rehearse once before presenting

From the project terminal:

```sh
.venv/bin/python research/presentation_check.py
```

The recorded full check also reverified all 1,000 audio hashes. Add
`--verify-audio` to repeat that check. `preflight.json` records what passed.
This checks local prerequisites and notebook outputs, not the projector or speakers.

Open the slides and demo before the talk. Test a short audio clip with the actual
headphones/speakers and projector. In demo section 3, set `PLAY_AUDIO=True` to hear
the query and its recommendations. Run only that cell when it is time to listen.
Keep playback brief. If the live kernel has a problem, show the already executed
output and label it as the saved example. Clear audio outputs before sharing or
committing the notebook.

Do not start data downloads, training, or a full dependency installation during
the presentation. The old web planner at port 5173 uses a synthetic catalog and
is separate from this evaluated Python research backend.

## About ten minutes

| Slide | Point | Seconds |
|---:|---|---:|
| 1 | Question and project | 20 |
| 2 | Audio becomes an embedding | 35 |
| 3 | Real-song dataset and its limits | 40 |
| 4 | Train, validation, and original test | 40 |
| 5 | Two-view contrastive learning | 60 |
| 6 | Baselines and controls | 25 |
| 7 | Original test result | 55 |
| 8 | Three-seed stability | 35 |
| 9 | Development fusion result | 50 |
| 10 | Frozen external pretrained reference | 40 |
| 11 | Matching different sections of one song | 40 |
| 12 | Live demo and brief playback | 95 |
| 13 | Limitations and pending listening ratings | 40 |
| 14 | What the project establishes | 25 |
| | **Total** | **600** |

For five minutes, use slides **1, 3, 5, 7, 9, 10, 12, 13, 14**. Spend about 80
seconds on the demo and keep the other explanations short. Slides 15–18 support
questions about architecture, supervision, beat windows, and sources.

## Opening in plain language

“I wanted to find songs that sound related by learning from the audio itself.
I built a dataset of 1,000 real-song excerpts and trained a small neural network
using two clips from the same song as a pair. I compared it with simple audio
features and several controls. The neural network learned useful structure, but
simple features stayed competitive. Combining them improved our development
results. An external pretrained model gave a stronger genre-retrieval reference.”

## Answers to likely questions

**What is an embedding?** A fixed-length list of numbers generated from the
audio. Our encoder produces 128 numbers. The system ranks songs by cosine
similarity between those lists.

**How does it learn without manually labeled examples?** We know that two crops
come from the same recording. That supplies a positive pair. Other songs in the
batch supply negatives. This encourages within-recording consistency without
using genre labels in the contrastive loss.

**Are genre labels used anywhere?** Yes. The contrastive training objective has
no genre inputs, but validation genre scores select checkpoints and fusion weights.
The diagnostic linear probes and LDA control use training genre labels. The frozen
external model uses its own supervised AudioSet pretraining. These roles are separate.

**Did the CNN beat the baseline?** The scratch-trained CNN beat random ranking and
its untrained control on the original test. It did not beat handcrafted audio
features. The hybrid performed better on development data after selection.
Frozen PANNs scored higher on development genre retrieval, with external-pretraining
caveats. These are different statements and should stay separate.

**What does 33.4% mean?** On the 105 validation queries, about 3.34 of the first
ten hybrid results shared the query's broad source genre on average. It is not
33.4% overall accuracy or a listener-similarity score. The 70.5% result belongs
to the separate same-recording, different-section task.

**Why might the small CNN trail simpler features?** Limited training data, a small
architecture, noisy genre relevance, and a same-recording contrastive objective
are plausible explanations. We did not isolate their causal contributions.

**Could information leak between splits?** Artist credits and identical audio
hashes stay within one partition, and normalization fits training data only.
Collaborations and near duplicates are not fully resolved. External model
pretraining overlap with these recordings is unknown.

**Why not claim the hybrid improved the test result?** The original test was
already inspected. Later choices use development data and exclude original test
songs. Independent follow-up is needed for the selected hybrid.

**Do the songs sound similar to people?** Real listening ratings are still pending.
There are 16 randomized blind tasks ready to rate. A genre score cannot answer
this question by itself, and cross-genre suggestions can still share acoustic traits.

**Why use Music4All rather than FMA?** The user needed recognizable recordings
across popular genres. We used a historical Music4All research mirror and kept
FMA preparation as an optional route. The dataset choice changed, while the
waveform-learning and baseline-comparison goals stayed the same.

**Are these lossless masters or complete musical phrases?** No master provenance
is established. The WAVs derive from compressed excerpts. FLAC export preserves
selected WAV samples, and cannot reconstruct information lost in compression.
Beat windows assume four beats per bar and have no verified downbeat annotation.

**Can it name the instruments or reconstruct a song?** Those capabilities are not
implemented or validated. The system extracts acoustic representations and
heuristic musical descriptors. It does not infer isolated stems or recreate
the original composition.

## Optional real listening evidence

Section 10 of the lab notebook opens the prepared blind A/B exercise. Enter actual
ratings in its local `ratings.csv` using a nickname. Complete only tasks you
listened to. The scorer rejects duplicates and incomplete votes. Keep the answer
key hidden from participants. If ratings are added, regenerate the presentation's
pending-rating statement before presenting it. One or two listeners provide
exploratory feedback, not a representative listener study.
