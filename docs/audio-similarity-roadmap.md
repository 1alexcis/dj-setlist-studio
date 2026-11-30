# Music Similarity Through Audio Representation Learning

Source: the project outline supplied on November 10, 2026. This plan interprets
the outline as project requirements; its template's unfinished timeline is not
a fixed schedule. Weeks below are proposed working blocks to agree with a mentor.

## Current state

**November 30 presentation checkpoint:** the Python research pipeline now has a
frozen 1,000-song Music4All pilot, 232-feature baseline, a trained waveform CNN
with three seeds, contrastive learning, archived original-test results,
validation-only ablations/fusion, cross-section matching, and a frozen external
pretrained reference. The executed lab notebook and short presentation notebook
provide live retrieval from library songs or local files. The presentation kit
is under `presentation/`. Real blind listening ratings remain pending.

The sections below preserve the initial plan and its proposed choices. Actual
model preprocessing is **mono 16 kHz with five-second training/evaluation crops**,
not the originally proposed 22.05 kHz/20-second setting. The separate training-view
preparation utility has its own augmentation settings. Refer to the archived run
configurations for the settings that produced the reported model results.

The separate React/Express app demonstrates DJ set planning on a sample catalog.
It is a useful interface prototype, but its handcrafted track features and small
pairwise transition model do not satisfy the new waveform-learning objective.
Keep this demo working while developing the Python research pipeline separately.

The November 2026 collection update prioritizes a Music4All pilot of recognizable
recordings with downloaded audio and historical metadata. The collector and
audio-preparation scripts live in `research/`; actual counts and field coverage
are saved under `research/data/music4all/`. Exact release dates and record labels
remain unknown where the source does not supply them. FMA is an optional baseline,
not the required main collection. Audio collection is separate from model training.

## Proposed milestones

| Working block | Deliverable | Evidence before proceeding |
| --- | --- | --- |
| 1: data and protocol | Music4All pilot, metadata join, decoding audit, fixed waveform preprocessing | Mirror hashes checked; missing metadata explicit; artist-credit and exact-duplicate groups partitioned; mentor check-in 1 |
| 2: baseline | MFCC/timbre + rhythm feature vectors and cosine retrieval | Fit normalization only on training data; fixed query/gallery IDs; inspect nearest neighbors |
| 3: encoder | Small PyTorch 1-D CNN from mono waveform to a normalized embedding | Forward/backward smoke test; reproducible configuration and seed; checkpoint reload produces matching embeddings |
| 4: contrastive learning | Train on two augmented views of each training track | No genre labels in objective; validation retrieval compared with untrained encoder and baseline; mentor check-in 2 |
| 5: evaluation | Frozen test results and optional blind listening comparisons | Identical query/gallery protocol for baseline and learned models; report variability and failures |
| 6: interactive demo | Select/upload audio and retrieve similar tracks | Same preprocessing as training; playable results where permitted; model/version visible; mentor check-in 3 |

## Initial experimental choices to validate

- Begin with the locally collected Music4All pilot and freeze its manifests for
  evaluation. Review noisy source genre tags before using them as evaluation
  labels. Public-mirror availability does not establish unrestricted use rights.
  The optional FMA manifest tool remains `research/prepare_fma.py`.
- Proposed preprocessing: mono, 22,050 Hz, fixed 20-second crops with a documented
  padding policy. Audit silence and decode failures; do not silently remove test
  examples. Choose final settings after inspecting real data and compute costs.
- Use a raw-waveform CNN encoder and a separate projection head for a SimCLR-style
  contrastive objective. This adapts the method to music; the original SimCLR
  paper studies images, so it does not establish audio recommendation quality.
- Start positives as two crops/augmentations of the same training track. Test
  crop overlap and conservative gain/noise changes. These positives teach
  invariance, not human similarity labels; listen for unwanted invariances.
- Exclude the query track from its retrieval results. Keep every crop of a track
  in its assigned split. Audit artist overlap and near duplicates; decide whether
  to add a stricter artist-held-out protocol before model selection.
- Use genre-based Precision@10 and mAP@10 only as weak proxies for acoustic
  similarity. Include same-track crop retrieval as a separate sanity check and
  a blind listening comparison for perceived similarity. Record eligible queries
  and how queries with no relevant candidates are handled.
- Select hyperparameters with validation data; evaluate the test set only after
  choices are frozen. Fit baseline normalization on train only, use a common
  candidate pool, and do not compare incompatible splits or missing-file subsets.

## Integration boundary

The research model will rank real tracks by acoustic similarity. DJ sequencing
will continue to apply tempo, key, phrasing, and set-level constraints on top of
that ranking. Do not present a high cosine similarity as proof of mixability.
Reuse the current web app for the recommendation UI after the retrieval pipeline
is real and evaluated; a second framework is not required for the initial demo.

## References

- [FMA dataset and downloads](https://github.com/mdeff/fma): dataset, metadata,
  official splits, and existing feature-based baselines.
- [FMA loading utilities](https://github.com/mdeff/fma/blob/master/utils.py):
  metadata header structure and zero-padded audio-path convention.
- [SimCLR](https://arxiv.org/abs/2002.05709): contrastive learning and projection
  heads; the waveform application here is a proposed experiment.
