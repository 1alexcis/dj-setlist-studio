# Music Similarity Through Audio Representation Learning

Source: the project outline supplied on November 10, 2026. This plan interprets
the outline as project requirements; its template's unfinished timeline is not
a fixed schedule. Weeks below are proposed working blocks to agree with a mentor.

## Current state

The existing React/Express app demonstrates DJ set planning on a sample catalog.
It is a useful interface prototype, but its handcrafted track features and small
pairwise transition model do not satisfy the new waveform-learning objective.
Keep this demo working while developing the Python research pipeline separately.

## Proposed milestones

| Working block | Deliverable | Evidence before proceeding |
| --- | --- | --- |
| 1: data and protocol | FMA-small manifests, decoding audit, fixed waveform preprocessing | Existing split IDs preserved; corrupt/silent files counted; track and artist overlap audited; mentor check-in 1 |
| 2: baseline | MFCC/timbre + rhythm feature vectors and cosine retrieval | Fit normalization only on training data; fixed query/gallery IDs; inspect nearest neighbors |
| 3: encoder | Small PyTorch 1-D CNN from mono waveform to a normalized embedding | Forward/backward smoke test; reproducible configuration and seed; checkpoint reload produces matching embeddings |
| 4: contrastive learning | Train on two augmented views of each training track | No genre labels in objective; validation retrieval compared with untrained encoder and baseline; mentor check-in 2 |
| 5: evaluation | Frozen test results and optional blind listening comparisons | Identical query/gallery protocol for baseline and learned models; report variability and failures |
| 6: interactive demo | Select/upload audio and retrieve similar tracks | Same preprocessing as training; playable results where permitted; model/version visible; mentor check-in 3 |

## Initial experimental choices to validate

- Begin with FMA-small and an explicitly recorded small pilot for pipeline checks.
  The first implemented tool is `research/prepare_fma.py`; full audio data is not
  included in this repository.
- Proposed preprocessing: mono, 22,050 Hz, fixed 5-second crops with a documented
  padding policy. Audit silence and decode failures; do not silently remove test
  examples. Choose final settings after inspecting real data and compute costs.
- Use a raw-waveform CNN encoder and a separate projection head for a SimCLR-style
  contrastive objective. This adapts the method to music; the original SimCLR
  paper studies images, so it does not establish audio recommendation quality.
- Start positives as two crops/augmentations of the same training track. Test
  crop overlap and conservative gain/noise changes. These positives teach
  invariance, not human similarity labels; listen for unwanted invariances.
- Exclude the query track from its retrieval results. Keep every crop of a track
  in its original split. Audit artist overlap and near duplicates; decide whether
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
