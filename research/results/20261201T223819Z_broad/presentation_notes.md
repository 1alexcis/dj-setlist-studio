# Broader model comparison and fresh-song check

Run: `20261201T223819Z_broad`. Frozen selection SHA256: `54ac377c47c3740739a103bcdcfdb4d4584e61f4028f7494f11067da610bb6c8`.

The preselected audio model is **fusion_music_0.75**. Its fresh-song macro-genre mAP@10 is **0.3344**, compared with **0.2943** for the previous selected hybrid.

Absolute change: **+0.0401**; paired artist-group bootstrap 95% interval **[+0.0195, +0.0630]**. Relative change: **13.6%**.

Precision@10 changes from **0.3955** to **0.4396**. This is the fraction of ten retrieved songs sharing the query's assigned source genre family, not a listener-approval rate.

Compared **28 CV configurations**, with frozen PANNs Cnn6/Cnn10, CLMR, MERT (four fixed poolings), train-only transforms, three fixed blends, and two explicitly genre-supervised distance models. The audit also includes our three existing waveform models, handcrafted features and seeded random ranking.

Exact preselected pipeline: `{"music": {"representation": "panns10", "transform": "centered"}, "type": "fusion", "weight": 0.75}`. For this run the cosine blend is 75% train-centered Cnn10, 12.5% train-centered original Cnn6 and 12.5% standardized handcrafted features. Genres select the configuration on CV but are not inputs to live audio queries.

The standalone centered Cnn10 and selected blend are effectively tied on the fresh cohort. This comparison supports an improvement over the previous hybrid; it does not establish that the blend beats standalone Cnn10. MERT’s fresh reference below is explicitly last-layer raw cosine; its four pooling choices and transformed versions were all compared on training CV in figure 15.

## Fresh audit

| Model | Macro mAP@10 | Query mAP@10 | P@10 | Multi-label overlap P@10 |
|---|---:|---:|---:|---:|
| CV-selected genre-trained metric | 0.3722 | 0.3833 | 0.4770 | 0.6248 |
| CV-selected standalone encoder | 0.3344 | 0.3393 | 0.4392 | 0.5851 |
| CV-selected audio representation | 0.3344 | 0.3401 | 0.4396 | 0.5932 |
| PANNs Cnn10 | 0.3010 | 0.3037 | 0.4126 | 0.5757 |
| Previous selected hybrid | 0.2943 | 0.2982 | 0.3955 | 0.5541 |
| PANNs Cnn6 (old input) | 0.2832 | 0.2866 | 0.3932 | 0.5509 |
| PANNs Cnn6 (native input) | 0.2817 | 0.2844 | 0.3923 | 0.5459 |
| Pretrained CLMR | 0.2185 | 0.2211 | 0.3207 | 0.4608 |
| Teacher-trained waveform student | 0.1871 | 0.1915 | 0.3104 | 0.4396 |
| Handcrafted audio features | 0.1868 | 0.1912 | 0.2874 | 0.4167 |
| Contextual waveform CNN | 0.1674 | 0.1735 | 0.2883 | 0.4054 |
| MERT layer 12, raw cosine | 0.1572 | 0.1551 | 0.2577 | 0.3842 |
| Original waveform CNN | 0.1393 | 0.1398 | 0.2527 | 0.3779 |
| Random ranking | 0.0435 | 0.0421 | 0.1194 | 0.2077 |

## How the comparison stays separated

1. The initial 95-song test is not reopened.
2. Three artist-group folds of the 800 original training songs select representations and transforms. Every mean, scaler and metric is refit inside a fold.
3. The selection file is written before the separate audit command computes fresh-cohort scores.
4. All fresh queries search the same 800-song gallery. The 905-song live-demo library has a different role and size.
5. The previous 105-song validation set is reported descriptively and never chooses this run’s winner.

## Model decision

The preselected audio representation passes the predeclared improvement check. It may become the local demo default. This is an exploratory promotion that consumes the audit, not an independent post-promotion test.

The separately selected supervised control is `supervised_lda`. Its training genre labels are explicit supervision, so it is not silently substituted for the audio-only representation.

## Interpretation and limits

- Genre-family retrieval is a proxy, not listener similarity accuracy.
- External pretraining overlap is unknown, including MERT-v1 private training audio.
- Lexical artist separation misses aliases; covers and near-duplicates are not fully resolved.
- Genre quotas differ (country 12, others 30); macro averaging gives genres equal weight.
- Same source mirror as development; not a cross-dataset generalization test.
- PANNs-native and MERT retain source bandwidth beyond the old 16kHz cache; encoder and frontend effects are not isolated.

The bootstrap interval reflects this cohort’s sampling variation; it does not account for unknown external pretraining overlap, the whole model search, or dataset bias. No best-possible performance claim is supported.

## Research and reproduction

See `research/BENCHMARK_RESEARCH.md` for primary sources and alternatives considered. See `research/BROAD_BENCHMARK.md` for commands. Figures 13–15 and section 13 of `LAB_NOTEBOOK.ipynb` can be used in the presentation.
