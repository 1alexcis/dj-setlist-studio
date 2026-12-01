# Research decisions for the broader model comparison

Research reviewed November 30–December 1, 2026. This document records why the
experiments were chosen. Measured project results live in the timestamped report
and section 13 of `LAB_NOTEBOOK.ipynb`; paper results are not our results.

## Why a bigger scratch CNN is not the only next step

Our original encoder learned from only 800 song excerpts. CLMR demonstrates
music-specific waveform contrastive pretraining and transferable representations;
its official released MTAT checkpoint provides a stronger, reproducible reference
than our small independently implemented CNN. We use its encoder output rather
than the training projection head. We are evaluating transfer, not reproducing
the original paper's classification experiment.

Sources: [CLMR paper](https://arxiv.org/abs/2103.09410),
[official code and checkpoint](https://github.com/Spijkervet/CLMR).

## Music-trained transformers

MERT combines acoustic and pitch-oriented pseudo-targets. That makes it a plausible
way to improve representations of timbre and harmony without training a large
transformer ourselves. We test the 95M v1 checkpoint, with fixed layer choices
6, 9, 12 and a mean of layers 1–12. Different layers can serve different tasks;
we choose using grouped cross-validation rather than assume the last layer wins.
The source describes 24kHz input and 5-second pretraining context. We retain those
settings and average three time-separated crops.

We deliberately exclude **MERT-v0-public**, which is known to have trained on
Music4All. MERT-v1's private pretraining data still leaves recording overlap
unknown. Our new local artist separation cannot establish external pretraining
independence. The downloaded v1 weights are CC-BY-NC-4.0.

Sources: [MERT paper](https://arxiv.org/abs/2306.00107),
[v1 model card](https://huggingface.co/m-a-p/MERT-v1-95M),
[official repository](https://github.com/yizhilll/MERT).

## Stronger general audio references

PANNs transfers AudioSet-supervised audio representations. We compare the original
Cnn6 reference with Cnn10, keeping official weights frozen. Cnn10 adds depth
without the cost of the much larger Cnn14 family. Both new adapters read the
original source WAV before resampling to 32kHz. The earlier reference first went
through our 16kHz cache. We include native-input Cnn6 as a control for that change;
any gain cannot be attributed solely to model architecture. Upsampling does not
restore information missing from the source.

Sources: [PANNs paper](https://arxiv.org/abs/1912.10211),
[official implementation](https://github.com/qiuqiangkong/audioset_tagging_cnn),
[official checkpoint collection](https://zenodo.org/records/3987831).

## Representation geometry and small-data learning

Raw cosine similarity can overemphasize a shared background direction. We compare
uncentered unit vectors, training-mean removal, and a 64-dimensional PCA transform
with regularized whitening. Every mean, scale and projection is refit inside
each training fold. Fixed weighted concatenations test whether a music encoder
and our existing acoustic/PANNs mixture complement each other.

The two supervised controls learn only from the training genre-family labels:
PCA32 plus shrinkage LDA and PCA32 plus NCA16. NCA explicitly learns a linear
distance transformation. These controls answer whether label-guided distance
learning helps our genre proxy. They must be described separately from frozen
or self-supervised representations. They do not establish richer listener
similarity. Dimensionality and optimization budget are fixed before scoring.

Sources: [scikit-learn NCA documentation](https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.NeighborhoodComponentsAnalysis.html),
[LDA documentation](https://scikit-learn.org/stable/modules/generated/sklearn.discriminant_analysis.LinearDiscriminantAnalysis.html),
[PCA documentation](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html).

## Evaluation that can actually challenge the current model

The old 105-song validation set has already guided many decisions. It is reported
only descriptively. Selection now uses three artist-group folds of the original
800 training songs. Scratch-trained encoders are not selected on these folds:
they already saw all 800 waveforms. Frozen external encoders and train-fitted
feature transforms can be evaluated with fold-specific fitting.

After selection is saved, a separate command opens 222 new excerpts from the
pinned mirror. They exclude original IDs, exact audio hashes, normalized artist
credits and parsed collaborator tokens, including the original test artists.
Country has only 12 eligible songs; the other families have 30 each. Macro-genre
mAP@10 gives the eight families equal weight. All models search the same original
800-song gallery. Paired artist-group bootstrap intervals compare the chosen
candidate with the incumbent. No model is chosen by scanning the fresh scores.
Any binary promotion based on that check consumes it and remains exploratory.

Source: [grouped stratified cross-validation](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html).

## Where improvement remains possible

Music similarity depends on genre, instrumentation, tempo and mood. Better
genre retrieval does not establish that listeners prefer the recommendations.
The highest-value next evidence is a small, genuinely blind listening study with
separate judgments for those dimensions, plus stronger artist-alias/cover checks
and a different-source evaluation cohort. Our existing listening-study tools
can collect real judgments; no ratings are fabricated.

MuQ is another credible future music-pretrained encoder, reviewed here but **not
benchmarked in this run**. Larger encoders, learned layer pooling, fine-tuning,
beat-aligned sections and more training data remain candidates for a later,
newly separated experiment. We cannot infer their benefit from paper leaderboards.
Codec reconstruction is a possible auxiliary task, not evidence that the original
stems, notes or lossless master have been recovered. The current priority is
measured retrieval improvement that can run on the presentation laptop.

Sources: [multidimensional music similarity study](https://arxiv.org/abs/2008.03720),
[official MuQ repository](https://github.com/tencent-ailab/MuQ).
