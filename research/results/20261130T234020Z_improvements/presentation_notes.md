# Model improvement experiment: 20261130T234020Z_improvements

## Hypotheses tested
The original encoder averages features with a local receptive field of about 0.30 seconds. Residual dilated context layers extend the theoretical receptive field to about 4.14 seconds; mean/std pooling retains temporal variation. A second student also learns to align with a frozen, train-centered external PANNs embedding. This is teacher supervision and is not purely self-supervised training. The teacher was pretrained externally with labels, with unknown song overlap.

## Fixed protocol
30 epochs by default, seed 42, same 800 training and 105 validation recordings, conservative five-second crop augmentation, and the same 800-song evaluation gallery. No original test song enters inference. Transforms fit training embeddings only. Eight candidate configurations are declared before measurement. Validation chooses checkpoints and the served model.

## Observed result
Selected: **centered_hc_50**. Validation Precision@10: 0.4171; mAP@10: 0.2996.

The report includes failed or weaker candidates. Selection scores are exploratory and require independent listener/future-cohort evaluation. One seed per new neural variant limits conclusions. Existing presentation, original test, and prepared blind study are preserved.
