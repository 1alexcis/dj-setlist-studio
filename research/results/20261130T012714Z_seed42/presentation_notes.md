# Presentation evidence: 20261130T012714Z_seed42

## Question
Can a small contrastively trained waveform encoder retrieve acoustically related music from short real-song excerpts?

## What was actually run
- 1000 short recordings; {'train': 800, 'test': 95, 'validation': 105}.
- Audio-derived handcrafted features versus untrained and trained waveform CNNs, plus a seeded random-ranking control.
- Two independent crops of one training song form a positive pair. Genre/artist/source BPM/key are not encoder inputs.
- Checkpoint chosen at epoch 30 using validation weak-genre mAP@10. The test split was opened after selection.

## Measured results
- Handcrafted test Precision@10: 0.2779; mAP@10: 0.1681.
- Trained CNN test Precision@10: 0.2568; mAP@10: 0.1454.
- A top-10 genre match is not proof that two songs sound similar to a listener.
- Human listening ratings are still empty; do not present them as measured results.

## Figures
1. Dataset balance and release years.
2. Training loss and validation-only checkpoint selection.
3. Held-out model comparison with artist-group bootstrap intervals.
4. Training-fitted PCA projections (a visualization, not an accuracy metric).
5. Supervised linear-probe confusion matrices on weak genre labels.

## Limitations to state aloud
One seed, a small historical pilot, noisy genre tags, incomplete collaboration/near-duplicate resolution, and unverified public-mirror redistribution/training permissions. Audio and local model weights are not included in the public report. This is an exploratory experiment, not evidence of state-of-the-art performance.

## Next evidence needed
Blind listening comparisons, a second seed, stronger artist identity auditing, and a pretrained audio-representation baseline. Future tuning should not repeatedly optimize against this consumed test set.
