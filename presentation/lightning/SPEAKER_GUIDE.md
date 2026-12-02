# Three-minute talk with live demo

**Plan: 2:25 including a 45-second demo. Leave 35 seconds of buffer before the 3:00 cap.** Timings are rehearsal targets, not a recorded run. Present slides 1–5. Slides 6–9 are hidden technical backups for Q&A.

**Before the timer starts:** launch Sound Lab, refresh http://127.0.0.1:8879/, choose one familiar library song and leave it selected. Check sound. Keep the browser ready beside the slides. Do not upload a file or search for a song during the talk.

## 0:00–0:10 — slide 1: What should play next?

DJ Setlist Studio finds songs with a related sound from short audio clips. Here is the idea, the result, and a quick demo.

## 0:10–0:50 — slide 2: Turn sound into a searchable map

Each clip becomes a list of numbers, called an embedding. Think of it as an address on a sound map: nearby representations help us find related recordings. I trained a small model using two crops of the same song, and compared it with models already trained on much more audio. Our pilot has one thousand clips, with eight hundred training our small models.

## 0:50–1:25 — slide 3: The first ten results match the genre more often

On two hundred twenty-two new excerpts, the previous model averaged thirty-nine-point-five percent genre matches in its first ten results. The new audio blend reached forty-four percent. Every method searched the same candidate library. That is a useful improvement in this check, but genre agreement does not prove that listeners will like the recommendations. Let us hear one.

## 1:25–2:10 — slide 4: Do these songs sound related?

Here is the starting clip. Now listen to one recommendation. Switching models changes the ranking. Would you put these in the same set?

**Use the 45 seconds:** 5 seconds to introduce the query; 5 seconds of query audio; 5 seconds to switch players; 5 seconds of recommendation audio; 10 seconds to switch models and point out the ranking; 15 seconds for the audience question and the return to slides. Stop audio manually.

## 2:10–2:25 — slide 5: Next: more music and blind listening tests

The prototype runs locally. Next I want more training music and blind listening feedback, to test whether the numerical neighborhoods match what people actually hear.

## Hard stop plan

- Aim to start the demo by 1:25 and return to slide 5 by 2:10.
- If behind, skip switching models. Play the query and one recommendation only.
- If audio fails, say “The saved results are shown here; the listening test is still the next step,” and close. Do not troubleshoot.
- Finish the closing sentence by 2:25 in rehearsal. The 35-second buffer absorbs pauses, clicks and slower delivery.

## Hidden technical backups

### Slide 6: Backup: what the small network learns

The waveform CNN scans short audio patterns with four strided convolution blocks, then pools across time to create a 128-number representation. A 64-number projection head supports the contrastive objective. The contextual version adds dilated residual layers and mean-and-variation pooling. A separate student also aligns with a frozen external teacher and therefore inherits teacher supervision.

Thirty epochs, batch size 32, AdamW at 0.0003, weight decay 0.0001, temperature 0.2. The original model has three seeds, contextual variants one each. Original theoretical local receptive field about 0.30s, contextual about 4.14s before pooling.

### Slide 7: Backup: where every excerpt belongs

The original split has eight hundred training songs, one hundred five validation songs and ninety-five test songs. Later experiments archive that original test. The broad comparison chooses on three grouped folds within training and opens a new two-hundred-twenty-two-song audit after saving its choices. It is a fresh local cohort, with unknown external pretraining overlap and the same source mirror.

Exact hashes and normalized artist-credit groups prevent certain local overlaps. Fresh collection also excludes parsed collaborator components. Country has 12 fresh queries and each other genre has 30. The demo searches 905 original train/validation songs and excludes original test and fresh audit songs.

### Slide 8: Backup: how to read the ranking score

Precision at ten counts matching genre families in the first ten results. Average precision rewards putting relevant results earlier. I average those per-query scores within each genre and then equally across all eight genres. This avoids giving country less weight just because it has fewer new queries. The interval resamples query artist groups, but does not account for every source of bias.

AP@10 = sum of precision at each relevant rank in the first ten, divided by min(total relevant gallery songs, 10). Macro mAP@10 equally averages the eight within-genre query means. Main comparison: 0.294288 to 0.334361, relative gain 13.6%. Paired difference CI95 [0.019542,0.062966].

### Slide 9: Backup: which approaches I compared

The comparison includes our small waveform models, handcrafted features and four frozen external encoders or encoder families. I test centering, regularized PCA and fixed blends. The two supervised distance models explicitly use training genre labels. This table shows training cross-validation scores for selected configurations, rather than fresh-audit scores. All paper references and exact experiment files appear in the notes and guide.

Twenty-eight configurations: 21 frozen representation/transform combinations, current and handcrafted references, three fixed blends, two supervised controls. The best tested MERT option on CV is centered layer six. The fresh raw last-layer MERT reference in the full report is not a claim about its best possible configuration. Exclude MERT-v0-public because it trained on Music4All.

## Evidence

- Music4All creators: https://sites.google.com/view/contact4music4all; frozen local snapshots: research/manifests/{pilot_snapshot,fresh_audit_v1}.json
- Our code: research/contrastive.py and context_encoder.py. SimCLR: https://arxiv.org/abs/2002.05709. CLMR: https://arxiv.org/abs/2103.09410
- PANNs: https://arxiv.org/abs/1912.10211. MERT: https://arxiv.org/abs/2306.00107. Pinned model hashes: research/broad_model_references.json
- Project evidence: LAB_NOTEBOOK.ipynb and research/results/20261201T223819Z_broad/{metrics,selection}.json
- Protocol: research/manifests/broad_benchmark_protocol_v1.json. Code: research/broad_metrics.py and benchmark_broad_models.py
