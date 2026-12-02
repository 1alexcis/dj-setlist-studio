# UCLA club speaker guide

Main talk: about 7–8 minutes, including a short listening demo. Slides 1–10 form the talk. Slides 11–14 are optional technical backups. Timings are rehearsal estimates.

## How to make this easy to follow

Start with a familiar music choice. Introduce one technical word at a time and immediately translate it. Use the analogy to explain the intuition, then state its limit. Let the diagram carry the explanation rather than reading it aloud. The optional depth paragraphs are for questions or a more technical audience.

Say “genre matching” when showing the percentages. The current research has no completed human listening ratings. Explain the 800-song training pilot directly. Do not imply that all 1,000 clips trained our CNN or that we trained the large external encoders.

## Slide 1: What should play next?

Suggested time: 15 seconds

**Say:**

Imagine you have one song you love and want to find another with a related sound. My project, DJ Setlist Studio, explores how to do that directly from short audio clips. I will explain the idea, what I tried, and what actually improved.

**Go one level deeper if asked:** The current research task is audio similarity retrieval. A complete DJ set planner would also need transition and phrase-level evaluation.

**Transition:** First, what do we actually mean by a similar sound?

**Sources:**

- Project evidence: LAB_NOTEBOOK.ipynb and research/results/20261201T223819Z_broad/{metrics,selection}.json

## Slide 2: What makes two songs feel similar?

Suggested time: 35 seconds

**Say:**

Two songs might share a groove even if they belong to different genres. Or they might use similar instruments but have very different energy. That makes similarity harder to define than it first appears. For this pilot, I measure whether the retrieved songs share a broad source genre. It gives me a repeatable starting point, but I still need people to judge the sound.

**Analogy:** Think about choosing the next song at a party. Matching the genre is only one part of making the choice feel right.

**Go one level deeper if asked:** Rhythm, instrument and voice timbre, harmony, and energy describe different dimensions of similarity. The project has not yet validated each dimension with human judgments.

**Transition:** The computer needs a way to compare those audio patterns numerically.

**Sources:**

- Project evidence: LAB_NOTEBOOK.ipynb and research/results/20261201T223819Z_broad/{metrics,selection}.json

## Slide 3: Place each clip on a sound map

Suggested time: 50 seconds

**Say:**

An embedding is a list of numbers that represents patterns in an audio clip. Think of it as giving every clip an address on a sound map. Clips with related representations can appear close together. Our real representations have hundreds of dimensions, so this drawing is only a cartoon. The system compares their directions using cosine similarity and ranks the closest matches. Artist names and titles do not enter this audio comparison.

**Analogy:** Nearby locations help you find another place in the same neighborhood. Here, the neighborhood comes from learned audio patterns rather than street names.

**Go one level deeper if asked:** The diagram is an illustration, not measured model coordinates. Actual retrieval uses cosine similarity between normalized embeddings, not a two-dimensional geographic distance.

**Transition:** To test whether that map is useful, I needed real recordings.

**Sources:**

- Project evidence: LAB_NOTEBOOK.ipynb and research/results/20261201T223819Z_broad/{metrics,selection}.json

## Slide 4: Start with a small, checked music collection

Suggested time: 40 seconds

**Say:**

I collected one thousand real-song excerpts across eight broad genres. Each is about thirty seconds. Eight hundred train our small models, while the rest support earlier model selection and testing. I later collected two hundred twenty-two new excerpts to check the improvements. Eight hundred training clips is a small pilot. The stronger approach also reuses models that already learned patterns from much more external audio.

**Go one level deeper if asked:** Original partitions: 800 train, 105 old validation, 95 original test. The initial cohort has 125 assigned recordings in each genre family and 732 artist credits. Historical source years span 1933–2019. These are compressed-source WAV excerpts, not verified lossless masters or a current chart sample.

**Transition:** Here is how I first tried learning a sound representation myself.

**Sources:**

- Project evidence: LAB_NOTEBOOK.ipynb and research/results/20261201T223819Z_broad/{metrics,selection}.json
- Music4All creators: https://sites.google.com/view/contact4music4all; frozen local snapshots: research/manifests/{pilot_snapshot,fresh_audit_v1}.json

## Slide 5: Teach two views of one song to agree

Suggested time: 55 seconds

**Say:**

I take two different five-second crops from one training song and vary the volume slightly or add quiet noise. The same small neural network processes both. Training encourages those two representations to agree relative to other songs in the batch. That is contrastive learning. The training objective uses recording identity rather than genre labels. This can teach useful patterns, but it also has a weakness: two different songs can genuinely sound alike.

**Analogy:** It is like recognizing a friend across two different photos. The details change, but you want to retain what identifies the person. For music, two sections of a song can differ much more than that analogy suggests.

**Go one level deeper if asked:** Our waveform CNN produces 128-dimensional normalized embeddings. A separate 64-dimensional projection head supports NT-Xent training. Genre-based validation selects checkpoints even though genres do not define the training pairs.

**Transition:** I then compared learning from this small collection with reusing existing knowledge.

**Sources:**

- Project evidence: LAB_NOTEBOOK.ipynb and research/results/20261201T223819Z_broad/{metrics,selection}.json
- Our code: research/contrastive.py and context_encoder.py. SimCLR: https://arxiv.org/abs/2002.05709. CLMR: https://arxiv.org/abs/2103.09410

## Slide 6: Reuse patterns learned from much more audio

Suggested time: 50 seconds

**Say:**

Rather than asking a small model to learn everything from eight hundred clips, I also use models that other researchers already trained. Their audio encoder is the part that turns a clip into numbers. I keep that learned part unchanged and test ways to compare its outputs on our music. Across twenty-eight configurations, a PANNs-based representation worked better here than the MERT and CLMR options I tested. A bigger model did not automatically win.

**Analogy:** Think of learning a new song after years of music practice. You can reuse patterns you already know. This is an analogy for transferred learned patterns, not evidence that a model has a musician’s judgment.

**Go one level deeper if asked:** PANNs uses external AudioSet supervision. Official CLMR uses contrastive pretraining. MERT uses masked prediction with acoustic and musical pseudo-targets. The selected audio blend combines centered Cnn10 with centered original Cnn6 and handcrafted features. External pretraining overlap remains unknown.

**Transition:** To make the comparison meaningful, the practice and the exam need to stay separate.

**Sources:**

- Project evidence: LAB_NOTEBOOK.ipynb and research/results/20261201T223819Z_broad/{metrics,selection}.json
- PANNs: https://arxiv.org/abs/1912.10211. MERT: https://arxiv.org/abs/2306.00107. Pinned model hashes: research/broad_model_references.json

## Slide 7: Keep the exam separate from the practice

Suggested time: 45 seconds

**Say:**

If I keep changing the model after seeing its exam answers, the score stops being a useful check. I choose the settings using grouped rounds within the training collection. Each round refits the preprocessing without using its held-out groups. Then I freeze the chosen candidates and check two hundred twenty-two new excerpts against the same eight hundred candidate songs. I exclude original artist-credit overlaps and exact audio copies when collecting those new queries.

**Analogy:** Practice problems help you learn. Rehearsals help you choose an approach. A fresh exam checks whether the approach carries over.

**Go one level deeper if asked:** Selection uses three stratified artist-group folds of the original 800 training songs. The 105 old validation queries are descriptive only in the broad comparison. The original 95-song test stays archived. Lexical exclusions miss some aliases and covers, and external pretraining overlap is not fully auditable.

**Transition:** Here is the result in a measure that is easy to read.

**Sources:**

- Project evidence: LAB_NOTEBOOK.ipynb and research/results/20261201T223819Z_broad/{metrics,selection}.json
- Protocol: research/manifests/broad_benchmark_protocol_v1.json. Code: research/broad_metrics.py and benchmark_broad_models.py

## Slide 8: More of the first ten songs share a genre

Suggested time: 55 seconds

**Say:**

For every query, I look at the first ten recommendations and count how many share its assigned genre family. The previous model averages thirty-nine-point-five percent, and the new audio blend averages forty-four percent. That is roughly four matches versus four-point-four out of ten. A separate model trained directly using genre labels reaches forty-seven-point-seven percent. These are genre matches, not listener approval. Our main ranking-sensitive score also improves by thirteen-point-six percent for the audio blend.

**Analogy:** Imagine checking the first page of search results. How many belong to the category you were looking for, and how early do they appear?

**Go one level deeper if asked:** Precision@10 is query-weighted here. The primary selection measure is macro-genre mAP@10: 0.2943 to 0.3344. The absolute gain is 0.0401 with paired bootstrap CI95 [0.0195, 0.0630]. The genre-trained LDA control scores 0.3722. Centered standalone Cnn10 and the selected blend effectively tie on the fresh audit.

**Transition:** The next question is whether those recommendations actually sound related to us.

**Sources:**

- Project evidence: LAB_NOTEBOOK.ipynb and research/results/20261201T223819Z_broad/{metrics,selection}.json
- Protocol: research/manifests/broad_benchmark_protocol_v1.json. Code: research/broad_metrics.py and benchmark_broad_models.py

## Slide 9: Would you put these songs in the same set?

Suggested time: 60 seconds

**Say:**

I will choose one familiar song, play a few seconds, then listen to a recommendation. Next I will switch models so we can compare what changes. You might agree with the result, or you might hear a mismatch the genre score misses. That is exactly why the listening step matters. The demo searches nine hundred five development clips, while the quantitative comparison searches the same eight hundred training songs for every method.

**Go one level deeper if asked:** Launch Start Sound Lab.command and open http://127.0.0.1:8879/. Use the new music model, previous selected model and genre-trained distance model. Query input and audio stay local. Cosine scores rank results rather than express confidence. If playback fails, return to the talk without live troubleshooting.

**Transition:** That leaves a useful result and a clear next experiment.

**Sources:**

- Project evidence: LAB_NOTEBOOK.ipynb and research/results/20261201T223819Z_broad/{metrics,selection}.json

## Slide 10: The next test is whether people hear the similarity

Suggested time: 35 seconds

**Say:**

The result is a working audio-search prototype and a measured improvement in genre retrieval. The dataset is still a small historical pilot, and pop and R and B remain difficult. Next I want to expand the separated training collection and collect blind listening judgments. That would test whether the numerical neighborhoods match what people hear. The current fresh check has already influenced the model decision, so another tuning round needs a new evaluation cohort.

**Go one level deeper if asked:** No human listening ratings are complete. More data, stronger artist-alias checks, and a different-source evaluation set remain necessary before broad generalization claims.

**Transition:** I would be happy to go deeper into how the model learns or how I checked the result.

**Sources:**

- Project evidence: LAB_NOTEBOOK.ipynb and research/results/20261201T223819Z_broad/{metrics,selection}.json

## Slide 11: Backup: what the small network learns

Optional backup

**Say:**

The waveform CNN scans short audio patterns with four strided convolution blocks, then pools across time to create a 128-number representation. A 64-number projection head supports the contrastive objective. The contextual version adds dilated residual layers and mean-and-variation pooling. A separate student also aligns with a frozen external teacher and therefore inherits teacher supervision.

**Analogy:** A pattern scanner applies the same detector at many positions, rather than memorizing one timestamp.

**Go one level deeper if asked:** Thirty epochs, batch size 32, AdamW at 0.0003, weight decay 0.0001, temperature 0.2. The original model has three seeds, contextual variants one each. Original theoretical local receptive field about 0.30s, contextual about 4.14s before pooling.

**Sources:**

- Project evidence: LAB_NOTEBOOK.ipynb and research/results/20261201T223819Z_broad/{metrics,selection}.json
- Our code: research/contrastive.py and context_encoder.py. SimCLR: https://arxiv.org/abs/2002.05709. CLMR: https://arxiv.org/abs/2103.09410

## Slide 12: Backup: where every excerpt belongs

Optional backup

**Say:**

The original split has eight hundred training songs, one hundred five validation songs and ninety-five test songs. Later experiments archive that original test. The broad comparison chooses on three grouped folds within training and opens a new two-hundred-twenty-two-song audit after saving its choices. It is a fresh local cohort, with unknown external pretraining overlap and the same source mirror.

**Go one level deeper if asked:** Exact hashes and normalized artist-credit groups prevent certain local overlaps. Fresh collection also excludes parsed collaborator components. Country has 12 fresh queries and each other genre has 30. The demo searches 905 original train/validation songs and excludes original test and fresh audit songs.

**Sources:**

- Project evidence: LAB_NOTEBOOK.ipynb and research/results/20261201T223819Z_broad/{metrics,selection}.json
- Music4All creators: https://sites.google.com/view/contact4music4all; frozen local snapshots: research/manifests/{pilot_snapshot,fresh_audit_v1}.json
- Protocol: research/manifests/broad_benchmark_protocol_v1.json. Code: research/broad_metrics.py and benchmark_broad_models.py

## Slide 13: Backup: how to read the ranking score

Optional backup

**Say:**

Precision at ten counts matching genre families in the first ten results. Average precision rewards putting relevant results earlier. I average those per-query scores within each genre and then equally across all eight genres. This avoids giving country less weight just because it has fewer new queries. The interval resamples query artist groups, but does not account for every source of bias.

**Go one level deeper if asked:** AP@10 = sum of precision at each relevant rank in the first ten, divided by min(total relevant gallery songs, 10). Macro mAP@10 equally averages the eight within-genre query means. Main comparison: 0.294288 to 0.334361, relative gain 13.6%. Paired difference CI95 [0.019542,0.062966].

**Sources:**

- Project evidence: LAB_NOTEBOOK.ipynb and research/results/20261201T223819Z_broad/{metrics,selection}.json
- Protocol: research/manifests/broad_benchmark_protocol_v1.json. Code: research/broad_metrics.py and benchmark_broad_models.py

## Slide 14: Backup: which approaches I compared

Optional backup

**Say:**

The comparison includes our small waveform models, handcrafted features and four frozen external encoders or encoder families. I test centering, regularized PCA and fixed blends. The two supervised distance models explicitly use training genre labels. This table shows training cross-validation scores for selected configurations, rather than fresh-audit scores. All paper references and exact experiment files appear in the notes and guide.

**Go one level deeper if asked:** Twenty-eight configurations: 21 frozen representation/transform combinations, current and handcrafted references, three fixed blends, two supervised controls. The best tested MERT option on CV is centered layer six. The fresh raw last-layer MERT reference in the full report is not a claim about its best possible configuration. Exclude MERT-v0-public because it trained on Music4All.

**Sources:**

- Project evidence: LAB_NOTEBOOK.ipynb and research/results/20261201T223819Z_broad/{metrics,selection}.json
- PANNs: https://arxiv.org/abs/1912.10211. MERT: https://arxiv.org/abs/2306.00107. Pinned model hashes: research/broad_model_references.json

## Before the demo

Start **Start Sound Lab.command**, open http://127.0.0.1:8879/, refresh, and check your sound. Choose one recognizable library song. Play the query and one recommendation, then switch models. Keep this section near one minute. If playback fails, continue with the saved results.

## If you have only five minutes

Use slides 1, 3–5, 7–8 and 10. Skip the demo and optional depth. Keep the explanation of the sound map, the small dataset, and the meaning of the result.

## Likely questions

### Did you really train on only 800 clips?

Yes, for our small models. That is a pilot and limits learning from scratch. The stronger frozen encoders already learned from much larger external collections. Only preprocessing and small distance models fit our training data.

### What is an embedding?

A list of numbers representing audio patterns. The sound-map analogy helps explain retrieval, but our real vectors have many dimensions and we compare their directions.

### How does the model know what sounds similar?

The small contrastive model learns agreement between two views of one recording. The pretrained encoders reuse patterns learned externally. Neither automatically learns every human notion of musical similarity.

### Is 44% the model’s accuracy?

It is the fraction of the first ten results sharing the assigned genre family, averaged over queries. It is not listener approval or general classification accuracy.

### Why does the genre-trained model score highest?

It learns a projection using the same type of labels that define the proxy. That helps genre retrieval, but does not establish that its recommendations sound better to listeners.

### Did the bigger model win?

No. Centered PANNs Cnn10 and its blend outperformed the tested MERT and CLMR configurations on training CV. That comparison is specific to this task and setup.

### What stops the model from memorizing artists?

Artist-credit and exact-audio groups stay separated locally. Fresh queries exclude original credits and parsed collaborators. Artist aliases, covers and unknown external pretraining overlap remain unresolved.

### What is your biggest next step?

Expand the separated training collection, measure how performance changes with more data, and collect blind listening judgments on a new evaluation cohort.

### Are the songs lossless or royalty-free?

They are real research-mirror excerpts in WAV containers from compressed sources. Original lossless quality and unrestricted reuse rights are not established. Audio stays local.

### Does the blend beat standalone Cnn10?

They effectively tie on the fresh score. The blend was selected beforehand and improves over the old incumbent, so I retain that decision without claiming its extra components add a clear benefit.
