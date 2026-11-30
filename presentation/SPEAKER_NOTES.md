# Presenter notes

These notes match the 18-slide deck. Slides 1–14 are the main talk. Slides 15–18 are optional backup.

## Slide 1

Opening (20 seconds). I built a system that learns audio representations from short real-song excerpts. The question is whether a contrastively trained waveform CNN can retrieve related songs better than simpler audio features. The final result is mixed: the CNN learns structure, while combining it with handcrafted features gives the best development retrieval result. This deck reports the original test separately from subsequent development. Sources: original project outline supplied by the user; LAB_NOTEBOOK.ipynb; research/results/20261130T012714Z_seed42 and research/results/20261130T013843Z_development. The frozen external PANNs comparison is reported separately and has higher development genre retrieval; it uses external supervised pretraining and unknown source overlap.

## Slide 2

40 seconds. My question is whether a model can find acoustically related songs directly from short audio, without artist, title, listening history, or supplied BPM/key as encoder inputs. Each clip becomes a fixed-length vector called an embedding. Retrieval compares those vectors. This is a research prototype, and musical similarity has several meanings. The quantitative labels here measure broad genre agreement and same-recording consistency. Human similarity ratings remain pending. Evidence: LAB_NOTEBOOK.ipynb and versioned research/results. Original test run 20261130T012714Z_seed42. Development run 20261130T013843Z_development.

## Slide 3

45 seconds. I switched from the optional FMA route in the outline to a Music4All pilot because the project needs recognizable recordings across genres. There are 125 selected excerpts in each of eight broad, overlapping genre families, and 732 artist credits. Each excerpt is about thirty seconds, totaling 8.33 hours. The historical source years span 1933–2019. These are research-mirror WAV conversions from compressed excerpts, not verified lossless masters or a current chart sample. Source metadata includes artist, title, year, and supplied BPM/key. Exact dates and labels remain missing. Dataset creators: https://sites.google.com/view/contact4music4all. Mirrors and pinned revisions are recorded in research/manifests/pilot_snapshot.json. Evidence: LAB_NOTEBOOK.ipynb and versioned research/results. Original test run 20261130T012714Z_seed42. Development run 20261130T013843Z_development.

## Slide 4

45 seconds. We use 800 training recordings, 105 validation recordings, and 95 original test recordings. Normalization and representation fitting use training data only. Validation chooses checkpoints and later fusion weights. The original test was evaluated after the first checkpoint selection. After inspecting it, we stopped using it for model development. Later experiments exclude those 95 songs entirely and use a separate pointer. Artist credits and identical audio are grouped, but unresolved collaborations and near duplicates remain limitations. Evidence: LAB_NOTEBOOK.ipynb and versioned research/results. Original test run 20261130T012714Z_seed42. Development run 20261130T013843Z_development.

## Slide 5

60 seconds. During training, the model sees two independently selected five-second crops of each training song. We remove DC, normalize crop RMS, vary gain, and add quiet noise. There is no pitch shifting or time stretching. A shared waveform CNN maps each crop to a 128-dimensional normalized embedding. A separate 64-dimensional projection head supports the NT-Xent contrastive loss. The objective brings two views of the same recording together relative to other songs in the batch. This is self-supervised: genre labels do not define positive pairs or enter that loss. Genre labels do select validation checkpoints, which is a distinction I state explicitly. Different songs can be false negatives, and different sections can sound unlike each other. References: SimCLR https://arxiv.org/abs/2002.05709 and CLMR https://github.com/Spijkervet/CLMR. This small CNN is our pilot, not a reproduction of CLMR performance. Evidence: LAB_NOTEBOOK.ipynb and versioned research/results. Original test run 20261130T012714Z_seed42. Development run 20261130T013843Z_development.

## Slide 6

35 seconds. I compare the trained waveform CNN with a seeded random ranking, the same untrained CNN architecture, and handcrafted audio features. The feature baseline contains 232 pooled log-mel, MFCC, chroma, spectral-statistic, and rhythm features. Standardization fits only the training recordings. All original retrieval comparisons share the same held-out query set and 800-song training gallery. Source BPM, key, artist, and genre are not feature inputs. The untrained control tells us whether training adds structure beyond a random architecture. Evidence: LAB_NOTEBOOK.ipynb and versioned research/results. Original test run 20261130T012714Z_seed42. Development run 20261130T013843Z_development.

## Slide 7

60 seconds. This is the original test result, measured once after validation checkpoint selection. The test has 95 queries against the 800 training songs. Random ranking puts a same-genre song in 12.5 percent of the first ten results on average. The untrained CNN scores 16.7 percent, the trained CNN 25.7 percent, and handcrafted features 27.8 percent. Training therefore improves this encoder relative to its untrained control, but the small trained CNN does not surpass the handcrafted baseline. The artist-group bootstrap intervals overlap, so I do not claim a decisive superiority of either. Precision at ten counts genre agreement, not human-perceived similarity or mixing quality. Evidence: LAB_NOTEBOOK.ipynb and versioned research/results. Original test run 20261130T012714Z_seed42. Development run 20261130T013843Z_development.

## Slide 8

40 seconds. I repeated the same thirty-epoch training protocol with two more seeds. This chart uses validation mAP at ten, not test results. The three chosen checkpoints score about 0.166, 0.178, and 0.172. Their mean is 0.172 and sample standard deviation about 0.006. The handcrafted validation score is 0.186. Across these runs, the waveform CNN alone still trails the feature baseline on the weak-genre retrieval task. Three runs are useful evidence of stability, not an exhaustive uncertainty study. Evidence: LAB_NOTEBOOK.ipynb and versioned research/results. Original test run 20261130T012714Z_seed42. Development run 20261130T013843Z_development.

## Slide 9

55 seconds. I then compared fixed feature-group ablations, PCA, and feature/CNN fusion weights using validation only. The best audio-only choice combines equal cosine weight from the handcrafted representation and the original seed-42 CNN. On the 105 validation queries, Precision at ten rises from 29.3 percent for handcrafted features to 33.4 percent for the hybrid. Mean average precision rises from 0.186 to 0.213. These are observed development improvements after model selection, not a new independent test result. A separately supervised LDA control uses training genre labels and is excluded from this selection. Its numbers appear in the appendix. Evidence: LAB_NOTEBOOK.ipynb and versioned research/results. Original test run 20261130T012714Z_seed42. Development run 20261130T013843Z_development.

## Slide 10

35 seconds. I added one fixed frozen external baseline, PANNs Cnn6, with official checkpoint and code checksums. Its encoder was trained externally using AudioSet sound-event labels, and I did not fine-tune it. On the same 105 validation queries and 800-song training gallery, its Precision at ten is 38.9 percent and mAP at ten is 0.277. It uses the same three five-second crop positions with its original log-mel frontend. This is a transfer-learning reference, not a controlled training-objective ablation. Pretraining overlap with these recordings is unknown. It does not replace the hybrid or change the listening study. Sources: https://arxiv.org/abs/1912.10211, https://zenodo.org/records/3987831, and research/results/20261130T092849Z_pretrained.

## Slide 11

40 seconds. I added a second task that does not define relevance using genre. The query is the first five seconds of a validation song, and the gallery contains the last five seconds of each of the 105 validation songs. These sections do not overlap. The handcrafted representation identifies the correct recording first 64.8 percent of the time, our seed-42 CNN 46.7 percent, and the hybrid 70.5 percent. Random top-one recall is about one percent. This tests within-song consistency, not whether two different songs sound alike. The task did not choose the fusion weights. Evidence: LAB_NOTEBOOK.ipynb and versioned research/results. Original test run 20261130T012714Z_seed42. Development run 20261130T013843Z_development.

## Slide 12

70 seconds including demo. I open PRESENTATION_DEMO.ipynb in VS Code and run the prepared cells. The local library, weights, and retrieval index already exist, so the demo does not require a network connection or training. The query here is Ariana Grande's 7 rings. The displayed matches are the actual saved hybrid output, excluding the same recording and artist group. I can also supply a local audio file. These are illustrative examples using the 905-song development library, not the 800-song quantitative evaluation gallery. The decimal score is a cosine similarity, not a probability. With time, I also show the electronic example to discuss cross-genre ambiguity without pretending source genre proves what a listener will hear. Evidence: LAB_NOTEBOOK.ipynb and versioned research/results. Original test run 20261130T012714Z_seed42. Development run 20261130T013843Z_development.

## Slide 13

45 seconds. The core limitation is the definition of similarity. Our source genres are noisy, broad, and overlapping. The source years are historical, and a thirty-second section may not represent the full arrangement. There are only one thousand songs in this pilot. Artist-credit grouping and exact hashes do not resolve every collaboration or near duplicate. Beat and tonal estimates are heuristics. The listening exercise is prepared with sixteen blinded queries across the eight genres, but there are zero completed ratings today. I will present human judgment as pending. Public availability of a research mirror also does not establish unrestricted audio reuse, and raw recordings remain local. Evidence: LAB_NOTEBOOK.ipynb and versioned research/results. Original test run 20261130T012714Z_seed42. Development run 20261130T013843Z_development.

## Slide 14

25 seconds. The outcome is a reproducible audio-retrieval research system, not a claim that a small CNN has solved musical similarity. I built the dataset, learned waveform embeddings without genre labels in the contrastive objective, evaluated meaningful controls, and kept test and development results separate. The CNN improves over random initialization, and fusion gives the best development retrieval among our own feature and scratch-trained models. My next scientific evidence is real blind listening feedback and an independent evaluation cohort. The repository and executed notebook contain the configuration, results, graphs, and code needed to inspect the work. Evidence: LAB_NOTEBOOK.ipynb and versioned research/results. Original test run 20261130T012714Z_seed42. Development run 20261130T013843Z_development.

## Slide 15

Backup. The convolutional channel widths are 1, 16, 32, 64, and 128. Kernels are 128, 8, 8, 8 and strides 32, 4, 4, 4, with GroupNorm and GELU. Temporal mean pooling gives a 128-dimensional representation. The projection head maps 128 to 128 to 64 with ReLU. Training uses only the 800 training waveforms with independent five-second views. The evaluation embedding averages normalized outputs from three evenly spaced five-second crops. Sources: research/contrastive.py and the archived config.json. Evidence: LAB_NOTEBOOK.ipynb and versioned research/results. Original test run 20261130T012714Z_seed42. Development run 20261130T013843Z_development.

## Slide 16

Backup. A train-fitted LDA projection explicitly uses the training genre labels, unlike our self-supervised encoder. It achieves validation mAP at ten of 0.279 but cross-section top-one identity recall only 18.1 percent. The hybrid scores 0.213 and 70.5 percent on those respective tasks. This illustrates how the chosen objective and relevance definition matter. The LDA control is not eligible for the audio-only selection, and a higher genre score does not establish human musical similarity. Its inclusion is a diagnostic, not a claim that labels are prohibited in every downstream task. Evidence: LAB_NOTEBOOK.ipynb and versioned research/results. Original test run 20261130T012714Z_seed42. Development run 20261130T013843Z_development.

## Slide 17

Backup. Independent signal analysis found enough tracked beat intervals for an eight-bar window in 989 of the one thousand clips, assuming four beats per bar. Only 279 fit sixteen such bars. The export records the exact source window, audio hash, and output hash. There is no verified downbeat or phrase annotation. Estimated tempo matches source BPM within five percent, allowing half/double, for 74.2 percent. Exact estimated-key agreement is only 30.2 percent. The source values are unverified, so these are consistency checks, not measured accuracy. FLAC preserves the selected research WAV samples but cannot restore an original lossless master. Source: descriptor report 20261130T014047Z_descriptors and research/musical_analysis.py. Beat method reference: https://librosa.org/doc/latest/auto_tutorials/01-intro/06-rhythm.html

## Slide 18

Backup. Project methods are traceable to the source files and timestamped reports. Music4All creator page: https://sites.google.com/view/contact4music4all. Metadata mirror: https://huggingface.co/datasets/Leon299/music4all, revision a391160e3e17f351d5ab2d05439a7d3d7f0440eb. Audio mirror: https://huggingface.co/datasets/nicolaus625/cmi/tree/main/music4all, revision 915068b9fdc7df0b26e9771f8db85470415f0bbd. Contrastive references: SimCLR https://arxiv.org/abs/2002.05709 and CLMR https://github.com/Spijkervet/CLMR. Feature implementation references: https://librosa.org. PANNs external reference, when included: https://arxiv.org/abs/1912.10211 and https://zenodo.org/records/3987831. Our small CNN results are independent pilot results, not the papers' published performance.
