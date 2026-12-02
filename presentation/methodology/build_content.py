"""One source for the methodology slides, native notes and presenter guide."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
REPORT = ROOT / 'research/results/20261201T223819Z_broad'
metrics = json.loads((REPORT / 'metrics.json').read_text())
selection = json.loads((REPORT / 'selection.json').read_text())
slides = []


def add(title, layout, seconds, script, transition, cue, sources, **extra):
    slides.append(dict(number=len(slides)+1, title=title, layout=layout, seconds=seconds,
                       script=script, transition=transition, cue=cue, sources=sources, **extra))


PROJECT = 'Project evidence: LAB_NOTEBOOK.ipynb, sections 1–13, and versioned research/results.'
FRESH = 'Fresh comparison: research/results/20261201T223819Z_broad/metrics.json and selection.json. Fixed 800-song gallery, 222 new queries.'

add('Music similarity\nfrom short audio', 'cover', 20,
    'My project asks whether short audio excerpts can help us retrieve musically related songs. I built a reproducible dataset and evaluation pipeline, trained a small waveform model, and compared it with stronger pretrained representations. I will explain the methodology first, then show what improved and what the results can actually tell us.',
    'The starting point is deciding what it means for two songs to be similar.',
    'Open on the research question, rather than reading every line of the title.', [PROJECT])
add('Can short audio help us find related songs?', 'question', 35,
    'I want to start with one recording and retrieve other recordings with a related sound. The system converts each excerpt into a fixed-length numerical representation, called an embedding. It compares those representations using cosine similarity. Artist names, titles, release years and supplied BPM or key do not enter the audio encoder. Musical similarity includes several dimensions, so I treat genre agreement as a limited automated evaluation signal.',
    'To test that question, I first needed real music and a traceable collection process.',
    'Point from the excerpt, to the embedding, to the ranked recordings.',
    [PROJECT, 'Research context: https://arxiv.org/abs/2008.03720'])
add('The study uses real recordings across eight genres', 'data', 45,
    'The initial Music4All pilot contains one thousand excerpts, with one hundred twenty-five assigned to each of eight broad genre families. It includes seven hundred thirty-two distinct artist credits. The excerpts are about thirty seconds long. I later collected two hundred twenty-two additional excerpts for a fresh comparison. The original collection is historical, with source years from 1933 to 2019. These are WAV research-mirror excerpts from compressed sources. I cannot call them lossless masters or a current Spotify or TikTok chart sample.',
    'The next step is checking the files and keeping evaluation data separate.',
    'Emphasize real recordings, then the historical scope and audio-quality limit.',
    ['Dataset creators: https://sites.google.com/view/contact4music4all', 'Frozen collection: research/manifests/pilot_snapshot.json and fresh_audit_v1.json'],
    genres=['Pop', 'Electronic', 'Country', 'Hip-hop', 'Rock', 'R&B/soul', 'Jazz', 'Metal'], counts=[125]*8)
add('Separate artists before fitting the models', 'splits', 55,
    'I pin source revisions and track IDs, verify audio checksums, decode the files, and reject unusable or silent excerpts. The original split has eight hundred training songs, one hundred five validation songs and ninety-five test songs. Artist-credit and identical-audio groups stay inside a partition. The first experiment used the original test, so later development does not reuse it. The fresh collection excludes all original IDs, exact hashes and parsed artist-credit or collaborator overlaps. That lexical check still misses some aliases and covers.',
    'With that separation in place, I can compare simple audio features with learned representations.',
    'Explain that the original 95-song test is archived, not part of the new audit.',
    ['Implementation: research/collect_music4all.py, music4all.py, audio_ml.py, collect_audit_cohort.py', FRESH])
add('A 232-feature baseline gives us a simple comparison', 'features', 40,
    'Before using a neural network, I built a handcrafted baseline from the audio itself. It summarizes log-mel energy and MFCCs for timbre, chroma for pitch-class content, spectral statistics, and an autocorrelation-based rhythm profile. Mean and variation pooling give a fixed two hundred thirty-two values per excerpt. Standardization fits on training data only. This baseline matters because a more complex model should demonstrate value beyond a simpler signal-processing method.',
    'The first learned model then tries to discover useful structure from pairs of audio crops.',
    'Define timbre as the sound quality of instruments and voices. Chroma summarizes pitch classes.',
    ['Feature definition and dimensions: research/audio_ml.py, extract_features', 'Feature reference: https://librosa.org/doc/latest/feature.html'])
add('Two crops of one recording teach the waveform CNN', 'contrastive', 65,
    'For each training song, I independently choose two five-second crops. I remove the DC offset, normalize crop energy, vary gain and add quiet noise. A shared waveform CNN maps both crops to a one-hundred-twenty-eight-dimensional embedding. A sixty-four-dimensional projection head supports the contrastive loss. The objective brings views of the same recording together relative to other batch recordings. Genre labels do not define these positive pairs or enter this loss. However, validation genre scores do select checkpoints. Also, different songs can sound alike, creating false negatives.',
    'I then tested whether longer temporal context or an external teacher would help.',
    'Distinguish label-free training from label-based checkpoint selection.',
    ['Our implementation: research/contrastive.py and run_experiment.py', 'SimCLR objective: https://arxiv.org/abs/2002.05709', 'CLMR reference: https://arxiv.org/abs/2103.09410'])
add('Longer context and a teacher extend the small CNN', 'context', 40,
    'The original convolutional frontend has a theoretical local receptive field of about zero-point-three seconds before pooling. A contextual variant adds dilated residual layers and mean-and-standard-deviation pooling, extending that local receptive field to about four-point-one seconds. I train one version with the contrastive objective. Another also learns to match a frozen PANNs teacher. That second student inherits external teacher supervision. These variants help isolate whether temporal context and teacher guidance improve the small model.',
    'I also wanted to compare those small models with established pretrained encoders.',
    'Call 4.14 seconds a theoretical local receptive field, not a measured attention span.',
    ['Implementation: research/context_encoder.py and improve_models.py', 'Experiment: research/results/20261130T234020Z_improvements'])
add('Pretrained encoders provide stronger references', 'encoders', 45,
    'I compare frozen PANNs Cnn6 and Cnn10 with the official pretrained CLMR model and MERT-v1-95M. PANNs uses external AudioSet supervision. CLMR uses waveform contrastive pretraining, while MERT learns music representations through masked prediction with acoustic and musical targets. I test four fixed MERT layer-pooling choices. I exclude MERT-v0-public because it trained on Music4All. The other models may still have overlapping pretraining recordings, which I cannot fully audit. Their paper results are separate from our measured results.',
    'The important question is how to choose among these options without repeatedly tuning on evaluation songs.',
    'Explain that transfer learning uses frozen released weights rather than training these large models here.',
    ['PANNs: https://arxiv.org/abs/1912.10211', 'CLMR: https://arxiv.org/abs/2103.09410', 'MERT: https://arxiv.org/abs/2306.00107', 'Pinned code and weights: research/broad_model_references.json'])
add('Freeze the choices before opening fresh-song scores', 'selection', 60,
    'The old validation set had already guided earlier experiments, so I do not use it to choose the new winner. I use three artist-group folds of the eight hundred training songs. Each fold refits every scaler, mean and projection using only that fold’s training rows. I compare twenty-eight configurations, including centering, regularized PCA, fixed blends, and two explicitly supervised distance models. I save the selected audio candidate and supervised control before the separate fresh-audit command runs. Scratch-trained CNNs remain fixed references because they already saw all eight hundred training waveforms.',
    'To interpret that comparison, we need to define exactly what the scores count.',
    'Trace training folds, frozen selection, then fresh audit in that order.',
    ['Protocol: research/manifests/broad_benchmark_protocol_v1.json', 'Frozen choices: research/results/20261201T223819Z_broad/selection.json', 'Grouped folds: https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html'])
add('The metrics measure ranked genre agreement', 'metrics', 55,
    'Precision at ten is the fraction of ten returned songs sharing the query’s assigned genre family. In this worked example, four matching results would give forty percent. Average precision also rewards placing relevant results earlier. I average that score within each genre, then average the eight genre scores equally. That is macro-genre mAP at ten. Equal weighting matters because the fresh collection has only twelve country songs and thirty in each other genre. Every method searches the same eight hundred-song gallery. These metrics remain proxies for musical similarity.',
    'Now I can compare the chosen models using the same data and the same measure.',
    'Say “retrieval score” for mAP. Do not call it classification accuracy or listener approval.',
    ['Metric definition and AP denominator min(R,10): research/audio_ml.py, ranking_scores', 'Macro averaging and relevance: research/broad_metrics.py'],
    example=[True, False, True, True, False, False, False, True, False, False])
add('The new blend improves retrieval by 13.6%', 'results', 65,
    'On the two hundred twenty-two new songs, the previous hybrid scores zero-point-two-nine-four on macro-genre mAP at ten. The preselected Cnn10 blend scores zero-point-three-three-four, a relative improvement of thirteen-point-six percent. The paired artist-group bootstrap interval for the absolute gain is about zero-point-zero-two to zero-point-zero-six-three. The separately selected genre-trained LDA model scores higher, at zero-point-three-seven-two. It explicitly learns from the training genre labels. The standalone centered Cnn10 and the blend are effectively tied here, so this does not establish a benefit from the blend over standalone Cnn10.',
    'An overall average can hide important differences between genres.',
    'Point to the same vertical score scale. Separate relative gain from percentage-point changes in P@10.',
    [FRESH, 'Exact gain 0.0400722, bootstrap CI95 [0.0195415, 0.0629662]. Relative gain 13.6166%.', 'Genre-trained control: PCA32-whitened shrinkage LDA, using training genre labels.'],
    result_keys=['improved','unsupervised','supervised'])
add('Genre-level results reveal the remaining weaknesses', 'genre_results', 40,
    'The new audio blend improves the observed score in all eight genre groups, but performance varies a lot. Metal is much easier under this proxy than pop or R and B. Broad overlapping tags and a small historical sample limit what I can conclude. There are only twelve country queries, so that row is especially uncertain. The supervised LDA model also makes tradeoffs across genres. I need stronger listening evidence before treating a higher genre score as a better recommendation for a person.',
    'The system is also usable locally, so I can demonstrate what these rankings sound like.',
    'Use the pop and R&B rows to explain why the aggregate is not a complete success measure.',
    [FRESH], genre_order=['country','electronic','hip-hop','jazz','metal','pop','rnb-soul','rock'])
add('The local demo uses saved models and real audio', 'demo', 65,
    'I will open the local Sound Lab and choose a song from the library. I can listen to the query and its recommendations, then switch between the new audio blend, the previous model and the genre-trained control. The audio blend gives seventy-five percent cosine weight to centered Cnn10, with twelve-point-five percent each from centered Cnn6 and handcrafted features. Live search uses nine hundred five development songs. That differs from the eight hundred-song benchmark gallery. A new file stays on the laptop, and the system calculates its representation without retraining.',
    'The demo makes the results concrete, but the research conclusions still need clear boundaries.',
    'Keep the demo to about 45 seconds. Have a library song ready and audio hardware checked.',
    ['Runtime: research/demo_engine.py, broad_runtime.py and live_demo.py', 'Verification: docs/live-demo/verification.json', FRESH])
add('Listener judgments remain the main missing evidence', 'limits', 45,
    'The main limitation is the definition of similarity. Genre labels overlap and contain noise. The data comes from one historical research mirror, and external pretraining overlap remains unknown. Lexical artist checks cannot fully resolve aliases, covers or near-duplicates. Human listening ratings are still pending. My next experiment would collect blind judgments on rhythm, instrumentation, energy and harmony, then evaluate on a new separated cohort. The current fresh audit is now consumed, so it should not drive another round of tuning.',
    'The contribution is the complete, inspectable research process and a measured improvement.',
    'State limitations directly without claiming the model failed or that the task is solved.',
    [FRESH, 'Human study status: presentation/preflight.json, human_ratings_completed = 0', 'Similarity dimensions: https://arxiv.org/abs/2008.03720'])
add('The contribution is a reproducible retrieval pipeline', 'closing', 30,
    'I collected and checked real audio, built signal-processing baselines, trained contrastive waveform models, and compared frozen pretrained encoders with carefully separated model selection. The new audio representation improves the measured genre-retrieval score over the previous model, and the supervised control answers a different question about learning the genre labels. The notebook, code and saved reports let someone inspect and run the work. The next scientific step is to test whether listeners prefer the recommendations.',
    'I am happy to discuss the model objective, data separation or evaluation assumptions.',
    'Pause here for questions. The following slides are optional technical backups.',
    [PROJECT, FRESH])
add('Backup: waveform training and inference settings', 'training_backup', 0,
    'The original CNN uses four strided convolution blocks, GroupNorm and GELU, followed by temporal mean pooling. Its embedding has 128 dimensions, and its projection head has 64. Training runs for thirty epochs with batches of thirty-two, AdamW at learning rate 0.0003 and temperature 0.2. The original model has three training seeds. The contextual variants each have one seed. Inference averages three time-separated crop representations. Crop lengths and sample rates differ for official pretrained models and remain documented.',
    '', 'Use only if someone asks for implementation details.',
    ['research/contrastive.py, context_encoder.py, broad_encoders.py', 'Original config: research/results/20261130T012714Z_seed42/config.json'])
add('Backup: training CV chooses among 28 configurations', 'cv_backup', 0,
    'This table uses training-only cross-validation, not the fresh-audit scores. It shows the best predeclared transform or pooling choice in each frozen family, plus the current model, selected blend and two supervised controls. For MERT, layer six with centering performs best in that training comparison. The fresh-audit reference for MERT in the full report is last-layer raw cosine, so I do not present it as MERT’s best possible configuration. NCA does not beat LDA here. The current audio blend stays the preselected candidate even though standalone Cnn10 is essentially tied on the audit.',
    '', 'Point out the data split before reading any number.', [FRESH, 'CV scores: research/results/20261201T223819Z_broad/selection.json'])
add('Backup: keep evaluation stages distinct', 'history_backup', 0,
    'The first experiment used ninety-five original test queries after choosing a checkpoint on validation data. Subsequent work treated those test results as archived and excluded the songs. The old one-hundred-five-song validation set then guided several development experiments, so its later selected scores are exploratory. The broad comparison instead chooses on grouped training folds and checks a new two-hundred-twenty-two-song cohort. Any promotion based on that check consumes it. These populations and selection procedures differ, so I do not compare their numbers as if they were one continuous test set.',
    '', 'This slide answers questions about test reuse and why earlier reported values differ.',
    ['research/results/20261130T012714Z_seed42/metrics.json', 'research/results/20261130T013843Z_development/metrics.json', FRESH])
add('Backup: sources and reproducible evidence', 'references', 0,
    'The project repository includes code, manifests, software versions, metrics, figures and the executed lab notebook. Raw audio and model weights stay local. External papers motivate the methods, but all performance numbers in this presentation come from our archived experiments. The speaker guide includes source paths and links for verification.',
    '', 'Use the source notes to answer provenance questions without reading the bibliography aloud.',
    ['Repository: https://github.com/1alexcis/dj-setlist-studio', 'Music4All: https://sites.google.com/view/contact4music4all', 'SimCLR: https://arxiv.org/abs/2002.05709', 'CLMR: https://arxiv.org/abs/2103.09410', 'PANNs: https://arxiv.org/abs/1912.10211', 'MERT: https://arxiv.org/abs/2306.00107', 'Multidimensional music similarity: https://arxiv.org/abs/2008.03720'])

qa = [
    ('What did you train yourself?', 'The original waveform CNN and its contextual variants. The large pretrained encoders remain frozen. Scalers, means, PCA and the LDA/NCA controls fit only the relevant training rows. I did not train MERT or PANNs from scratch.'),
    ('Is the whole system self-supervised?', 'The waveform contrastive loss uses recording identity instead of genre labels. Genre scores select checkpoints and configurations. PANNs carries external AudioSet supervision, the student inherits teacher supervision, and LDA/NCA explicitly use training genre labels.'),
    ('Why use genre if the goal is musical similarity?', 'Genre gives a low-cost automated proxy for the pilot. It misses rhythm, instrumentation, mood and personal taste, and the labels overlap. I report that limit and keep human listening validation pending.'),
    ('Is 44% the model’s accuracy?', 'It is Precision@10: 44% of the ten retrieved candidates share the query’s assigned genre family, averaged over queries. The main selection score is macro-genre mAP@10, which also rewards ranking and weights genres equally. Neither is listener-approval accuracy.'),
    ('Why is LDA better, and why keep it separate?', 'LDA learns a projection using the same type of genre labels that define the proxy. That can improve genre retrieval, but it does not establish richer musical similarity. The demo includes it as an explicitly supervised comparison.'),
    ('Did you prevent data leakage?', 'I group the original split by artist credit and exact audio, refit transforms inside each training fold, and freeze choices before the fresh audit. New queries exclude original artist-credit components and exact hashes. Artist aliases, covers and unknown external pretraining overlap remain unresolved.'),
    ('Does the improvement generalize?', 'The preselected audio candidate improves on a fresh local artist-credit-separated cohort, with a positive paired interval. The cohort uses the same source mirror, and external pretraining overlap is unknown. A different-source cohort and blind listening study are still needed.'),
    ('Are these lossless songs or royalty-free music?', 'They are real research-mirror excerpts distributed as WAV, converted from compressed sources. WAV does not prove original lossless-master quality. I have not established unrestricted reuse rights. The raw recordings stay local.'),
    ('Does the largest model win?', 'No. Among the tested configurations on training CV, centered PANNs Cnn10 and its blend outperform the fixed MERT and CLMR options. That is a result of this task and protocol, not a universal ranking of those model families.'),
    ('Does the blend beat standalone Cnn10?', 'The fresh scores are effectively tied: about 0.334 for each. The blend improved over the previous incumbent and remained the candidate chosen before the audit. I cannot claim that the extra blend components add a clear benefit on the fresh cohort.'),
    ('Why not reconstruct or separate every song?', 'That is a future auxiliary task. Reconstruction would add training and evaluation requirements, and it would not prove recovery of original stems or lossless masters. The current project prioritizes an evaluated retrieval system that runs locally.'),
]

data = {'title':'DJ Setlist Studio: Methodology and Model Evaluation', 'author':'Alexandru Cismaru',
        'date':'December 2026', 'main_slides':15, 'slides':slides, 'questions':qa,
        'metrics':metrics, 'cv':selection['cross_validation'],
        'source_sha256': {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (REPORT/'metrics.json', REPORT/'selection.json', ROOT/'research/manifests/pilot_snapshot.json', ROOT/'research/manifests/fresh_audit_v1.json')}}
OUT.mkdir(parents=True,exist_ok=True)
(OUT/'content.json').write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n')
lines = ['# Speaker guide: music similarity from short audio', '',
         'Alexandru Cismaru | December 2026', '',
         '## How to use this guide', '',
         'Present slides 1–15 in about 12 minutes. Slides 16–19 are optional backups. The script is a starting point: rehearse it aloud, shorten it in your own voice, and use the cue to remember the point. The same script and source links are embedded in the deck’s speaker notes.', '',
         'Before presenting: start **Start Sound Lab.command**, open http://127.0.0.1:8879/, refresh the page, check sound, and prepare one recognizable library song. Keep the notebook available as a backup. Do not start training during the talk.', '',
         'If you only have 7 minutes: focus on slides 1–6, 9–11 and 14–15. Keep the demo as a brief optional illustration. This is a suggested shorter route, not a measured rehearsal time.', '',
         'The main result is 0.2943 to 0.3344 macro-genre mAP@10, a 13.6% relative gain. Precision@10 rises 4.4 percentage points, from 39.5% to 44.0%. The genre-trained LDA control scores 0.3722 and 47.7%. Never describe those as listener-approval accuracy.', '']
for s in slides:
    lines += [f"## Slide {s['number']}: {s['title'].replace(chr(10),' ')}", '',
              f"**Time:** {s['seconds']} seconds" if s['seconds'] else '**Time:** optional backup', '',
              '**Say:**', '', s['script'], '', '**Presenter cue:** '+s['cue'], '']
    if s['transition']: lines += ['**Transition:** '+s['transition'], '']
    lines += ['**Evidence:**', ''] + ['- '+x for x in s['sources']] + ['']
lines += ['## Live demo checklist', '', '1. Pick a familiar library song. Play about five seconds.',
          '2. Show the new audio model’s recommendations and play one short example.',
          '3. Switch to the previous selected model, then the genre-trained distance model.',
          '4. Say that changing the ranking demonstrates model behavior. It does not validate human similarity.',
          '5. Return to slide 14. If playback fails, use the saved results and continue without troubleshooting on stage.', '',
          '## Questions you may get', '']
for q,a in qa: lines += ['### '+q, '', a, '']
lines += ['## Short glossary', '',
          '**Embedding:** a fixed-length list of numbers representing the audio.', '',
          '**Cosine similarity:** compares the direction of two representations. A ranking score, not a probability.', '',
          '**Contrastive learning:** learns by comparing positive pairs against other examples.', '',
          '**Frozen encoder:** released model weights stay unchanged during this comparison.', '',
          '**Cross-validation:** repeatedly fits on some training groups and evaluates on other training groups to choose settings.', '',
          '**LDA:** Linear Discriminant Analysis, a projection learned using class labels.', '',
          '**Bootstrap interval:** estimates sampling uncertainty by repeatedly resampling query artist groups. It does not resolve dataset bias or unknown external pretraining overlap.', '']
(OUT/'SPEAKER_GUIDE.md').write_text('\n'.join(lines))
print(f'Prepared {len(slides)} slides, {sum(s["seconds"] for s in slides)/60:.1f} minutes plus Q&A')
