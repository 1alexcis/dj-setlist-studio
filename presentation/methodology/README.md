# Methodology presentation

This is the current talk for the project, covering the dataset, audio baselines,
contrastive waveform training, pretrained model comparison, grouped selection,
fresh evaluation and limitations. It includes the latest completed experiment.

## Present

Open the saved **DJ Setlist Studio: Methodology and Model Evaluation** presentation
from the Codex chat where it was created. It contains **19 editable slides**:
**1–15** form an approximately **12-minute talk**, and **16–19** are optional
technical backups. Every slide has a speaking script and evidence links in its
native speaker notes. You can export it as PowerPoint from the presentation UI.

The saved Page and artifact identifiers appear in `manifest.json`. The earlier
18-slide PowerPoint in `presentation/output/` preserves an older experimental
checkpoint, so use this new deck for the current methodology talk.

## Rehearse

- [Printable speaker guide](output/pdf/methodology-speaker-guide.pdf): scripts,
  transitions, timing cues, live demo sequence, likely questions and glossary.
- [Editable speaker guide](SPEAKER_GUIDE.md): the same speaking material, with
  complete source links and technical evidence paths.

The guide also gives a suggested seven-minute route. Rehearse aloud and adapt the
script to your own speaking voice. Timings are estimates. Check your playback
hardware and prepare one song in the local demo before presenting.

## Evidence and authoring

`content.json` is the shared source for the deck, native notes and separate guide.
`build_content.py` assembles it from the frozen project evidence.
`build_deck.mjs` is an Artifact Session callback for a newly connected blank deck.
`build_speaker_pdf.py` creates the printable guide using ReportLab and local Arial
fonts. Rebuilding content does not change the saved presentation automatically.

The method and score definitions stay separate: the original 95-song test,
repeatedly inspected 105-song validation cohort, three-fold training selection
and 222-song fresh audit are different stages. The selected audio blend improves
fresh genre retrieval over the incumbent. Human listening validation remains
pending, and standalone centered Cnn10 effectively ties the blend on this audit.
