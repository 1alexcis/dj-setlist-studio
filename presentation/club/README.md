# UCLA club presentation

Use this version for the club talk. It replaces the more technical talk as the
recommended presentation for an audience with mixed technical backgrounds.

- [Editable PowerPoint](output/ucla-club-music-similarity.pptx)
- [Printable speaker guide](output/ucla-club-speaker-guide.pdf)
- [Editable speaker guide with deeper explanations and sources](SPEAKER_GUIDE.md)

Present slides **1–10** in about **7–8 minutes**, including a short listening demo.
Slides **11–14** are optional technical backups. Timings are rehearsal estimates.

The main talk explains an embedding through a sound-map analogy, contrastive
learning through recognizing a friend across different photos, and evaluation
through keeping a fresh exam separate from practice. The map is explicitly an
illustration, not measured model output. Native notes state the limits of each
analogy and offer deeper explanations if someone asks.

The results slide shows easily interpreted genre-match percentages. The backup
slides retain the primary ranking measure, uncertainty, model settings and
training-CV comparison. The talk states that our small models trained on 800
excerpts and that larger external pretrained models supplied reusable patterns.
It does not claim that genre matches establish listener approval.

The previously open cloud deck has not changed. This revised version is a local
PowerPoint file. It contains native editable charts, tables and speaker notes.

To rehearse, start **Start Sound Lab.command**, open http://127.0.0.1:8879/,
refresh the browser and check audio. Prepare one familiar song. Use the guide's
five-minute route if the club gives you less time.

`content.json` is the shared content source. `build_content.py` generates it and
the editable guide. `build_speaker_pdf.py` creates the PDF. `build_deck.mjs` builds
and validates the local PowerPoint using the bundled presentation runtime.
