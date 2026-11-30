# Mentor demo: existing prototype and new research direction

**For the evaluated data-science presentation, use [the presentation kit](../presentation/README.md)
and [the short notebook demo](../PRESENTATION_DEMO.ipynb).** This older guide
describes the separate web planner and its synthetic catalog.

## Open the current prototype

Run `npm run dev` from this repository and open <http://localhost:5173>.
Keep that terminal running during the demo. The app and API run locally; this
address is usable on this computer and is not a public demo link.

## Three-minute walkthrough

1. Show the default brief: an hour of minimal deep house / tech house with fast
   transitions for a frat party. Click **Generate**.
2. Show the ordered timeline, BPM and Camelot keys, suggested transition recipes,
   and the set's energy progression. The default currently produces 21 tracks
   and approximately 58 minutes; this is a planning prototype, not mixed audio.
3. Change the energy arc or select strict harmonic mixing, then generate again.
   Explain how sequencing constraints change the planned set.
4. Show CSV, M3U, and JSON exports in Sources. These export a plan or references;
   they do not download music or automatically produce a playable Serato crate.
5. Introduce the new question: can learned audio representations retrieve songs
   that people perceive as sounding similar, more effectively than a traditional
   audio-feature baseline?

## What to say about the model

The existing demo uses a sample catalog with predefined musical features,
generated waveform illustrations, and manually authored reference sequences.
Its pairwise logistic model learns from those sequences, and a beam search plans
the set. It has not learned embeddings from real audio. The displayed confidence
is an internal heuristic, not measured listener accuracy. Demo SoundCloud IDs
are placeholders; live search providers are separate external integrations and
are not needed for the core walkthrough.

## What is new in the research track

The supplied outline calls for a waveform-based CNN, contrastive learning,
embedding retrieval, comparison against traditional features, and evaluation
including a possible listening study. Dataset manifests are the first implemented
step. No audio model has been trained or evaluated yet.

## Mentor discussion

- Agree on the meaning of similarity: timbre/rhythm, mood, or DJ usefulness.
  Acoustic similarity and a good DJ transition are different evaluation targets.
- Review a small real-audio pilot before paying for a long training run.
- Agree on evaluation and data splits before inspecting test results.
- Choose a six-week working schedule, with check-ins after the data/baseline,
  first learned embeddings, and final evaluation. Adjust it to the course dates.

See [the research milestone plan](audio-similarity-roadmap.md) for deliverables.
