# Music similarity research

This is the research track for **Music Similarity Through Audio Representation
Learning**, alongside the existing DJ setlist demo. There is no trained audio
encoder, audio upload, or measured recommendation quality yet.

## First milestone: prepare the dataset

Use Python 3.10 or newer. The manifest tool needs only the standard library.
Obtain and extract `fma_metadata.zip` and `fma_small.zip` from the
[official FMA repository](https://github.com/mdeff/fma#data). FMA-small has 8,000
30-second tracks across eight genres; its audio archive is approximately 7.2 GiB.
No dataset is downloaded automatically by this project.

From the repository root:

```sh
python3 research/prepare_fma.py \
  --metadata /path/to/fma_metadata/tracks.csv \
  --audio-root /path/to/fma_small
```

The tool writes `train.jsonl`, `validation.jsonl`, `test.jsonl`, and `report.json`
under `research/data/manifests/`. It preserves FMA's split assignments, checks for
missing audio and duplicate track IDs, and reports artists occurring in multiple
splits. Genre labels are named `evaluation_genre` to keep their intended role
explicit: the future contrastive model must not use them as training inputs or
positive-pair labels. Artist/title metadata is for display and split audits only.

Missing files fail preparation by default. Use `--skip-missing` only for a local
pilot; the report records the missing IDs and marks the result as a pilot. An
empty pilot is rejected. File presence does not prove an MP3 decodes correctly:
decoding, duration, silence, and clipping audits are the next implementation step.
The generated report also does not certify an artist-disjoint evaluation split.

Run the manifest tests:

```sh
python3 -m unittest discover -s research -p 'test_*.py'
```

## Next implementation

Decode real audio into mono fixed-rate waveforms; audit failures before training.
Build a traditional audio-feature retrieval baseline, then train a small waveform
CNN with two independently augmented views of a track. Compare both systems on
the same held-out queries and candidate pool before adding upload/recommendation
controls to the app. See [the milestone plan](../docs/audio-similarity-roadmap.md).
