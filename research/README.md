# Music similarity research

This is the research track for **Music Similarity Through Audio Representation
Learning**, alongside the existing DJ setlist demo. Data collection now prioritizes
recognizable recordings from Music4All across eight genre families. There is no
production-quality recommendation model. The experimental backend and executable
lab notebook now compare an audio-feature baseline with a contrastive waveform
CNN. Start with [the running guide](RUNNING.md); measured reports live under
`research/results/` after a completed run.

The latest development study repeats CNN training across three seeds and compares
feature blocks, PCA, and feature/CNN fusion without reopening the original test.
It also measures matching between nonoverlapping sections of the same song.
The selected development representation is available through `query.py --model
hybrid`. Independent excerpt analysis covers all 1,000 recordings, and a blinded
16-query listening comparison is ready for actual listener ratings. Notebook
sections 8–10 and `RUNNING.md` explain how to run these tools and their limits.

## Music4All collection

Run from the repository root. The collector needs Python 3.10+, `curl`, and
`ffmpeg`. The pinned audio-preparation packages require Python 3.12+; the local
environment was tested with Python 3.13.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r research/requirements.txt
python3 research/collect_music4all.py --count 1000 --workers 8
.venv/bin/python research/prepare_music4all.py --augment-train-count 80
.venv/bin/python -m unittest discover -s research -p 'test_*.py'
```

The collector uses revision-pinned public research mirrors. It downloads the five
original metadata tables, joins them on Music4All IDs, indexes the available audio,
and selects a balanced pilot with at most five recordings per normalized artist
credit. Sampling prioritizes the supplied historical popularity score; it is not
a measure of current popularity. The selected genres are pop, electronic, country,
hip-hop, rock, R&B/soul, jazz, and metal. These are approximate sampling families
derived from noisy, overlapping source tags, not definitive genre annotations.

### Local outputs

Under `research/data/music4all/` (excluded from Git):

- `catalog.jsonl`: joined metadata for the full supplied catalog, including whether
  audio is available in the indexed mirror.
- `audio/`: original downloaded WAV research clips, verified against the mirror's
  SHA-256 checksums and fully decoded with ffmpeg before inclusion.
- `pilot.jsonl`: downloaded, validated clip paths, metadata, duration, source URLs,
  checksums, and partition assignments.
- `splits/`: audio-only train, validation, and test manifests. Spotify-derived
  metadata is not included as model input.
- `audio_audit.jsonl`: measured signal level, silence checks, and near-full-scale
  sample statistics. These statistics alone do not certify audio quality.
- `quality_exclusions.json`: persistent IDs of silent clips found by the audit;
  rerunning collection replaces these clips instead of selecting them again.
- `training_views/` and `training_views.jsonl`: two reproducible views per selected
  training song. These are extra examples of the same songs, not new songs.
- `report.json` and `preparation_report.json`: actual counts, failures, field
  coverage, provenance, limitations, and augmentation results.
- `index.html`: searchable local listening browser. Serve it with:

```sh
python3 -m http.server 8878 --bind 127.0.0.1 --directory research/data/music4all
```

Open <http://localhost:8878>. The listening browser is separate from the sample
setlist planner at port 5173; collecting clips does not train the planner.

### Metadata and audio limitations

Artist, title, album, source genre tags, release year, and supplied BPM/key are
retained. Exact release dates and record labels are not present and remain null.
Release year can refer to the listed release or reissue. BPM/key are historical
supplied analyses and can be wrong or disagree with the particular excerpt.

The audio mirror holds WAV conversions of Music4All's originally MP3 excerpts.
WAV is not evidence that the original master was lossless. The original clips
remain untouched. Estimated bar counts assume 4/4 and use the supplied BPM: they
are not beat/downbeat annotations or guarantees of 8/16 complete bars.

The collector keeps normalized artist credits and identical downloaded audio in
the same partition. This does not resolve every individual collaborator, cover,
remaster, or near duplicate. Freeze manifests before evaluating models; adding
tracks can merge duplicate groups and change partition assignments.

Augmentations are 20-second random crops, mono conversion/resampling to 22,050 Hz,
-6 to -1 dB requested gain (with extra headroom attenuation when needed), and
quiet noise at 45 dB SNR. No pitch shift, time stretch, EQ,
or synthetic song reconstruction is performed. Only training songs are augmented.
Validation/test clips remain original; low-quality/silent clips are reported.

### Provenance and access

- [Original Music4All creators](https://sites.google.com/view/contact4music4all)
- [Metadata mirror](https://huggingface.co/datasets/Leon299/music4all): revision
  `a391160e3e17f351d5ab2d05439a7d3d7f0440eb`
- [Audio research mirror](https://huggingface.co/datasets/nicolaus625/cmi/tree/main/music4all):
  revision `915068b9fdc7df0b26e9771f8db85470415f0bbd`

These are third-party mirrors, not an independently verified grant of audio
redistribution or training rights. Original audio copyright remains with its
owners. No royalty-free or public-domain status is asserted. Keep provenance and
confirm the intended research use with the original dataset authors/institution
before distributing the data or using it beyond the local pilot.

## Optional FMA research baseline

Use Python 3.10 or newer. The manifest tool needs only the standard library.
Obtain and extract `fma_metadata.zip` and `fma_small.zip` from the
[official FMA repository](https://github.com/mdeff/fma#data). FMA-small has 8,000
30-second tracks across eight genres; its audio archive is approximately 7.2 GiB.
The optional FMA preparation tool does not download FMA automatically.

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

Run the FMA-only manifest tests without third-party Python dependencies:

```sh
python3 -m unittest discover -s research -p 'test_prepare_fma.py'
```

## Next implementation

Review the downloaded pilot by listening, check genre ambiguity and recording
identity, and resolve metadata gaps where reliable evidence exists. Build a
traditional audio-feature retrieval baseline and a pretrained waveform model
baseline before deciding how much custom CNN training fits the submission deadline.
Compare systems on the same held-out query/gallery protocol. See
[the milestone plan](../docs/audio-similarity-roadmap.md).
