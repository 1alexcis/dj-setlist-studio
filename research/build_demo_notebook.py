"""A short, offline presentation notebook backed by actual saved models."""

from pathlib import Path
import nbformat as nbf


ROOT = Path(__file__).resolve().parents[1]


def build():
    n = nbf.v4.new_notebook()
    cells = []
    def md(value): cells.append(nbf.v4.new_markdown_cell(value.strip()))
    def code(value): cells.append(nbf.v4.new_code_cell(value.strip()))
    md('''# Music similarity: live backend demo

**Alexandru Cismaru · Data science project**

Open this notebook in VS Code, select **DJ Setlist Studio (.venv)**, then **Run All**.
The saved outputs are an offline fallback. The live cells use local audio, weights,
and indices. Nothing here downloads data or starts training.

The longer methods, graphs, tests, and limitations are in `LAB_NOTEBOOK.ipynb`.
''')
    code('''from pathlib import Path
import json, sys
from IPython.display import Markdown, display, Audio

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "research/query.py").exists())
sys.path.insert(0, str(ROOT / "research"))
import torch
torch.set_num_threads(4)
from query import query
from audio_ml import dataset_rows

DATA = ROOT / "research/data/music4all"
rows = dataset_rows(DATA)
lookup = {r["id"]: r for r in rows}
print(f"Local library: {len(rows)} actual song excerpts")
print("Demo uses saved models. No internet connection or retraining is needed.")''')
    md('''## 1. What was measured

The original test results and later development results use different query sets.
Compare models **within** each table. Genre agreement is a weak similarity proxy.
The external PANNs encoder uses supervised pretraining on AudioSet, with unknown
overlap with these recordings. Our hybrid remains the selected local model from
the earlier development experiments.
''')
    code('''original = ROOT / json.loads((ROOT / "research/results/latest.json").read_text())["report"]
development = ROOT / json.loads((ROOT / "research/results/development_latest.json").read_text())["report"]
test = json.loads((original / "metrics.json").read_text())
dev = json.loads((development / "metrics.json").read_text())
lines = ["### Original test: 95 queries, 800-song gallery", "", "| Model | Genre P@10 |", "|---|---:|"]
for name in ("random_ranking", "untrained_cnn", "contrastive_cnn", "handcrafted"):
    lines.append(f"| {name.replace('_', ' ')} | {test['models'][name]['test']['precision_at_10']:.1%} |")
display(Markdown("\\n".join(lines)))
lines = ["### Development: 105 queries, 800-song gallery", "", "| Model | Genre P@10 | Genre mAP@10 |", "|---|---:|---:|"]
for label, name in (("Handcrafted", "standard"), ("Our CNN", "cnn_seed42"), ("Our hybrid", dev["selected"])):
    score = dev["validation_retrieval"][name]
    lines.append(f"| {label} | {score['precision_at_10']:.1%} | {score['map_at_10']:.3f} |")
pretrained_pointer = ROOT / "research/results/pretrained_latest.json"
if pretrained_pointer.exists():
    reference = ROOT / json.loads(pretrained_pointer.read_text())["report"]
    external = json.loads((reference / "metrics.json").read_text())["validation"]
    lines.append(f"| Frozen external PANNs | {external['precision_at_10']:.1%} | {external['map_at_10']:.3f} |")
display(Markdown("\\n".join(lines)))''')
    md('''## 2. Select a song and retrieve related recordings

Change `SONG_ID` or `MODEL` below and rerun the cell. Three prepared examples:

| Song | ID |
|---|---|
| Ariana Grande — 7 rings | `32m5suoC94ytD8Ed` |
| Galantis — Runaway (U I) | `mx2xyN8PtcCbQEg3` |
| Travis Tritt — It's A Great Day To Be Alive | `zxnP37GR45qisBes` |

Models: `hybrid`, `cnn`, `baseline`, or optional `pretrained`. These examples are
illustrations, not listening-study judgments. Live search uses a larger candidate
pool than the quantitative gallery. A high cosine score is not a probability.
''')
    code('''SONG_ID = "32m5suoC94ytD8Ed"
MODEL = "hybrid"

result = query(song=SONG_ID, model=MODEL, k=3, exclude_artist=True)
display(Markdown(f"### {result['query']['artist']} — {result['query']['title']}"))
print("Model:", MODEL, "| Same recording and artist group excluded")
lines = ["| Rank | Artist | Song | Cosine score |", "|---:|---|---|---:|"]
for rank, match in enumerate(result["matches"], 1):
    lines.append(f"| {rank} | {match['artist']} | {match['title']} | {match['cosine_similarity']:.3f} |")
display(Markdown("\\n".join(lines)))
print(result["score_note"])''')
    md('''## 3. Listen locally

Set `PLAY_AUDIO=True` to hear the query followed by the recommendations. Playback
uses the first eight seconds of each local excerpt. Clear these audio outputs
before sharing the notebook. The committed notebook contains no audio.
''')
    code('''PLAY_AUDIO = False
if PLAY_AUDIO:
    import soundfile as sf
    for track_id in [result["query"]["id"], *[m["id"] for m in result["matches"]]]:
        row = lookup[track_id]
        samples, rate = sf.read(row["resolved_audio_path"])
        print(row["artist"], "—", row["title"])
        display(Audio(samples[:8 * rate].T, rate=rate))
else:
    print("Playback disabled in this saved copy. Set PLAY_AUDIO=True locally to listen.")''')
    md('''## 4. Search using your own audio

Set a WAV/FLAC path below and rerun. The backend analyzes up to 30 seconds.
The CNN/hybrid/pretrained routes require at least five seconds. Source recording
hashes exclude a byte-identical library file from its own results.
''')
    code('''YOUR_AUDIO_PATH = None  # Example: Path("/absolute/path/to/song.flac")
if YOUR_AUDIO_PATH is not None:
    own_result = query(audio=Path(YOUR_AUDIO_PATH), model=MODEL, k=3)
    for i, match in enumerate(own_result["matches"], 1):
        print(f"{i}. {match['artist']} — {match['title']} ({match['cosine_similarity']:.3f})")
else:
    print("Set YOUR_AUDIO_PATH to run live inference on a local file.")''')
    md('''## 5. What remains unmeasured

- Real listener ratings are pending. The prepared blind exercise is in section 10
  of `LAB_NOTEBOOK.ipynb`.
- Genre labels are broad and noisy. They do not establish human similarity or DJ mixability.
- Later model choices use development data. They need independent follow-up.
- The original compressed-source clips are not verified lossless masters.

The project repository contains the executed lab notebook, frozen dataset IDs,
code hashes, recorded metrics, and presentation figures.
''')
    n.cells = cells
    n.metadata = {"kernelspec": {"display_name": "DJ Setlist Studio (.venv)", "language": "python", "name": "dj-setlist-studio"},
                  "language_info": {"name": "python", "version": "3.13"}}
    nbf.write(n, ROOT / "PRESENTATION_DEMO.ipynb")


if __name__ == "__main__": build()
