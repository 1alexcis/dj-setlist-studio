"""Execute every lab-notebook cell using the repository's local Python kernel."""

import os
import argparse
from pathlib import Path
import subprocess
import sys

import nbformat
from nbclient import NotebookClient


ROOT = Path(__file__).resolve().parents[1]
prefix = ROOT / ".venv"
os.environ["JUPYTER_PATH"] = str(prefix / "share/jupyter") + os.pathsep + os.environ.get("JUPYTER_PATH", "")
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".venv/matplotlib-cache"))
os.environ.setdefault("JUPYTER_RUNTIME_DIR", str(prefix / "jupyter-runtime"))
os.environ.setdefault("IPYTHONDIR", str(prefix / "ipython"))
Path(os.environ["JUPYTER_RUNTIME_DIR"]).mkdir(parents=True, exist_ok=True)
subprocess.run([sys.executable, "-m", "ipykernel", "install", "--prefix", str(prefix), "--name", "dj-setlist-studio", "--display-name", "DJ Setlist Studio (.venv)"], check=True)
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--notebook", type=Path, default=ROOT / "LAB_NOTEBOOK.ipynb")
args = parser.parse_args()
path = args.notebook.resolve()
if path.parent != ROOT or path.suffix != ".ipynb":
    parser.error("Choose a notebook in the repository root")
notebook = nbformat.read(path, as_version=4)
NotebookClient(notebook, timeout=600, kernel_name="dj-setlist-studio", resources={"metadata": {"path": str(ROOT)}}).execute()
nbformat.write(notebook, path)
print(f"Executed {sum(cell.cell_type == 'code' for cell in notebook.cells)} code cells: {path}")
