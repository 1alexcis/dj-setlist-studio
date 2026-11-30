#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
python3 -c 'import sys; assert sys.version_info >= (3, 12), "Please install Python 3.12 or newer first"'
python3 -m venv .venv
.venv/bin/python -m pip install -r research/requirements-model.txt
.venv/bin/python -m ipykernel install --prefix .venv --name dj-setlist-studio --display-name 'DJ Setlist Studio (.venv)'
printf '\nReady. Open LAB_NOTEBOOK.ipynb in VS Code and select DJ Setlist Studio (.venv).\n'
