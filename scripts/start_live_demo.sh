#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_dir"
if [[ ! -x .venv/bin/python ]]; then
  echo "Set up the research environment first: bash scripts/setup_research.sh"
  exit 1
fi
if ! command -v ffmpeg >/dev/null; then
  echo "Install ffmpeg to read uploaded audio files. On a Mac with Homebrew: brew install ffmpeg"
  exit 1
fi
exec .venv/bin/python research/live_demo.py --open "$@"
