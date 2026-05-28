#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if [[ ! -x "./venv/bin/python" ]]; then
  echo "[ERROR] venv python not found at ./venv/bin/python"
  echo "Create it with:"
  echo "  python3 -m venv venv"
  echo "  ./venv/bin/python -m pip install -r requirements.txt"
  exit 1
fi

exec ./venv/bin/python engine.py "$@"
