#!/usr/bin/env bash
: <<'DOC'
start.sh - starts the GroceryLens API on http://localhost:8000.

  ./start.sh          run in Docker (docker compose up --build)
  ./start.sh local    run without Docker in a .venv (python3 + uvicorn)

The models from models/ are needed in both modes (see models/README.md).
DOC
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -f models/model_info.json ]; then
  echo "No trained model in models/ yet - see models/README.md." >&2
  exit 1
fi

if [ "${1:-docker}" = "local" ]; then
  [ -d .venv ] || python3 -m venv .venv
  .venv/bin/pip install --quiet -r api/requirements.txt
  exec .venv/bin/uvicorn api.main:app --host 127.0.0.1 --port 8000
fi

exec docker compose up --build
