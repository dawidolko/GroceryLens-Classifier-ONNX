#!/usr/bin/env bash
: <<'DOC'
start.sh uruchamia API GroceryLens pod adresem http://localhost:8000.

  ./start.sh          uruchomienie w Dockerze (docker compose up --build)
  ./start.sh local    uruchomienie bez Dockera w .venv (python3 + uvicorn)

W obu trybach potrzebne są modele w models/ (zob. models/README.md).
DOC
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -f models/model_info.json ]; then
  echo "W models/ nie ma jeszcze wytrenowanego modelu - zob. models/README.md." >&2
  exit 1
fi

if [ "${1:-docker}" = "local" ]; then
  [ -d .venv ] || python3 -m venv .venv
  .venv/bin/pip install --quiet -r api/requirements.txt
  exec .venv/bin/uvicorn api.main:app --host 127.0.0.1 --port 8000
fi

exec docker compose up --build
