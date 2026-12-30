#!/usr/bin/env bash
: <<'DOC'
start.sh uruchamia API GroceryLens pod adresem http://localhost:8000.

  ./start.sh          uruchomienie w Dockerze (docker compose up --build)
  ./start.sh local    uruchomienie bez Dockera w .venv (Python 3.12 lub nowszy)

Modele są w repozytorium, w katalogu models/. Ctrl+C zatrzymuje API.
DOC
set -euo pipefail
cd "$(dirname "$0")"

stop() {
  echo "$1" >&2
  exit 1
}

[ -f models/model_info.json ] || stop "W models/ nie ma modelu - zob. models/README.md."

if [ "${1:-docker}" = "local" ]; then
  python3 -c "import sys; sys.exit(sys.version_info < (3, 12))" || stop "Potrzebny jest Python 3.12 lub nowszy."
  [ -d .venv ] || python3 -m venv .venv
  .venv/bin/python -m pip install --quiet -r api/requirements.txt
  echo "Dokumentacja API: http://localhost:8000/docs"
  exec .venv/bin/python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
fi

command -v docker > /dev/null || stop "Nie ma Dockera. Zainstaluj Docker Desktop albo uruchom: ./start.sh local"
docker info > /dev/null 2>&1 || stop "Docker nie działa. Włącz Docker Desktop, poczekaj aż wstanie i uruchom skrypt jeszcze raz."
echo "Dokumentacja API: http://localhost:8000/docs"
exec docker compose up --build
