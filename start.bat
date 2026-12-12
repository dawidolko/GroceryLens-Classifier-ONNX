@echo off
rem start.bat - starts the GroceryLens API on http://localhost:8000 (Windows).
rem
rem   start.bat          run in Docker (docker compose up --build)
rem   start.bat local    run without Docker in a .venv (python + uvicorn)
rem
rem The models from models\ are needed in both modes (see models\README.md).

cd /d "%~dp0"

if not exist models\model_info.json (
  echo No trained model in models\ yet - see models\README.md.
  exit /b 1
)

if /i "%~1"=="local" (
  if not exist .venv python -m venv .venv
  .venv\Scripts\pip install --quiet -r api\requirements.txt
  .venv\Scripts\uvicorn api.main:app --host 127.0.0.1 --port 8000
  exit /b
)

docker compose up --build
