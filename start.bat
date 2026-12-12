@echo off
rem start.bat uruchamia API GroceryLens pod adresem http://localhost:8000 (Windows).
rem
rem   start.bat          uruchomienie w Dockerze (docker compose up --build)
rem   start.bat local    uruchomienie bez Dockera w .venv (python + uvicorn)
rem
rem W obu trybach potrzebne sa modele w models\ (zob. models\README.md).

cd /d "%~dp0"

if not exist models\model_info.json (
  echo W models\ nie ma jeszcze wytrenowanego modelu - zob. models\README.md.
  exit /b 1
)

if /i "%~1"=="local" (
  if not exist .venv python -m venv .venv
  .venv\Scripts\pip install --quiet -r api\requirements.txt
  .venv\Scripts\uvicorn api.main:app --host 127.0.0.1 --port 8000
  exit /b
)

docker compose up --build
