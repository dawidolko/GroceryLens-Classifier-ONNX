@echo off
rem start.bat uruchamia API GroceryLens pod adresem http://localhost:8000 (Windows).
rem
rem   start.bat          uruchomienie w Dockerze (docker compose up --build)
rem   start.bat local    uruchomienie bez Dockera w .venv (Python 3.12 lub nowszy)
rem
rem Modele sa w repozytorium, w katalogu models. Ctrl+C zatrzymuje API.

cd /d "%~dp0"

if not exist models\model_info.json (
  echo W katalogu models nie ma modelu - zob. models\README.md.
  exit /b 1
)

if /i "%~1"=="local" goto local

where docker >nul 2>&1
if errorlevel 1 (
  echo Nie ma Dockera. Zainstaluj Docker Desktop albo uruchom: start.bat local
  exit /b 1
)
docker info >nul 2>&1
if errorlevel 1 (
  echo Docker nie dziala. Wlacz Docker Desktop, poczekaj az wstanie i uruchom skrypt jeszcze raz.
  exit /b 1
)
echo Dokumentacja API: http://localhost:8000/docs
docker compose up --build
exit /b %errorlevel%

:local
python -c "import sys; sys.exit(sys.version_info < (3, 12))"
if errorlevel 1 (
  echo Potrzebny jest Python 3.12 lub nowszy.
  exit /b 1
)
if not exist .venv python -m venv .venv
.venv\Scripts\python -m pip install --quiet -r api\requirements.txt
if errorlevel 1 exit /b 1
echo Dokumentacja API: http://localhost:8000/docs
.venv\Scripts\python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
exit /b %errorlevel%
