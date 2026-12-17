@echo off
REM run_app.bat - start the web app locally on Windows.
REM Open http://localhost:8000 in the browser afterwards. Ctrl+C to stop.
REM Optional: set MODEL_PATH=path\to\generator.pt   before running.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo [error] .venv not found. Create it and install requirements first.
    pause
    exit /b 1
)
echo Starting server at http://localhost:8000  (API docs: http://localhost:8000/docs)
".venv\Scripts\python.exe" -m uvicorn app.main:app --host 127.0.0.1 --port 8000
pause
