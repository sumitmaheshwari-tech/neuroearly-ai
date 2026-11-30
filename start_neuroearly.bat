@echo off
echo ===================================================================
echo   NeuroEarly AI - Multimodal Early Neurological Detection Engine
echo   Launching isolated Backend (.venv) and Frontend (node_modules)
echo ===================================================================

start "NeuroEarly FastAPI Backend (Port 8000)" cmd /k "cd /d %~dp0backend && .\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000"
start "NeuroEarly Next.js Frontend (Port 3000)" cmd /k "cd /d %~dp0frontend && "C:\Program Files\nodejs\npm.cmd" run dev"

echo.
echo Both servers are starting! Open http://localhost:3000 in your browser.
