@echo off
title RetentionIQ — Causal Uplift & MLOps Launcher
cd /d "G:\My Drive\Project\02-ai-and-data\retention-iq-mlops"

set VENV_PY=%LOCALAPPDATA%\retention-iq-venv\Scripts\python.exe

if not exist "%VENV_PY%" (
    echo [RetentionIQ] Membuat virtual environment di %LOCALAPPDATA%\retention-iq-venv ...
    python -m venv "%LOCALAPPDATA%\retention-iq-venv"
    "%VENV_PY%" -m pip install --upgrade pip
    "%VENV_PY%" -m pip install -r requirements.txt
)

if not exist "artifacts\retention_iq_bundle.joblib" (
    echo [RetentionIQ] Melatih model Uplift & mencatat ke MLflow...
    "%VENV_PY%" -m src.train_uplift
)

echo [RetentionIQ] Menyalakan FastAPI (Port 8001) & Streamlit Dashboard (Port 8501)...
start "RetentionIQ FastAPI" cmd /k ""%VENV_PY%" -m uvicorn api.main:app --host 127.0.0.1 --port 8001"
timeout /t 3 /nobreak >nul
start "" "http://localhost:8501"
"%VENV_PY%" -m streamlit run dashboard/app.py --server.port 8501
pause
