@echo off
setlocal
title MC6106 Mini Student Manager & ML Portal
cd /d "%~dp0"

echo ====================================================================
echo   MC6106 - MINI STUDENT MANAGER & ML LAB PORTAL
echo   Dataset: data\student_performance.csv (500 records, 11 attributes)
echo ====================================================================
echo.

where python >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Python is not installed or not added to PATH.
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Creating Python virtual environment...
    python -m venv .venv
)

echo [2/3] Installing Flask, NumPy, Pandas, Scikit-Learn, OpenPyXL...
".venv\Scripts\python.exe" -m pip install --upgrade pip --quiet
".venv\Scripts\python.exe" -m pip install -r requirements.txt --quiet

echo [3/3] Launching Mini Student Manager on http://127.0.0.1:5000 ...
start "" "http://127.0.0.1:5000"
".venv\Scripts\python.exe" app.py
pause
