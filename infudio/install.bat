@echo off
setlocal
title Infudio - Environment Setup
cd /d "%~dp0"

echo ===================================================
echo       INFUDIO - Environment Setup / Installation
echo ===================================================
echo.

where python >nul 2>nul
if errorlevel 1 (
    echo [!] ERROR: Python is not found in PATH!
    echo     Please install Python 3.10+ and make sure to check "Add Python to PATH".
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo [*] Creating virtual environment (.venv)...
    python -m venv .venv
    if errorlevel 1 (
        echo [!] Failed to create virtual environment.
        pause
        exit /b 1
    )
    echo [*] Virtual environment created successfully.
) else (
    echo [*] Virtual environment already exists.
)

echo [*] Upgrading pip and installing Infudio...
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\pip install -e .

if errorlevel 1 (
    echo [!] Installation failed.
    pause
    exit /b 1
)

echo.
echo ===================================================
echo [v] Setup complete!
echo     You can now double-click "run_ui.bat" to start the UI.
echo ===================================================
echo.
if not "%1"=="--nopause" pause