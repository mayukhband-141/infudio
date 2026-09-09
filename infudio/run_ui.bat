@echo off
setlocal enabledelayedexpansion
title Infudio Evidence Triage UI
cd /d "%~dp0"

echo ===================================================
echo     INFUDIO - Audio Intelligence for Investigators
echo              Evidence Triage Web UI
echo ===================================================
echo.

if not exist ".venv\Scripts\python.exe" (
    echo [!] Virtual environment not found (.venv)
    echo [*] Running first-time setup...
    call install.bat --nopause
    if errorlevel 1 (
        echo [!] Setup failed. Please check your Python installation.
        pause
        exit /b 1
    )
)

echo [*] Starting Infudio UI server on http://127.0.0.1:8765 ...
echo [*] A browser window will open automatically.
echo [*] Press Ctrl+C in this window to stop the server.
echo.

if exist ".venv\Scripts\infudio.exe" (
    .venv\Scripts\infudio.exe serve %*
) else (
    .venv\Scripts\python -c "import sys, infudio.cli; sys.argv=['infudio', 'serve'] + sys.argv[1:]; infudio.cli.main()" %*
)

if errorlevel 1 (
    echo.
    echo [!] Server exited with an error.
    pause
)