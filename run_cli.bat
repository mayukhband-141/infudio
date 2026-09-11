@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [!] Virtual environment not found. Running setup...
    call install.bat --nopause
    if errorlevel 1 exit /b 1
)

if "%~1"=="" (
    echo ===================================================
    echo     INFUDIO CLI - Audio Intelligence Engine
    echo ===================================================
    echo.
    if exist ".venv\Scripts\infudio.exe" (
        .venv\Scripts\infudio.exe --help
    ) else (
        .venv\Scripts\python -c "import sys, infudio.cli; sys.argv=['infudio'] + sys.argv[1:]; infudio.cli.main()" --help
    )
    echo.
    echo Usage examples:
    echo   run_cli.bat triage path\to\evidence.wav
    echo   run_cli.bat detect path\to\evidence.wav --scorer mad
    echo   run_cli.bat describe path\to\evidence.wav
    echo   run_cli.bat serve
    echo.
    pause
    exit /b 0
)

if exist ".venv\Scripts\infudio.exe" (
    .venv\Scripts\infudio.exe %*
) else (
    .venv\Scripts\python -c "import sys, infudio.cli; sys.argv=['infudio'] + sys.argv[1:]; infudio.cli.main()" %*
)