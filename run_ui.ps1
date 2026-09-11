<#
.SYNOPSIS
    Launches the Infudio Evidence Triage Web UI.
.DESCRIPTION
    Ensures the virtual environment is configured and starts the Infudio HTTP server
    at http://127.0.0.1:8765, opening your default web browser automatically.
#>
[CmdletBinding()]
param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ForwardArgs
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

Write-Host "===================================================" -ForegroundColor Cyan
Write-Host "    INFUDIO - Audio Intelligence for Investigators" -ForegroundColor Cyan
Write-Host "             Evidence Triage Web UI" -ForegroundColor Cyan
Write-Host "===================================================" -ForegroundColor Cyan
Write-Host ""

$venvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$venvInfudio = Join-Path $PSScriptRoot ".venv\Scripts\infudio.exe"

if (-not (Test-Path $venvPython)) {
    Write-Host "[!] Virtual environment not found (.venv)." -ForegroundColor Yellow
    Write-Host "[*] Running install setup..." -ForegroundColor Yellow
    & python -m venv .venv
    & ".\.venv\Scripts\python.exe" -m pip install --upgrade pip
    & ".\.venv\Scripts\pip.exe" install -e .
}

Write-Host "[*] Launching Infudio Web UI at http://127.0.0.1:8765..." -ForegroundColor Green
Write-Host "[*] Press Ctrl+C in this console to terminate the server." -ForegroundColor Gray
Write-Host ""

if (Test-Path $venvInfudio) {
    & $venvInfudio serve @ForwardArgs
} else {
    & $venvPython -c "import sys, infudio.cli; sys.argv=['infudio', 'serve'] + sys.argv[1:]; infudio.cli.main()" @ForwardArgs
}