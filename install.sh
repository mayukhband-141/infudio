#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"

if [ ! -d ".venv" ]; then
    echo "[*] Creating virtual environment (.venv)..."
    python3 -m venv .venv
fi

echo "[*] Upgrading pip and installing Infudio..."
.venv/bin/python -m pip install --upgrade pip
.venv/bin/pip install -e .
echo "[v] Setup complete! Run ./run_ui.sh to start."