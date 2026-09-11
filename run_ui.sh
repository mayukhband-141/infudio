#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"

if [ ! -f ".venv/bin/python" ]; then
    echo "[!] Virtual environment not found. Running install.sh..."
    bash ./install.sh
fi

echo "[*] Launching Infudio Evidence Triage UI..."
.venv/bin/python -m infudio.cli serve "$@"