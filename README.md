# infudio

[![CI](https://github.com/mayukhband-141/infudio/actions/workflows/ci.yml/badge.svg)](https://github.com/mayukhband-141/infudio/actions/workflows/ci.yml)

Audio intelligence toolkit: anomalous event detection, environmental heartbeat
analysis, sound localization, feature extraction, and natural-language
description of audio recordings.

## What it does

For any audio recording (or a live microphone feed), `infudio`:

- **Detects anomalous events** — bursts, snaps, thumps, tails — with timing, loudness, and dominant frequency bands.
- **Identifies stable environmental tones** (e.g. a 440 Hz mains/appliance hum).
- **Extracts a rich per-frame feature set** — 8-band power, 13 MFCCs, spectral contrast, centroid/spread/rolloff/flatness/flux, zero-crossing rate, onset strength, RMS.
- **Locates sound source direction** from a two-mic recording (GCC-PHAT + azimuth).
- **Evidence Triage Web UI** — interactive browser-based dashboard with interactive waveforms, anomaly timeline, DOA radar, environmental tone spectrum, audio playback, and LLM case debriefs.
- **Describes a recording in natural language** locally via [Ollama](https://ollama.com/).
- **Renders visualizations** (waveform, spectrogram, band power, MFCC, envelope).

## Quick Start (One-Click Launchers)

### Windows (Double-Click)
- **Launch Web UI**: Double-click `run_ui.bat` (or run `./run_ui.ps1` in PowerShell). It automatically sets up the environment and opens `http://127.0.0.1:8765` in your browser.
- **Run CLI**: `run_cli.bat triage evidence.wav` or double-click `run_cli.bat` for help.
- **First-time Setup**: Run `install.bat`.

### Linux / macOS
- **Launch Web UI**: `./run_ui.sh`
- **First-time Setup**: `./install.sh`

---

## Install (Manual)

Requires Python >= 3.10.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -e ".[dev,ml]"
```

The `ml` extra pulls scikit-learn for the IsolationForest scorer. Live capture uses
`sounddevice` (bundled); it needs a working audio backend on your machine.

### Ollama (optional, for `describe`)

```bash
ollama pull gemma3:4b   # or any local model
```

`infudio describe` auto-detects a local model, or pass `--model`.

## Commands

All commands take a WAV path (multi-channel WAVs are down-mixed to mono automatically).

| Command | Description |
| --- | --- |
| `infudio serve [--port 8765]` | Launch the Evidence Triage web UI in your browser |
| `infudio triage FILE [--export D.md] [--json]` | Unified terminal triage report with SHA-256 and dossier export |
| `infudio audit FILE [--json]` | Forensic integrity, splice detection, and tampering score |
| `infudio vad FILE [--json]` | Voice activity and human dialogue detection |
| `infudio compare F1 F2 [--json]` | Forensic acoustic differential between two recordings |
| `infudio enhance IN OUT [--preset speech]` | Forensic filtering, speech isolation & noise reduction |
| `infudio batch DIR [--export D.md]` | Multi-file surveillance folder triage & master dossier |
| `infudio classify FILE [--json]` | Identify probable physical sounds & candidate rankings |
| `infudio scenario FILE [--export S.md]` | Reconstruct physical timeline scenario & competing hypotheses |
| `infudio detect FILE` | Detect anomalous events + stable tones in a file |
| `infudio env FILE` | Find stable environmental tones + harmonic series |
| `infudio locate F1 [F2]` | Estimate azimuth from one stereo file or two mono files |
| `infudio view FILE` | Render an instant ASCII/Unicode spectrogram in the terminal |
| `infudio features FILE [--summary] [--json out.json]` | Dump per-frame features |
| `infudio describe FILE [--model ...]` | Natural-language summary via Ollama |
| `infudio describe --live` | Stream the mic and describe it periodically via Ollama |
| `infudio plot FILE [--output x.png] [--show]` | Render a feature visualization PNG |
| `infudio synth OUT.wav [...]` | Synthesize a test signal |
| `infudio listen [...]` | Live microphone anomaly detection |
| `infudio listen --json` | Same, but emit JSON-lines (events + level changes) |

### Examples

```bash
# Full evidence triage report with SHA-256 and Markdown dossier export
infudio triage recording.wav --export Case-Dossier.md

# Detect events in a recording
infudio detect recording.wav --z-thresh 3.0

# Save and load pre-trained acoustic baselines
infudio detect background.wav --save-baseline baseline.json
infudio detect recording.wav --load-baseline baseline.json

# Use scorers: mahalanobis (online covariance), forest, lof, mad, rolling, or z
infudio detect recording.wav --scorer mahalanobis
infudio detect recording.wav --scorer forest
infudio detect recording.wav --scorer lof
infudio detect recording.wav --scorer mad --window 100

# View terminal spectrogram directly in the console
infudio view recording.wav

# Locate sound direction from stereo or two mono files
infudio locate stereo.wav
infudio locate left.wav right.wav

# Dump a feature summary table
infudio features recording.wav --summary

# Dump the full per-frame feature matrix to JSON (ready to feed an LLM/ML)
infudio features recording.wav --json features.json

# Ask Ollama what's happening in the recording
infudio describe recording.wav

# Describe the live microphone every 20s via Ollama
infudio describe --live --report-every 20

# Render the feature visualization
infudio plot recording.wav --output recording.png

# Listen to the microphone and print events in real time (10 seconds)
infudio listen --seconds 10 --sr 48000

# Pipe machine-readable events to another tool
infudio listen --seconds 10 --json | jq
```

## Pipeline

```
audio (file or mic)
   │  read_wav / iter_live_chunks
   ▼
FeatureExtractor (per STFT frame @ sr/hop)
   ├─ bands_db     8 power bands (sub…air) dB
   ├─ mfcc         13 MFCC coefficients
   ├─ spectral_contrast   7 bands
   ├─ centroid / spread / rolloff / flatness / flux
   ├─ zcr          zero-crossing rate
   ├─ onset_strength
   └─ rms_frame_db
   │
   ├─► EventDetector (scorer: z | mad | rolling | forest | lof)
   │      └─► anomalous events (burst/snap/thump/tail) → live: JSON-lines or prose
   ├─► EnvironmentAnalyzer ──► stable tones
   ├─► describe ──► Ollama ──► natural-language summary   (file + --live)
   └─► plot ──► PNG visualization
```

All consumers read features straight from a single `FeatureExtractor.compute`
pass over the audio, so `detect`, `describe`, `plot`, and `listen` share the same
DSP features rather than computing them independently.

## Tests

```bash
pytest
```

## Docker

Build and run with [Ollama](https://ollama.com/) sidecar for `describe`:

```bash
docker compose up --build
# run a command in the app container:
docker compose run --rm infudio detect /data/recording.wav
docker compose run --rm infudio describe /data/recording.wav
```

The compose file mounts `./data` into the container for your audio files and
starts an Ollama sidecar with a healthcheck, so `describe` works out of the box.
Note the containerized build can't access the host microphone for `listen`.

## Documentation

- [Architecture](docs/architecture.md) — design, modules, and algorithms
- [CLI reference](docs/cli.md) — every command and flag
- [Development log](docs/development-log.md) — what was built and why, by day

