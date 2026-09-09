# Infudio CLI Reference

The console command is `infudio` (installed via `pip install -e .`). Every command
accepts a WAV file, and multi-channel WAVs are down-mixed to mono automatically.

```
usage: infudio [-h] {detect,env,locate,features,describe,plot,synth,listen} ...
```

## Global help

```
infudio --help          # list subcommands
infudio <cmd> --help    # flags for one command
```

## `triage` — unified evidence triage report for investigators

```bash
infudio triage FILE [--z-thresh N] [--min-gap S] [--min-boost-db DB] [--json] [--export DOSSIER.md]
```

Performs an all-in-one forensic triage of an audio file:
- Computes SHA-256 chain-of-custody checksum and file metadata
- Discovers anomalous acoustic moments, classified by acoustic profile (clicks, snaps, thumps, bursts)
- Detects environmental ambient tones and harmonic motor/mains signatures
- Measures sound direction of arrival (DOA) if multi-channel stereo
- Outputs a high-visibility terminal investigation report
- Exports a complete Markdown case dossier via `--export DOSSIER.md`
- Outputs machine-readable structured JSON via `--json`

---

## `audit` — forensic integrity, tampering, and splice detection

```bash
infudio audit FILE [--json]
```

Analyzes an audio recording for digital artifacts and editing cuts:
- **Sample clipping & overdrive**: calculates clipped sample count and percentage.
- **Micro-splices & cuts**: detects wideband phase discontinuities and abnormal spectral flux at edit boundaries.
- **Artificial dropouts**: detects digital zero-padding or muted cuts where background ambiance drops out unnaturally.
- **DC baseline step jumps**: detects DC offset drift from equipment or editing changes.
- **Integrity Score (0-100)**: generates an overall forensic authenticity rating.

---

## `vad` — voice activity and dialogue detection

```bash
infudio vad FILE [--json]
```

Extracts human speech and dialogue segments from recordings:
- Analyzes speech-band energy (300 Hz - 3,400 Hz), spectral flatness, and dynamic noise floor.
- Reports total dialogue time, speech percentage, and individual segment timestamps with confidence ratings.

---

## `compare` — forensic acoustic comparison between two files

```bash
infudio compare FILE1 FILE2 [--json]
```

Performs a differential forensic analysis between a reference recording and a comparison recording:
- **Cross-correlation time alignment**: determines time delay/lag between recordings.
- **RMS Level Delta**: quantifies volume difference in dB.
- **Acoustic scene similarity score**: 0-100 rating of environmental match.
- **Stationary tone differential**: surfaces new, shared, or vanished background frequencies (e.g. motor hums, HVAC).

---

## `enhance` — forensic audio filtering and noise suppression

```bash
infudio enhance INPUT OUTPUT [--preset {speech,clarity,rumble_cut,hiss_cut,notch50,notch60,denoise_only}]
                             [--denoise-db DB] [--no-norm]
```

Applies CPU-only forensic signal enhancement designed for wiretaps, hidden body microphones, and surveillance evidence:
- **`speech`**: Voice isolation bandpass (300–3,400 Hz) + spectral noise subtraction + peak normalization.
- **`clarity`**: Wide vocal clarity (200–4,800 Hz) with mild background suppression.
- **`rumble_cut`**: Highpass filter at 100 Hz eliminating wind, handling friction, and vehicle rumble.
- **`hiss_cut`**: Lowpass filter at 4,000 Hz eliminating preamp hiss and RF noise.
- **`notch50` / `notch60`**: Precise multi-harmonic IIR notch filters eliminating electrical power grid hum (50 Hz or 60 Hz + harmonics).
- **`denoise_only`**: Adaptive spectral subtraction noise reduction estimating noise floor from quiet intervals.

---

## `batch` — multi-file surveillance batch triage

```bash
infudio batch DIRECTORY [--export DOSSIER.md] [--threshold N] [--recursive] [--json]
```

Scans an entire directory of surveillance recordings (e.g. bodycam dumps, wiretap folders, audio recorder SD cards):
- Triages every audio file (`.wav`, `.mp3`, `.flac`, `.ogg`, `.m4a`, `.aac`).
- Computes SHA-256 cryptographic hashes for chain of custody.
- Computes forensic integrity, voice activity ratio, and anomalous event counts.
- Automatically classifies priority into **HIGH** (tampering or voice + anomalies), **MEDIUM** (notable speech or anomalies), and **LOW** (ambient background).
- Exports a complete Master Case Dossier Markdown report ready for court or case management.

---

## `classify` — identify probable physical sounds & candidate rankings

```bash
infudio classify FILE [--json]
```

Extracts attack, decay, spectral centroid, and crest factor for every anomalous acoustic event and maps it against a calibrated forensic sound taxonomy:
- Identifies door latches, deadbolts, cabinet clicks, footsteps, slams, glass shattering, keys, and dialogue.
- Ranks candidate sound interpretations with confidence percentages.

---

## `scenario` — reconstruct physical timeline scenario & competing hypotheses

```bash
infudio scenario FILE [--model MODEL] [--deterministic] [--export SCENARIO.md] [--json]
```

Reconstructs the full investigative narrative of what occurred in the recorded space:
- **Executive Incident Summary**: High-level synopsis of the acoustic scene.
- **Primary Investigative Hypothesis**: The most probable chronological explanation.
- **Competing Alternative Hypotheses**: Critical alternative explanations to eliminate confirmation bias.
- **Chronological Action Ledger**: Step-by-step physical actions with timestamps and confidence ratings.
- **Recommended Investigative Leads**: Concrete follow-up actions (CCTV, keycards, phone records).
- Operates 100% offline via the built-in deterministic heuristic rule engine, or via local Ollama (`gemma3:4b`).

---

## `detect` — detect anomalous events and stable tones

```
infudio detect FILE [--z-thresh N] [--min-gap S] [--min-boost-db DB]
                   [--scorer {z,mad,rolling,mahalanobis,forest,lof}]
                   [--save-baseline FILE] [--load-baseline FILE]
                   [--window N] [--history N] [--refit N] [--seed N]
```

Prints file metadata, a table of detected events, and stable tones.

| Flag | Default | Description |
| --- | --- | --- |
| `--z-thresh` | 4.0 | Anomaly score threshold to flag a frame |
| `--min-gap` | 0.5 | Seconds a signal must stay low before an event closes |
| `--min-boost-db` | 9.0 | Minimum loudness boost over baseline (dB) |
| `--scorer` | `z` | `z` = adaptive z-score, `mad` = median-absolute-deviation, `rolling` = fixed-window z-score, `mahalanobis` = online covariance distance, `forest` = streaming IsolationForest, `lof` = streaming Local Outlier Factor |
| `--save-baseline` | — | Save learned baseline state to a JSON file |
| `--load-baseline` | — | Load pre-trained baseline state from a JSON file |
| `--window` | 128 | Buffer window for `mad` / `rolling` (frames) |
| `--history` | 400 | Training window for `forest` / `lof` (frames) |
| `--refit` | 30 | Refit cadence for `forest` / `lof` (frames) |
| `--seed` | 0 | Random seed for ML scorers |

`forest` and `lof` need the `ml` extra (scikit-learn). `mahalanobis` runs with pure NumPy.

Event kinds reported: `click` (short transient <60ms), `snap` (crisp high/airy burst),
`thump` (short low-frequency impact), `whistle` (tonal chirp), `hiss` (high-frequency noise),
`rumble` (sustained low-frequency vibration), `burst` (general transient), `tail` (flushed on close).

---

## `env` — find stable environmental tones and harmonic series

```
infudio env FILE [--min-prominence DB] [--stable-tol TOL]
```

Prints a table of tones (frequency, level, stability, band) and any detected harmonic series ($f_0$ + overtones).

| Flag | Default | Description |
| --- | --- | --- |
| `--min-prominence` | 6.0 | Spectral peak prominence required (dB) |
| `--stable-tol` | 0.05 | Max frequency jitter tolerated (relative) |

---

## `locate` — estimate direction of arrival from two channels

```
infudio locate FILE1 [FILE2] [--sr N] [--spacing M] [--ref DEG]
```

Accepts either a single multi-channel (stereo) WAV file, or two mono WAV files.
Prints `delay_s` (inter-channel delay) and `azimuth_deg`.

| Flag | Default | Description |
| --- | --- | --- |
| `--sr` | 48000 | Sample rate of the files |
| `--spacing` | 0.15 | Mic spacing in meters |
| `--ref` | 0.0 | Reference azimuth (deg) |

---

## `view` — render an ASCII / Unicode spectrogram in the terminal

```
infudio view FILE [--width W] [--height H] [--ascii]
```

Renders a full audio spectrogram and 8-band energy meter directly in PowerShell or terminal without opening GUI windows.

| Flag | Default | Description |
| --- | --- | --- |
| `--width` | 70 | Number of time columns |
| `--height` | 16 | Number of frequency rows |
| `--ascii` | off | Use plain ASCII characters instead of Unicode blocks |

---

## `features` — dump per-frame audio features

```
infudio features FILE [--summary] [--json OUT.json]
```

With no flags, prints a per-feature aggregate table (mean/std/min/max over all
frames). `--summary` forces that table; `--json` writes the full per-frame matrix.

| Flag | Default | Description |
| --- | --- | --- |
| `--summary` | off | Print the aggregate feature table |
| `--json` | — | Write full feature matrix to a JSON file |

Features exported: `bands_db`, `mfcc`, `spectral_contrast`, `centroid`, `spread`,
`rolloff`, `flatness`, `flux`, `zcr`, `onset_strength`, `rms_frame_db`.

---

## `describe` — natural-language description via Ollama

```
infudio describe FILE? [--model NAME] [--endpoint URL] [--live]
                       [--seconds S] [--sr N] [--chunk S] [--report-every S]
                       [--device N]
                       [--z-thresh N] [--min-gap S] [--min-boost-db DB]
                       [--min-prominence DB]
```

Sends a compact feature/event/tones summary to a local Ollama model and prints a
few sentences describing the recording. With `--live` it streams the microphone,
accumulates audio, and emits a fresh description every `--report-every` seconds.

| Flag | Default | Description |
| --- | --- | --- |
| `--model` | auto | Ollama model (auto-picks a local one, or `gemma3:4b`) |
| `--endpoint` | `$INFUDIO_OLLAMA_ENDPOINT` or `http://localhost:11434` | Ollama server |
| `--live` | off | Stream mic audio and describe it periodically |
| `--seconds` | run until Ctrl+C | Capture duration when `--live` |
| `--sr` | 48000 | Sample rate when `--live` |
| `--chunk` | 4.0 | Capture buffer (seconds) when `--live` |
| `--report-every` | 20.0 | Seconds of audio between descriptions when `--live` |
| `--device` | default | sounddevice input index when `--live` |
| `--z-thresh` | 4.0 | Event detection threshold |
| `--min-gap` | 0.5 | Event min gap |
| `--min-boost-db` | 9.0 | Event min loudness boost |
| `--min-prominence` | 6.0 | Tone peak prominence |

Requires a running Ollama server and an installed model:

```bash
ollama pull gemma3:4b
infudio describe recording.wav
infudio describe --live --report-every 20
```

---

## `plot` — render a feature visualization

```
infudio plot FILE [--output X.png] [--show]
```

Writes a 5-panel PNG (waveform, spectrogram, band power, MFCC heatmap, RMS/onset
envelope). Default output name is `<file-basename>.png`.

| Flag | Default | Description |
| --- | --- | --- |
| `--output` | `<basename>.png` | Output PNG path |
| `--show` | off | Open the plot in a window instead |

---

## `synth` — synthesize a test signal

```
infudio synth OUT.wav [--sr N] [--duration S] [--amp A]
                      [--kind {tone,noise,sweep}] [--freq HZ]
                      [--f0 HZ] [--f1 HZ]
```

| Flag | Default | Description |
| --- | --- | --- |
| `--sr` | 44100 | Sample rate |
| `--duration` | 2.0 | Length in seconds |
| `--amp` | 0.5 | Amplitude |
| `--kind` | `tone` | `tone`, `noise`, or `sweep` |
| `--freq` | 1000.0 | Tone frequency (kind=tone) |
| `--f0` | 200.0 | Sweep start (kind=sweep) |
| `--f1` | 4000.0 | Sweep end (kind=sweep) |

---

## `listen` — live microphone anomaly detection

```
infudio listen [--seconds N] [--sr N] [--chunk S] [--channels N]
               [--device N] [--devices] [--json] [--z-thresh N] [--min-gap S]
               [--min-boost-db DB]
```

Streams microphone audio through the same feature→detector pipeline and prints
events with elapsed timestamps. Also warns on very low or very high input levels.
Press Ctrl+C to stop. With `--json`, machine-readable JSON-lines are emitted
(one object per event / level change) instead of prose, e.g.:

```
{"type":"event","kind":"burst","start":0.5,"end":0.9,"delay":1.2,"peak_loudness_db":-6.0,"loudness_boost_db":12.0,"dominant_bands":[{"name":"air","z":6.1}]}
```

| Flag | Default | Description |
| --- | --- | --- |
| `--seconds` | run until Ctrl+C | Stop after N seconds |
| `--sr` | 48000 | Sample rate |
| `--chunk` | 1.0 | Analysis chunk size (seconds) |
| `--channels` | 1 | Input channels |
| `--device` | default | sounddevice input device index |
| `--devices` | off | List available input devices and exit |
| `--json` | off | Emit JSON-lines instead of prose |
| `--save-baseline` | — | Save learned baseline state to a JSON file |
| `--load-baseline` | — | Load pre-trained baseline state from a JSON file |
| `--z-thresh` | 4.0 | Event detection threshold |
| `--min-gap` | 0.5 | Event min gap |
| `--min-boost-db` | 9.0 | Event min loudness boost |
