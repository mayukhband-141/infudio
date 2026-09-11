# Infudio Architecture

This document describes the design, modules, and algorithms underpinning Infudio,
an audio intelligence toolkit for anomalous event detection, environmental
heartbeat analysis, sound localization, feature extraction, and natural-language
description of audio.

## Overview

Infudio processes audio (from a WAV file or a live microphone stream) through a
DSP pipeline that produces a rich per-frame feature representation, then applies
streaming detectors and analyzers to that representation. Outputs include events,
tones, feature matrices, plots, and (optionally) natural-language descriptions via
a local LLM.

```
audio (file or mic)
   │  read_wav / iter_live_chunks
   ▼
FeatureExtractor (per STFT frame @ sr/hop)
   ├─ bands_db      8 power bands (sub … air) in dB
   ├─ mfcc          13 MFCC coefficients
   ├─ spectral_contrast   7 bands
   ├─ centroid / spread / rolloff / flatness / flux
   ├─ zcr           zero-crossing rate
   ├─ onset_strength
   └─ rms_frame_db
   │
   ├─► EventDetector ──► anomalous events (burst/snap/thump/tail)
   ├─► EnvironmentAnalyzer ──► stable tones
   ├─► describe ──► Ollama ──► natural-language summary
   └─► plot ──► PNG visualization
```

## Module map

| Module | Responsibility |
| --- | --- |
| `audio_io` | WAV/audio read/write, multi-channel extraction, chunk iteration, live mic capture via sounddevice |
| `features` | STFT, band power, spectral stats, MFCC, deltas, spectral contrast, ZCR, onset |
| `baseline` | Adaptive (EMA) running baseline of per-frame band features with save/load persistence |
| `scorers` | Anomaly scorers: `ZScoreScorer`, `MADScorer`, `RollingZScorer`, `MahalanobisScorer`, `ForestScorer` (IsolationForest), `LOFScorer`, plus a `build_scorer` registry |
| `detect` | `EventDetector` — turns scorer output into time-bounded events with semantic categorization (`click`, `snap`, `thump`, `whistle`, `hiss`, `rumble`, `burst`) |
| `environment` | `EnvironmentAnalyzer` — finds stable spectral tones and harmonic series ($f_0$ + overtones) |
| `localize` | GCC-PHAT time delay, azimuth estimation, distance ratio for stereo or two-channel audio |
| `analyze` | Orchestrates file/signal analysis end-to-end; provides `AudioAnalyzer` facade |
| `describe` | Builds a compact feature/event prompt and queries Ollama |
| `plot` | Renders multi-panel feature visualizations with matplotlib |
| `terminal_view` | Renders instant ASCII/Unicode spectrograms and band energy meters in the terminal |
| `listen` | `LiveListener` — streaming detection on a live mic feed |
| `synth` | Test-signal synthesis (sine, sweep, noise, burst) |
| `cli` | Argument parser + command dispatch |

## Feature extraction

`FeatureExtractor` (in `features.py`) computes a frame-wise representation using a
short-time Fourier transform (Hann window, `n_fft=2048`, `hop=512`). Frame rate is
`sr / hop` (~86 Hz at 44.1 kHz).

Per frame it produces:

- **Band power** (`bands_db`) — 8 bands with the split points:

  | Band | Range |
  | --- | --- |
  | sub | 20–60 Hz |
  | bass | 60–120 Hz |
  | low_mid | 120–250 Hz |
  | mid | 250–500 Hz |
  | high_mid | 500–2000 Hz |
  | presence | 2000–4000 Hz |
  | brilliance | 4000–8000 Hz |
  | air | 8000–16000 Hz |

- **Spectral statistics** — centroid, spread, rolloff (85% energy), flatness, flux.
- **MFCCs** — 13 coefficients from a 40-band mel filterbank via `scipy.fft.dct`.
- **Spectral contrast** — 7 bands, peak-vs-valley contrast per octave band.
- **Zero-crossing rate** (`zcr`) — time-domain, per frame.
- **Onset strength** — rectified half-wave of spectral flux, smoothed with a leaky
  integrator (IIR `1/(1-0.9z⁻¹)`).
- **RMS** — global (`rms_db`) and per-frame (`rms_frame_db`).

`FeatureExtractor.summary(x)` returns aggregate min/mean/max/std per feature across
all frames, used for compact reporting and LLM prompting.

## Event detection

Two layers: a running baseline/scorer and a state machine that groups anomalous
frames into human-meaningful events.

### Adaptive baseline (`baseline.py`)

`AdaptiveBaseline` maintains per-band running mean and variance (Welford-style EMA).
During the first `warmup` (default 40) frames it decays as `1/(count+1)`; afterwards
it decays with a fixed `alpha=0.04`, so the baseline tracks slow changes but stays
blind to short transients. `std()` is floored at `min_std=1.0` to avoid divide-by-zero
on flat signals. `score()` returns the normalized z-score `(x - mean) / std`.

### Scorers (`scorers.py`)

- **`ZScoreScorer`** — the max z-score across all bands from `AdaptiveBaseline`.
  This is the default and matches the classic “loud band pops above quiet baseline” test.
- **`ForestScorer`** — a streaming `IsolationForest`: buffered feature vectors are
  periodically refit (every `refit_every` frames once `history` samples are seen).
  `score()` returns the negative decision function (outliers → positive scores).

### EventDetector (`detect.py`)

`EventDetector.feed(bands_db, flux, dt)` ingests one frame at a time. A frame is
“high” if the scorer anomaly `>= z_thresh` **and** the loudness boost over baseline
`>= min_boost_db`. When the signal goes high a new event opens; when it stays below
threshold longer than `min_gap` seconds, the event is closed and emitted with:

- start/end time, peak loudness (dB), baseline dB, loudness boost (dB),
- dominant bands (top z-scored bands),
- novelty (flux), and a semantic `kind`:
  - `thump` — sub-band dominated
  - `snap` — presence/brilliance/air dominated
  - `burst` — otherwise

`close()` flushes any trailing open event (kind `tail`).

## Environmental tones

`EnvironmentAnalyzer` (`environment.py`) computes the STFT magnitude, takes the
per-frequency median level across time, finds spectral peaks with
`scipy.signal.find_peaks` (prominence `min_prominence_db`), then verifies the peak
is present in most frames (stability) and that its frequency is stable
(jitter tolerance `stable_tol`). Each accepted peak becomes a `Tone` with frequency,
level (dB), stability in [0, 1], and band.

## Localization (`localize.py`)

- `gcc_phat_delay(x, y, sr)` — estimates inter-channel time delay using
  Generalized Cross-Correlation with Phase Transform (GCC-PHAT), robust to
  reverberation and level differences.
- `estimate_azimuth(delay_s, spacing_m, sr, ref_angle_deg=0.0)` — maps delay to
  azimuth via `asin(delay · c / spacing)`, clamped to ±1 then degrees, then
  adds the optional `ref_angle_deg` reference offset.
- `estimate_distance_ratio(ref_db, measured_db)` — inverse-square-law distance ratio
  from two levels: `10^((ref - measured)/20)`.

## Ollama description (`describe.py`)

`build_payload()` reuses the full analysis (features summary + events + tones) and
serializes it into a compact JSON-like structure. `_build_prompt()` renders it into a
plain-text prompt with a system instruction to act as an audio analyst. The prompt is
sent to Ollama's `/api/generate` over local HTTP (`urllib`; no SDK dependency).

Model resolution (`_resolve_model`) queries `/api/tags`, prefers a known small model
(`gemma3:4b`), and validates an explicit `--model`. The endpoint defaults to
`$INFUDIO_OLLAMA_ENDPOINT` or `http://localhost:11434` (the compose stack sets it to
the Ollama sidecar).

## Streaming (`listen.py`)

`LiveListener` wraps a `FeatureExtractor` and an `EventDetector`. `process_chunk(sr, x)`
ingests one audio chunk (from `iter_live_chunks`), feeds its frames into the detector,
and prints any emitted events with an elapsed-time stamp. It also warns when the chunk
RMS falls below `warn_below_db` (silence/no input) or above `warn_above_db`
(clipping). `run()` streams from the microphone until N seconds or Ctrl+C.

## Dependencies

- Runtime: `numpy`, `scipy`, `sounddevice`
- `dev`: `pytest`, `matplotlib`
- `ml` (optional): `scikit-learn` (only needed for `ForestScorer`)
- `describe` requires a running [Ollama](https://ollama.com) server (optional feature)

## Packaging & deployment

- `pyproject.toml` — setuptools build, Python ≥ 3.10, console script `infudio`.
- `Dockerfile` — `python:3.11-slim` with `libsndfile`, installs only the runtime
  package (no dev/ml extras, no tests), and runs as a non-root user.
- `docker-compose.yml` — runs `infudio` plus an `ollama` sidecar with a
  healthcheck; sets `INFUDIO_OLLAMA_ENDPOINT` and mounts `./data`.
