# Development Log

Chronological record of what was built and why. Each entry links to the commit(s)
that implemented it.

---

## Day 1 — 2026-08-28

### Session goals
Set up the `infudio` project from scratch and build it end-to-end: private repo,
environment, test suite, feature extraction, detection, localization, LLM
description, visualization, live streaming, and containerized deployment.

### 1. Repository setup
- Discovered the local git repo was rooted at the home directory
  (`C:/Users/MAYUKH`) and pointed at an unrelated remote
  (`mayukhband-141/mayukhband-141.git`).
- Created a new **private** GitHub repo `infudio` under `mayukhband-141` via
  `gh repo create infudio --private`, retargeted `origin`, and pushed only the
  project files (the home-dir repo tracks thousands of unrelated personal files,
  so only the `infudio` project folder was committed).
- Commit: `6bc112f`.

### 2. Environment & baseline verification
- Created `.venv/` (Python 3.10.11), installed the package editable with
  `[dev,ml]` extras (numpy, scipy, sounddevice, scikit-learn, matplotlib, pytest).
- All 14 pre-existing tests passed.
- Expanded `.gitignore` to cover Python caches, editors (`.idea`, `.vscode`),
  OS files, environments, coverage, and audio artifacts.
- Commit: `b325737`.

### 3. Bug fix — synth subcommand
- Found that `cmd_synth` referenced `args.kind` but the parser was wired with
  `dest="kind_size"`, so `infudio synth` crashed with
  `AttributeError: 'Namespace' object has no attribute 'kind'`. The tests didn't
  cover the synth path (only `detect`).
- Fixed `cli.py` to use `args.kind_size`. Verified synth (tone/noise/sweep), env,
  detect (z-score + forest), and locate all work end-to-end.

### 4. Feature extraction expansion
Goal: extract "as much as possible" from any recording (e.g. 10 s), via DSP
(numpy/scipy) rather than an LLM, which is the wrong tool for per-frame math.

- Added to `FeatureExtractor`:
  - 13 **MFCCs** from a 40-band mel filterbank (scipy DCT)
  - **Spectral contrast** (7 bands, peak-vs-valley)
  - **Zero-crossing rate** (per frame)
  - **Onset strength** (rectified, leaky-integrated spectral flux)
  - Per-frame **RMS** envelope
  - `summary()` aggregate (min/mean/max/std per feature)
- Fixed a broadcasting bug that surfaced in `spectral_contrast` (advanced-indexing
  produced a (frames×frames) outer product); switched to `np.take_along_axis`.
- Added a `features` subcommand with `--summary` and `--json` output.
- 14 → 18 tests. Commit: `93a5e94`.

### 5. Ollama `describe` + `plot` visualization
- **`describe`**: new `describe.py` talks to Ollama over local HTTP
  (`/api/generate` via `urllib`; no SDK dependency). It builds a compact prompt
  from the feature summary + events + tones and returns natural-language
  description. Auto-detects a local model (found `gemma3:4b`), honors `--model`
  and `--endpoint`, and validates installed models. Verified live output.
- **`plot`**: new `plot.py` renders a 5-panel PNG (waveform, spectrogram, band
  power, MFCC heatmap, RMS/onset envelope) via matplotlib.
- 18 → 21 tests. Commit: `06a6da1`.

### 6. Live streaming, Docker, README
- **`listen`**: new `listen.py` (`LiveListener`) streams the microphone through
  the same feature→detector pipeline and prints events with elapsed timestamps,
  plus low/high-level warnings. Wired up the previously-unused
  `audio_io.iter_live_chunks`. Graceful Ctrl+C. Verified with synthetic
  silence→burst (detected a `snap`, 62 dB boost).
- **Docker**: `Dockerfile` (python:3.11-slim + libsndfile, excludes sounddevice)
  and `docker-compose.yml` running `infudio` with an `ollama` sidecar
  (`INFUDIO_OLLAMA_ENDPOINT=http://ollama:11434`, `./data` mounted).
  Made `describe` honor that env var for the containerized endpoint. Validated
  with `docker compose config`.
- **README**: install, all commands, pipeline diagram, tests, Docker usage.
- 21 → 23 tests. Commit: `cd204bf`.

### 7. Documentation
- Added `docs/architecture.md`, `docs/cli.md`, and this dev log, and linked them
  from the README. (Current commit.)

### Decisions & rationale
- **DSP for extraction, LLM only for description.** An LLM is orders of magnitude
  slower and costlier than numpy/scipy for per-frame math; Ollama adds value only
  at the "interpret what's happening" layer.
- **Streaming-by-design.** `EventDetector.feed()` and `LiveListener` make file
  and live processing share the same code path.
- **No hard `ollama`/SDK dependency.** HTTP via `urllib` keeps the core lean and
  lets `describe` be optional.
- **Docker excludes PortAudio/sounddevice**, since the containerized build targets
  offline file processing + Ollama (a container can't access the host mic).

### Status
- 23 tests passing.
- All commands verified end-to-end.
- Next candidates: GitHub Actions CI, real-hardware `listen` validation, more ML
  scorers, streaming `describe` on live chunks.

---

## Day 2 — 2026-09-03

### Session goals
Close the project's gaps: fix latent bugs, harden edge cases, add missing test
coverage, add type hints/docstrings, clean up Docker and docs, and set up CI.

### 1. Bug fixes
- `analyze_signal` and `build_payload` crashed on empty/short audio (no null-guard
  on a `None` feature dict). Both now return sane empty results.
- `estimate_azimuth` accepted `ref_angle_deg` but never applied it; it now adds
  the reference offset to the computed azimuth.
- `cli cmd_locate` didn't validate that the two input files share a sample rate;
  now warns when they differ.
- `synth.sweep` could divide by zero when `f0 == f1` (or NaN on non-positive freqs);
  now falls back to a pure sine and validates positive frequencies.
- `synth.write_wav` normalised stereo channels independently, destroying relative
  level balance; now uses a single global peak.
- `gcc_phat_delay` `max_tau` windowing returned an inconsistent signed delay; rewrote
  it to wrap the circular correlation correctly.
- `FeatureExtractor.compute` now safely rejects signals shorter than `n_fft`.

### 2. Dead code / quality
- Removed unused `ForestScorer.jittered`, the dead `EnvironmentAnalyzer` in
  `LiveListener`, an unused `import sys`, and a duplicated `gemma3:4b` in the
  describe model-preferred list.
- Vectorized the `_mel_filterbank` inner loops with numpy slicing.
- Replaced the O(n²) `np.concatenate` buffer in `iter_live_chunks` with a `deque`.
- Dropped the misleading `--min-prominence` flag from `listen` (tone analysis isn't
  run on the live path).

### 3. Typing & docs
- Added type hints and docstrings to every module, class, function, and public API.
- Fixed doc inconsistencies: README "mono→mono" tautology, architecture's claim
  that `listen` uses `EnvironmentAnalyzer`, and the `estimate_azimuth` offset.

### 4. Tests
- Added 23 new tests (23 → 46): CLI `env`/`locate`/`synth`, `DirectionLocalizer`,
  `synth.sweep`/`stereo_pair`, `AnomalyEvent.duration`, GCC-PHAT `max_tau`, empty/very
  short signals, error paths, and no-none stable-tone output.

### 5. Real-hardware `listen` validation
Validated the previously-untested live sounddevice path against a real microphone.
The stream opened the actual input device, buffered frames into one-second chunks,
ran the full feature→detector pipeline, and correctly reported the (quiet,
~-97dB) input level. Confirmed the full streaming path works on hardware.

Two improvements surfaced from this:
- `iter_live_chunks` now wraps a `PortAudioError` (e.g. bad `--device`) in a
  friendly `RuntimeError` explaining how to fix it.
- `infudio listen --devices` lists available input devices (marking the default)
  so users can pick a valid `--device`.

### 6. Docker & CI
- `Dockerfile`: multi-stage-lean — installs only the runtime package, drops tests and
  dev deps, runs as non-root `infudio` user.
- `docker-compose.yml`: added an Ollama healthcheck with `depends_on:
  condition: service_healthy` so `describe` waits for the sidecar to be ready, plus a
  restart policy.
- Added GitHub Actions CI across Python 3.10/3.11/3.12 running `pytest`.

### Status
- 47 tests passing.
- Next candidates: more ML scorers, streaming `describe` on live chunks.

---

## Session 3 — enhancement batch

### 1. More anomaly scorers (`scorers.py`)
- `MADScorer` — robust median-absolute-deviation z-score (insensitive to outliers).
- `RollingZScorer` — fixed-trailing-window z-score.
- `LOFScorer` — streaming `sklearn.neighbors.LocalOutlierFactor` (novelty mode).
- `build_scorer` registry maps `z|mad|rolling|forest|lof` to builder functions.
- `detect` gained `--scorer {z,mad,rolling,forest,lof}` plus `--window`.
- Bumped package version to 0.2.0; exported new scorers from the package root.

### 2. Streaming `describe`
- `describe.describe_live(x, sr, ...)` builds an in-memory prompt and generates a
  description without touching disk.
- `describe.describe_stream(...)` captures the mic with `iter_live_chunks`,
  accumulates audio, and emits a fresh Ollama description every `--report-every`
  seconds.
- `infudio describe --live [--seconds N] [--sr N] [--chunk S] [--report-every S]
  [--device N]` wires it into the CLI.

### 3. Machine-readable live events
- `LiveListener.process_chunk`/`run` accept an `emit_json` callback; events and
  level changes are serialized via `_event_to_dict` (JSON-compatible).
- `infudio listen --json` emits one JSON-lines object per event/level change,
  ready to pipe into `jq` or other consumers.

### 4. Docs & CI
- README Pipeline diagram now shows the scorer selection and JSON/prose live
  outputs, with an explicit note that all consumers share one `FeatureExtractor`
  pass. Added the CI badge and new examples.
- `docs/cli.md` documents the new scorers, `describe --live`, and `listen --json`.
- Added `pytest-cov` to dev deps and a `[tool.coverage]` config.
- CI now has a separate `coverage` job (uploads a `.coverage` artifact).

### Status
- 58 tests passing (was 47), coverage ~85%.
- Serializing coverage into a badge/comment could use a third-party action next.
