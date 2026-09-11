"""Ollama-based natural-language description of audio recordings."""

from __future__ import annotations

import json
import os
import urllib.request

import numpy as np

from infudio.analyze import analyze_signal
from infudio.audio_io import read_wav
from infudio.features import FeatureExtractor, BAND_NAMES

DEFAULT_ENDPOINT: str = os.environ.get("INFUDIO_OLLAMA_ENDPOINT", "http://localhost:11434")
DEFAULT_MODEL: str = "gemma3:4b"

SYSTEM_PROMPT: str = (
    "You are an audio intelligence analyst. Given a compact set of DSP-derived "
    "features and detected events from an audio recording, write a concise, "
    "natural-language description of what is happening in the recording. "
    "Mention notable sounds, sudden events, background tones, and overall "
    "character. Keep it to a few sentences."
)


def _build_prompt(payload: dict) -> str:
    """Render a compact text prompt from the analysis payload."""
    meta = payload["meta"]
    lines = [
        f"File: {meta['file']}",
        f"Duration: {meta['duration']}s, samplerate: {meta['sr']}Hz, overall RMS: {meta['rms_db']}dB",
        f"Band names: {', '.join(BAND_NAMES)}",
        "Per-frame feature aggregate (mean, std, min, max):",
    ]
    for name, s in payload["summary"].items():
        lines.append(
            f"  {name}: mean={s['mean']:.3f}, std={s['std']:.3f}, "
            f"min={s['min']:.3f}, max={s['max']:.3f}"
        )
    events = payload["events"]
    if events:
        lines.append("Detected events:")
        for e in events:
            bands = " ".join(f"{name}(z={z:.1f})" for name, z in e["dominant_bands"])
            lines.append(
                f"  {e['kind']}: {e['start']:.2f}s-{e['end']:.2f}s, "
                f"peak={e['peak_loudness_db']:.1f}dB, boost={e['loudness_boost_db']:.1f}dB, "
                f"bands: {bands}"
            )
    else:
        lines.append("Detected events: none")
    tones = payload["tones"]
    if tones:
        lines.append("Stable tones:")
        for t in tones:
            lines.append(f"  {t['freq_hz']:.1f}Hz at {t['level_db']:.1f}dB, stability {t['stability']:.3f} ({t['band']})")
    else:
        lines.append("Stable tones: none")
    return "\n".join(lines)


def build_payload(path: str, z_thresh: float = 4.0, min_gap: float = 0.5,
                  min_boost_db: float = 9.0, min_prominence_db: float = 6.0) -> dict:
    """Build the full analysis payload for LLM prompting."""
    sr, data = read_wav(path)
    fe = FeatureExtractor(sr)
    result = analyze_signal(
        sr,
        data,
        z_thresh=z_thresh,
        min_gap=min_gap,
        min_boost_db=min_boost_db,
        min_prominence_db=min_prominence_db,
    )
    summary = fe.summary(data)
    if summary is None:
        summary = {"rms_db": 0.0, "frame_rate": sr / fe.hop, "frames": {}}
    tones = [{"freq_hz": t.freq_hz, "level_db": t.level_db, "stability": t.stability, "band": t.band}
             for t in result["tones"]]
    events = [{
        "kind": e.kind,
        "start": e.start,
        "end": e.end,
        "peak_loudness_db": e.peak_loudness_db,
        "loudness_boost_db": e.loudness_boost_db,
        "dominant_bands": e.dominant_bands,
    } for e in result["events"]]
    return {
        "meta": {
            "file": path,
            "sr": sr,
            "duration": round(data.size / sr, 3),
            "rms_db": summary["rms_db"],
            "frame_rate": summary["frame_rate"],
        },
        "summary": summary["frames"],
        "events": events,
        "tones": tones,
    }


def _ollama_generate(prompt: str, model: str, endpoint: str, stream: bool = False) -> str:
    """Send a prompt to Ollama's /api/generate and return the response text."""
    body = json.dumps({
        "model": model,
        "prompt": prompt,
        "system": SYSTEM_PROMPT,
        "stream": stream,
    }).encode("utf-8")
    req = urllib.request.Request(
        endpoint.rstrip("/") + "/api/generate",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = resp.read()
    obj = json.loads(data)
    return obj.get("response", "").strip()


def _resolve_model(model: str | None, endpoint: str = DEFAULT_ENDPOINT) -> tuple[str, set[str]]:
    """Resolve the Ollama model to use.

    If *model* is given, validate it is installed.  Otherwise auto-detect
    from a preferred list.  Returns ``(resolved_model, all_installed)``.
    """
    installed: set[str] = set()
    try:
        req = urllib.request.Request(endpoint.rstrip("/") + "/api/tags")
        with urllib.request.urlopen(req, timeout=5) as resp:
            payload = json.loads(resp.read())
        installed = {m["name"] for m in payload.get("models", [])}
    except urllib.error.URLError:
        pass
    if model:
        if model not in installed:
            raise RuntimeError(f"model '{model}' not installed. Run `ollama pull {model}`.")
        return model, installed
    preferred = [DEFAULT_MODEL, "gemma3", "llama3.2", "llama3.1", "mistral"]
    for candidate in preferred:
        exact = [n for n in installed if n.split(":")[0] == candidate.split(":")[0]]
        if exact:
            return sorted(exact)[0], installed
    miss = ", ".join(sorted(installed)) if installed else "none"
    raise RuntimeError(
        f"no usable local Ollama model found (installed: {miss}). "
        "Install one with e.g. `ollama pull gemma3:4b`."
    )


def describe(path: str, model: str | None = None, endpoint: str = DEFAULT_ENDPOINT,
             z_thresh: float = 4.0, min_gap: float = 0.5, min_boost_db: float = 9.0,
             min_prominence_db: float = 6.0) -> str:
    """Generate a natural-language description of an audio file via Ollama."""
    payload = build_payload(path, z_thresh, min_gap, min_boost_db, min_prominence_db)
    resolved, _ = _resolve_model(model)
    prompt = _build_prompt(payload)
    text = _ollama_generate(prompt, resolved, endpoint)
    return text


def describe_stream(seconds: float | None = None, model: str | None = None,
                    endpoint: str = DEFAULT_ENDPOINT, sr: int = 48000,
                    chunk_seconds: float = 4.0, report_every: float = 20.0,
                    max_history_seconds: float = 60.0,
                    device: int | None = None, channels: int = 1,
                    z_thresh: float = 4.0, min_gap: float = 0.5,
                    min_boost_db: float = 9.0, min_prominence_db: float = 6.0,
                    print_fn=print) -> None:
    """Stream live audio and periodically emit an Ollama description.

    Accumulates a sliding window of recent microphone audio (up to
    *max_history_seconds*) and, every *report_every* seconds, performs a
    full analysis on the recent signal and sends it to Ollama for a
    natural-language description.  Returns once the stream stops (Ctrl+C
    or *seconds* elapsed).

    Parameters
    ----------
    seconds : float, optional
        Total capture duration.  ``None`` runs until the caller stops.
    model : str, optional
        Ollama model to use.
    endpoint : str
        Ollama server endpoint.
    sr : int
        Sample rate.
    chunk_seconds : float
        Length of each captured buffer before the analysis window grows.
    report_every : float
        How often to trigger an LLM description (seconds of audio).
    max_history_seconds : float
        Maximum seconds of audio history retained in memory.
    device : int, optional
        sounddevice input device index.
    channels : int
        Input channels.
    """
    resolved, _ = _resolve_model(model, endpoint=endpoint)
    from infudio.audio_io import iter_live_chunks
    acc: np.ndarray | None = None
    last_report: float = 0.0
    total_elapsed_s: float = 0.0
    max_samples = int(max_history_seconds * sr) if max_history_seconds > 0 else None
    for chunk_sr, chunk in iter_live_chunks(
        seconds=seconds, chunk_seconds=chunk_seconds, sr=sr, device=device, channels=channels
    ):
        chunk_arr = np.asarray(chunk, dtype=np.float64)
        total_elapsed_s += chunk_arr.size / chunk_sr
        if acc is None:
            acc = chunk_arr
        else:
            acc = np.concatenate([acc, chunk_arr])
        if max_samples is not None and acc.size > max_samples:
            acc = acc[-max_samples:]
        if total_elapsed_s - last_report >= report_every:
            last_report = total_elapsed_s
            text = describe_live(
                acc, chunk_sr, model=resolved, endpoint=endpoint,
                z_thresh=z_thresh, min_gap=min_gap, min_boost_db=min_boost_db,
                min_prominence_db=min_prominence_db, source="live stream",
            )
            print_fn(f"[{total_elapsed_s:7.1f}s] {text}")


def describe_live(x: np.ndarray, sr: int, model: str | None = None,
                  endpoint: str = DEFAULT_ENDPOINT, source: str = "signal",
                  z_thresh: float = 4.0, min_gap: float = 0.5,
                  min_boost_db: float = 9.0, min_prominence_db: float = 6.0) -> str:
    """Build a prompt from an in-memory signal and generate a description."""
    from infudio.analyze import analyze_signal
    from infudio.features import FeatureExtractor
    x = np.asarray(x, dtype=np.float64)
    fe = FeatureExtractor(sr)
    result = analyze_signal(
        sr, x, z_thresh=z_thresh, min_gap=min_gap, min_boost_db=min_boost_db,
        min_prominence_db=min_prominence_db,
    )
    summary = fe.summary(x)
    if summary is None:
        summary = {"rms_db": 0.0, "frames": {}}
    tones = [{"freq_hz": t.freq_hz, "level_db": t.level_db, "stability": t.stability, "band": t.band}
             for t in result["tones"]]
    events = [{
        "kind": e.kind,
        "start": e.start,
        "end": e.end,
        "peak_loudness_db": e.peak_loudness_db,
        "loudness_boost_db": e.loudness_boost_db,
        "dominant_bands": e.dominant_bands,
    } for e in result["events"]]
    payload = {
        "meta": {
            "file": source,
            "sr": sr,
            "duration": round(x.size / sr, 3),
            "rms_db": summary.get("rms_db", 0.0),
        },
        "summary": summary.get("frames", {}),
        "events": events,
        "tones": tones,
    }
    resolved, _ = _resolve_model(model, endpoint=endpoint)
    prompt = _build_prompt(payload)
    return _ollama_generate(prompt, resolved, endpoint)
