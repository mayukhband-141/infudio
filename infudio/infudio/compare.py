"""Forensic acoustic comparison and differential analysis between two recordings.

Compares background noise floors, cross-correlation alignment, spectral drift,
and newly introduced or missing environmental signatures.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any
import numpy as np
from scipy import signal

from infudio.audio_io import read_wav
from infudio.environment import steady_tones, find_harmonic_series
from infudio.analyze import analyze_signal


@dataclass
class ComparisonResult:
    file1: str
    file2: str
    duration1: float
    duration2: float
    rms1_db: float
    rms2_db: float
    rms_delta_db: float
    time_offset_seconds: float
    cross_correlation: float
    similarity_index: int       # 0 to 100
    shared_tones: list[float]
    new_tones_in_file2: list[float]
    missing_tones_in_file2: list[float]
    events_count1: int
    events_count2: int
    verdict: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compare_signals(
    sr1: int,
    data1: np.ndarray,
    sr2: int,
    data2: np.ndarray,
    name1: str = "file1",
    name2: str = "file2",
) -> ComparisonResult:
    """Compare two audio signals forensically."""
    if data1.ndim > 1:
        data1 = np.mean(data1, axis=0)
    if data2.ndim > 1:
        data2 = np.mean(data2, axis=0)

    # Resample data2 if sample rates differ
    if sr1 != sr2 and sr1 > 0 and sr2 > 0:
        new_len = int(len(data2) * sr1 / sr2)
        data2 = signal.resample(data2, new_len)
        sr = sr1
    else:
        sr = sr1

    dur1 = float(len(data1) / sr) if sr > 0 else 0.0
    dur2 = float(len(data2) / sr) if sr > 0 else 0.0

    rms1 = float(np.sqrt(np.mean(data1 ** 2) + 1e-12))
    rms2 = float(np.sqrt(np.mean(data2 ** 2) + 1e-12))
    rms1_db = round(20.0 * np.log10(rms1), 2)
    rms2_db = round(20.0 * np.log10(rms2), 2)
    rms_delta = round(rms2_db - rms1_db, 2)

    # Cross-correlation alignment on downsampled envelopes
    ds_factor = max(1, sr // 1000)  # ~1 kHz envelope
    n1_blocks = len(data1) // ds_factor
    n2_blocks = len(data2) // ds_factor
    env1 = np.array([np.max(np.abs(data1[i * ds_factor: (i + 1) * ds_factor])) for i in range(n1_blocks)])
    env2 = np.array([np.max(np.abs(data2[i * ds_factor: (i + 1) * ds_factor])) for i in range(n2_blocks)])

    time_offset = 0.0
    max_corr = 0.0
    if len(env1) > 10 and len(env2) > 10:
        # Normalize
        env1_norm = (env1 - np.mean(env1)) / (np.std(env1) + 1e-9)
        env2_norm = (env2 - np.mean(env2)) / (np.std(env2) + 1e-9)
        xcorr = signal.correlate(env2_norm, env1_norm, mode="full") / max(len(env1), len(env2))
        lags = signal.correlation_lags(len(env2_norm), len(env1_norm), mode="full")
        peak_idx = int(np.argmax(xcorr))
        max_corr = float(np.clip(xcorr[peak_idx], 0.0, 1.0))
        lag_samples = lags[peak_idx] * ds_factor
        time_offset = round(float(lag_samples / sr), 3)

    # Tone comparisons
    tones1 = steady_tones(sr, data1)
    tones2 = steady_tones(sr, data2)
    f1_set = set(round(t.freq_hz, 1) for t in tones1)
    f2_set = set(round(t.freq_hz, 1) for t in tones2)

    shared: list[float] = []
    for f in f1_set:
        # Match within 2 Hz
        match = [f2 for f2 in f2_set if abs(f2 - f) <= 2.0]
        if match:
            shared.append(f)

    new_tones = sorted([f for f in f2_set if not any(abs(f - s) <= 2.0 for s in shared)])
    missing_tones = sorted([f for f in f1_set if not any(abs(f - s) <= 2.0 for s in shared)])

    # Event analysis
    res1 = analyze_signal(sr, data1)
    res2 = analyze_signal(sr, data2)
    ev_count1 = len(res1["events"])
    ev_count2 = len(res2["events"])

    # Similarity Index (0 to 100)
    sim = int(max_corr * 40)
    # RMS proximity
    rms_penalty = min(30, abs(rms_delta) * 2)
    sim += max(0, int(30 - rms_penalty))
    # Shared tones bonus
    if f1_set or f2_set:
        tone_overlap = len(shared) / max(len(f1_set | f2_set), 1)
        sim += int(tone_overlap * 30)
    else:
        sim += 30

    similarity_index = max(0, min(100, sim))

    if similarity_index >= 80:
        verdict = "HIGH CORRELATION: RECORDINGS MATCH IDENTICAL ENVIRONMENT"
    elif similarity_index >= 50:
        verdict = "MODERATE CORRELATION: SIMILAR LOCATION WITH NOTABLE ACOUSTIC DRIFT"
    else:
        verdict = "DIVERGENT: DIFFERENT ACOUSTIC SCENES OR SUBSTANTIALLY ALTERED CONDITIONS"

    return ComparisonResult(
        file1=name1,
        file2=name2,
        duration1=round(dur1, 2),
        duration2=round(dur2, 2),
        rms1_db=rms1_db,
        rms2_db=rms2_db,
        rms_delta_db=rms_delta,
        time_offset_seconds=time_offset,
        cross_correlation=round(max_corr, 3),
        similarity_index=similarity_index,
        shared_tones=sorted(shared),
        new_tones_in_file2=new_tones,
        missing_tones_in_file2=missing_tones,
        events_count1=ev_count1,
        events_count2=ev_count2,
        verdict=verdict,
    )


def compare_files(path1: str, path2: str) -> ComparisonResult:
    """Compare two WAV files forensically."""
    sr1, d1 = read_wav(path1)
    sr2, d2 = read_wav(path2)
    return compare_signals(sr1, d1, sr2, d2, name1=path1, name2=path2)
