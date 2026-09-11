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
    rt60_difference_s: float = 0.0
    scene_match: bool = False
    spectral_cosine_distance: float = 0.0
    hum_harmonic_match: bool = False
    same_scene_likelihood_pct: int = 0
    component_breakdown: dict[str, Any] = None  # type: ignore

    def __post_init__(self) -> None:
        if self.component_breakdown is None:
            self.component_breakdown = {}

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
    from infudio.environment import classify_scene, estimate_rt60
    from infudio.features import FeatureExtractor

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

    # Task 4: Quantitative Decomposed Metrics
    # 1. RT60 Reverberation difference
    rt60_1 = estimate_rt60(sr, data1)
    rt60_2 = estimate_rt60(sr, data2)
    rt60_diff = round(abs(rt60_1 - rt60_2), 3)

    # 2. Scene Classification match
    scene1 = classify_scene(sr, data1)
    scene2 = classify_scene(sr, data2)
    scene_match = (
        (scene1.scene_type == scene2.scene_type)
        and (scene1.scene_type != "inconclusive")
    )

    # 3. Spectral Cosine Distance (8-band power)
    fe1 = FeatureExtractor(sr)
    _, _, mag1 = fe1.stft(data1)
    bp1 = 10.0 ** (fe1.band_power_db(mag1) / 10.0) if mag1.size > 0 else np.zeros((8, 1))
    vec1 = np.mean(bp1, axis=1)

    fe2 = FeatureExtractor(sr)
    _, _, mag2 = fe2.stft(data2)
    bp2 = 10.0 ** (fe2.band_power_db(mag2) / 10.0) if mag2.size > 0 else np.zeros((8, 1))
    vec2 = np.mean(bp2, axis=1)

    dot = float(np.dot(vec1, vec2))
    norm1 = float(np.linalg.norm(vec1))
    norm2 = float(np.linalg.norm(vec2))
    cos_sim = dot / (norm1 * norm2 + 1e-12) if (norm1 > 0 and norm2 > 0) else 1.0
    cos_dist = round(float(np.clip(1.0 - cos_sim, 0.0, 1.0)), 4)

    # 4. Hum / Harmonic match
    hum_harmonic_match = any(
        any(abs(f - m) <= 2.0 for m in [50.0, 60.0, 100.0, 120.0, 150.0, 180.0])
        for f in shared
    )

    # 5. Composite Same-Scene Likelihood (0-100%)
    # Spectral similarity contribution (up to 35 pts)
    spec_score = 35.0 * max(0.0, 1.0 - cos_dist / 0.5)

    # RT60 match contribution (up to 25 pts)
    rt60_score = 25.0 * max(0.0, 1.0 - rt60_diff / 0.4)

    # Scene categorical match (up to 20 pts)
    if scene_match:
        scene_score = 20.0
    elif scene1.scene_type == "inconclusive" or scene2.scene_type == "inconclusive":
        scene_score = 10.0
    else:
        scene_score = 0.0

    # Cross-correlation & envelope (up to 10 pts)
    env_score = 10.0 * max_corr

    # Hum match contribution (up to 10 pts)
    hum_score = 10.0 if hum_harmonic_match else (5.0 if not (f1_set or f2_set) else 0.0)

    same_scene_pct = int(np.clip(round(spec_score + rt60_score + scene_score + env_score + hum_score), 0, 100))

    # Existing similarity index calculation maintained for backward compatibility
    sim = int(max_corr * 40)
    rms_penalty = min(30, abs(rms_delta) * 2)
    sim += max(0, int(30 - rms_penalty))
    if f1_set or f2_set:
        tone_overlap = len(shared) / max(len(f1_set | f2_set), 1)
        sim += int(tone_overlap * 30)
    else:
        sim += 30
    similarity_index = max(0, min(100, sim))

    if same_scene_pct >= 80:
        verdict = "HIGH CORRELATION: RECORDINGS MATCH IDENTICAL ENVIRONMENT"
    elif same_scene_pct >= 50:
        verdict = "MODERATE CORRELATION: SIMILAR LOCATION WITH NOTABLE ACOUSTIC DRIFT"
    else:
        verdict = "DIVERGENT: DIFFERENT ACOUSTIC SCENES OR SUBSTANTIALLY ALTERED CONDITIONS"

    breakdown = {
        "rt60_file1_s": round(rt60_1, 3),
        "rt60_file2_s": round(rt60_2, 3),
        "rt60_difference_s": rt60_diff,
        "scene_file1": scene1.scene_type,
        "scene_file2": scene2.scene_type,
        "scene_match": scene_match,
        "spectral_cosine_distance": cos_dist,
        "spectral_cosine_similarity": round(cos_sim, 4),
        "hum_harmonic_match": hum_harmonic_match,
        "same_scene_likelihood_pct": same_scene_pct,
        "envelope_cross_correlation": round(max_corr, 3),
        "points": {
            "spectral_points": round(spec_score, 1),
            "rt60_points": round(rt60_score, 1),
            "scene_points": round(scene_score, 1),
            "envelope_points": round(env_score, 1),
            "hum_points": round(hum_score, 1),
        },
    }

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
        rt60_difference_s=rt60_diff,
        scene_match=scene_match,
        spectral_cosine_distance=cos_dist,
        hum_harmonic_match=hum_harmonic_match,
        same_scene_likelihood_pct=same_scene_pct,
        component_breakdown=breakdown,
    )


def compare_files(path1: str, path2: str) -> ComparisonResult:
    """Compare two WAV files forensically."""
    sr1, d1 = read_wav(path1)
    sr2, d2 = read_wav(path2)
    return compare_signals(sr1, d1, sr2, d2, name1=path1, name2=path2)


def to_ledger_events(result: ComparisonResult) -> list:
    """Convert ComparisonResult into LedgerEvent instances."""
    from infudio.ledger import LedgerEvent

    label = f"same_scene_{result.same_scene_likelihood_pct}pct"
    conf = float(result.same_scene_likelihood_pct / 100.0)
    dur = max(result.duration1, result.duration2)

    return [
        LedgerEvent(
            start_time=0.0,
            end_time=dur,
            source_module="compare",
            label=label,
            confidence=conf,
            raw_metrics=result.component_breakdown,
            metadata={
                "file1": result.file1,
                "file2": result.file2,
                "verdict": result.verdict,
                "same_scene_likelihood_pct": result.same_scene_likelihood_pct,
            },
        )
    ]

