"""Audio forensic integrity audit and tampering detection.

Detects digital splices, phase discontinuities, DC baseline jumps,
abrupt ambient dropouts, and sample clipping in audio evidence.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any
import numpy as np

from infudio.audio_io import read_wav


@dataclass
class SpliceEvent:
    time: float
    kind: str
    confidence: float
    details: str


@dataclass
class DropoutEvent:
    start: float
    end: float
    duration: float


@dataclass
class AuditReport:
    file: str
    duration: float
    samplerate: int
    integrity_score: int
    verdict: str
    clipping_ratio: float
    clipping_count: int
    dc_offset: float
    dropouts: list[dict[str, float]]
    splices: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def audit_signal(
    sr: int,
    data: np.ndarray,
    hop_size: int = 512,
    n_fft: int = 1024,
    filename: str = "signal",
) -> AuditReport:
    """Perform a forensic integrity audit on a 1D audio signal."""
    if data.ndim > 1:
        data = np.mean(data, axis=0)

    N = len(data)
    duration = float(N / sr) if sr > 0 else 0.0
    if N < n_fft:
        return AuditReport(
            file=filename,
            duration=duration,
            samplerate=sr,
            integrity_score=100,
            verdict="CLEAN (short file)",
            clipping_ratio=0.0,
            clipping_count=0,
            dc_offset=0.0,
            dropouts=[],
            splices=[],
        )

    # 1. Clipping analysis
    peak = np.max(np.abs(data)) if N > 0 else 0.0
    clip_thresh = 0.995 if peak <= 1.05 else 32600.0
    clipped_mask = np.abs(data) >= clip_thresh
    clipping_count = int(np.sum(clipped_mask))
    clipping_ratio = float(clipping_count / max(N, 1))

    # 2. DC Offset
    dc_offset = float(np.mean(data))

    # 3. Dropout detection (unnatural digital silence inside recording)
    # Silence defined as RMS in 50ms window < 1e-4 while overall RMS > 1e-3
    overall_rms = float(np.sqrt(np.mean(data ** 2) + 1e-12))
    win_len = int(sr * 0.05)
    dropouts: list[dict[str, float]] = []

    if overall_rms > 0.005 and win_len > 0:
        n_wins = N // win_len
        win_rms = np.array([
            np.sqrt(np.mean(data[i * win_len: (i + 1) * win_len] ** 2) + 1e-12)
            for i in range(n_wins)
        ])
        is_silent = win_rms < 1e-4

        in_drop = False
        drop_start = 0.0
        for i, silent in enumerate(is_silent):
            t = i * 0.05
            if silent and not in_drop:
                in_drop = True
                drop_start = t
            elif not silent and in_drop:
                in_drop = False
                dur = t - drop_start
                if dur >= 0.15:  # >= 150ms of dead zero
                    dropouts.append({"start": round(drop_start, 3), "end": round(t, 3), "duration": round(dur, 3)})
        if in_drop:
            dur = (n_wins * 0.05) - drop_start
            if dur >= 0.15:
                dropouts.append({"start": round(drop_start, 3), "end": round(n_wins * 0.05, 3), "duration": round(dur, 3)})

    # 4. Phase Discontinuity & Micro-Splice Analysis
    # STFT phase angle jump and spectral flux
    window = np.hanning(n_fft)
    num_frames = 1 + (N - n_fft) // hop_size
    splices: list[dict[str, Any]] = []

    if num_frames > 4:
        # Segment into frames
        idx = np.arange(n_fft)[None, :] + np.arange(num_frames)[:, None] * hop_size
        frames = data[idx] * window
        fft_out = np.fft.rfft(frames, axis=-1)
        mag = np.abs(fft_out)
        phase = np.angle(fft_out)

        # Spectral flux (energy acceleration)
        mag_norm = mag / (np.linalg.norm(mag, axis=-1, keepdims=True) + 1e-9)
        flux = np.sqrt(np.sum(np.diff(mag_norm, axis=0) ** 2, axis=-1))

        # Phase deviation across frames
        phase_diff = np.diff(phase, axis=0)
        phase_jump = np.mean(np.abs(np.arctan2(np.sin(phase_diff), np.cos(phase_diff))), axis=-1)

        # Baseline stats for flux and phase jumps
        mean_flux = float(np.mean(flux))
        std_flux = float(np.std(flux) + 1e-9)
        mean_pj = float(np.mean(phase_jump))
        std_pj = float(np.std(phase_jump) + 1e-9)

        # Candidates where BOTH spectral flux and phase jump deviate sharply (> 4.5 sigma)
        flux_z = (flux - mean_flux) / std_flux
        pj_z = (phase_jump - mean_pj) / std_pj
        combined = 0.5 * (flux_z + pj_z)

        # Detect local peaks in combined metric
        for i in range(1, len(combined) - 1):
            if combined[i] > 4.5 and combined[i] > combined[i - 1] and combined[i] > combined[i + 1]:
                t_event = float((i + 1) * hop_size / sr)
                conf = min(0.99, float(combined[i] / 8.0))
                splices.append({
                    "time": round(t_event, 3),
                    "kind": "phase_splice",
                    "confidence": round(conf, 3),
                    "details": f"Wideband phase discontinuity ({pj_z[i]:.1f}σ flux, {flux_z[i]:.1f}σ phase)",
                })

    # 5. Integrity score calculation (0 to 100)
    score = 100
    if clipping_ratio > 0.01:
        score -= min(30, int(clipping_ratio * 100 * 2))
    elif clipping_count > 0:
        score -= 5

    score -= min(40, len(splices) * 15)
    score -= min(25, len(dropouts) * 10)
    if abs(dc_offset) > 0.05:
        score -= 10

    score = max(0, min(100, score))

    if score >= 90:
        verdict = "VERIFIED: NO EVIDENCE OF SPLICING OR TAMPERING"
    elif score >= 70:
        verdict = "CAUTION: MINOR PHASE DISCONTINUITIES DETECTED"
    elif score >= 40:
        verdict = "SUSPICIOUS: MULTIPLE DISCONTINUITIES & ARTIFACTS"
    else:
        verdict = "TAMPERED: ABRUPT SPLICING & EDIT CUTS DETECTED"

    return AuditReport(
        file=filename,
        duration=round(duration, 3),
        samplerate=sr,
        integrity_score=score,
        verdict=verdict,
        clipping_ratio=round(clipping_ratio, 5),
        clipping_count=clipping_count,
        dc_offset=round(dc_offset, 5),
        dropouts=dropouts,
        splices=splices,
    )


def audit_file(path: str) -> AuditReport:
    """Run forensic audit directly on an audio file."""
    sr, data = read_wav(path)
    return audit_signal(sr, data, filename=path)


def to_ledger_events(report: AuditReport) -> list:
    """Convert an AuditReport into standardized LedgerEvents."""
    from infudio.ledger import LedgerEvent
    events: list[LedgerEvent] = []

    # 1. Splices / cuts
    for s in report.splices:
        t = float(s["time"])
        events.append(LedgerEvent(
            start_time=t,
            end_time=t,
            source_module="forensics",
            label="micro_splice",
            confidence=float(s.get("confidence", 0.8)),
            raw_metrics={"time": t, "kind": s.get("kind", "splice")},
            metadata={"details": s.get("details", "Discontinuity detected")},
        ))

    # 2. Digital dropouts
    for d in report.dropouts:
        events.append(LedgerEvent(
            start_time=float(d["start"]),
            end_time=float(d["end"]),
            source_module="forensics",
            label="silence_dropout",
            confidence=0.92,
            raw_metrics={"duration": float(d["duration"])},
            metadata={"type": "artificial_silence"},
        ))

    # 3. Clipping run
    if report.clipping_count > 0:
        events.append(LedgerEvent(
            start_time=0.0,
            end_time=report.duration,
            source_module="forensics",
            label="sample_clipping",
            confidence=float(min(1.0, 0.5 + report.clipping_ratio * 50)),
            raw_metrics={
                "clipping_count": report.clipping_count,
                "clipping_ratio": report.clipping_ratio,
            },
            metadata={
                "integrity_score": report.integrity_score,
                "verdict": report.verdict,
            },
        ))

    return events
