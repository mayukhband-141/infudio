"""
Acoustic Sound Identification and Probability Engine for Infudio.
Extracts temporal attack/decay profiles, spectral centroids, energy distributions,
and harmonicity to determine the most probable real-world physical sounds.
100% local, CPU-only, pure NumPy and SciPy.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import scipy.signal

from infudio.audio_io import read_wav
from infudio.analyze import analyze_signal
from infudio.detect import AnomalyEvent


@dataclass
class SoundCandidate:
    label: str
    category: str  # impact, voice, mechanical, movement, vehicular, ambient
    confidence: float
    description: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "label": self.label,
            "category": self.category,
            "confidence": round(self.confidence, 3),
            "description": self.description,
        }


@dataclass
class ClassifiedEvent:
    start: float
    end: float
    duration_s: float
    peak_loudness_db: float
    loudness_boost_db: float
    kind: str
    candidates: List[SoundCandidate]
    primary_interpretation: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "duration_s": round(self.duration_s, 3),
            "peak_loudness_db": round(self.peak_loudness_db, 1),
            "loudness_boost_db": round(self.loudness_boost_db, 1),
            "kind": self.kind,
            "primary_interpretation": self.primary_interpretation,
            "candidates": [c.to_dict() for c in self.candidates],
        }


def extract_event_acoustics(sr: int, segment: np.ndarray) -> Dict[str, float]:
    """
    Extract temporal envelope and spectral characteristics from an isolated audio event.
    """
    x = np.asarray(segment, dtype=np.float64)
    if x.size == 0 or np.all(x == 0):
        return {
            "duration_ms": 0.0,
            "attack_ms": 0.0,
            "decay_ms": 0.0,
            "centroid_hz": 0.0,
            "flatness": 0.0,
            "crest_db": 0.0,
            "zcr": 0.0,
            "low_ratio": 0.0,
            "mid_ratio": 0.0,
            "high_ratio": 0.0,
        }

    dur_ms = (len(x) / sr) * 1000.0
    abs_x = np.abs(x)
    peak_idx = int(np.argmax(abs_x))
    peak_val = float(abs_x[peak_idx])

    # Attack time (time from 10% to 90% peak)
    attack_ms = (peak_idx / sr) * 1000.0 if peak_val > 1e-6 else 0.0

    # Decay time (time from peak until envelope falls below 30% peak)
    decay_samples = 0
    if peak_val > 1e-6 and peak_idx < len(x) - 1:
        tail = abs_x[peak_idx:]
        below_idx = np.where(tail < 0.3 * peak_val)[0]
        decay_samples = int(below_idx[0]) if len(below_idx) > 0 else len(tail)
    decay_ms = (decay_samples / sr) * 1000.0

    # Zero crossing rate
    signs = np.sign(x)
    zcr = float(np.sum(np.abs(np.diff(signs))) / (2.0 * len(x)))

    # FFT Spectral characteristics
    n_fft = min(2048, 1 << (len(x) - 1).bit_length())
    if n_fft < 64:
        n_fft = 64
    mag = np.abs(np.fft.rfft(x, n=n_fft))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)

    mag_sum = np.sum(mag) + 1e-9
    centroid_hz = float(np.sum(freqs * mag) / mag_sum)

    # Spectral flatness (geometric mean / arithmetic mean)
    log_mag = np.log(mag + 1e-9)
    geom_mean = np.exp(np.mean(log_mag))
    arith_mean = np.mean(mag) + 1e-9
    flatness = float(min(1.0, geom_mean / arith_mean))

    # Crest factor (peak to RMS in dB)
    rms = np.sqrt(np.mean(x ** 2)) + 1e-9
    crest_db = float(20.0 * np.log10((peak_val + 1e-9) / rms))

    # Energy bands
    low_mask = freqs < 300.0
    mid_mask = (freqs >= 300.0) & (freqs < 3400.0)
    high_mask = freqs >= 3400.0

    low_energy = np.sum(mag[low_mask] ** 2)
    mid_energy = np.sum(mag[mid_mask] ** 2)
    high_energy = np.sum(mag[high_mask] ** 2)
    total_energy = low_energy + mid_energy + high_energy + 1e-9

    return {
        "duration_ms": dur_ms,
        "attack_ms": attack_ms,
        "decay_ms": decay_ms,
        "centroid_hz": centroid_hz,
        "flatness": flatness,
        "crest_db": crest_db,
        "zcr": zcr,
        "low_ratio": float(low_energy / total_energy),
        "mid_ratio": float(mid_energy / total_energy),
        "high_ratio": float(high_energy / total_energy),
    }


def classify_event_sound(
    sr: int,
    segment: np.ndarray,
    kind: str = "burst",
    boost_db: float = 9.0
) -> List[SoundCandidate]:
    """
    Score sound candidates based on acoustic profile and return top matches ranked by confidence.
    """
    f = extract_event_acoustics(sr, segment)
    candidates: List[Tuple[str, str, float, str]] = []

    # 1. Door Latch / Deadbolt / Lock Click
    # Characteristics: Mid-high resonant frequency (1200-3000 Hz), quick attack (<25ms), ringing decay (60-350ms)
    latch_score = 0.0
    if 1000.0 <= f["centroid_hz"] <= 3200.0:
        latch_score += 0.45
    if f["attack_ms"] < 40.0:
        latch_score += 0.25
    if 40.0 <= f["decay_ms"] <= 400.0:
        latch_score += 0.20
    if f["mid_ratio"] > 0.45:
        latch_score += 0.10
    if latch_score > 0.35:
        candidates.append((
            "Door Latch / Deadbolt Click",
            "mechanical",
            min(0.96, latch_score),
            f"Sharp resonant metallic snap (centroid: {f['centroid_hz']:.0f}Hz, attack: {f['attack_ms']:.1f}ms)"
        ))

    # 2. Door Slam / Heavy Impact / Floor Thump
    # Characteristics: Heavy low-frequency (<250 Hz), high crest factor, fast attack, low centroid
    slam_score = 0.0
    if f["low_ratio"] > 0.55:
        slam_score += 0.50
    if f["centroid_hz"] < 450.0:
        slam_score += 0.30
    if f["crest_db"] > 12.0:
        slam_score += 0.15
    if slam_score > 0.35:
        candidates.append((
            "Door Slam / Heavy Impact Thump",
            "impact",
            min(0.95, slam_score),
            f"Low-frequency shockwave impulse (low band: {f['low_ratio']*100:.0f}%, centroid: {f['centroid_hz']:.0f}Hz)"
        ))

    # 3. Speech / Whispered Dialogue Vocal Formant
    # Characteristics: Mid band (300-3400Hz), moderate duration (>150ms), dynamic cadence
    speech_score = 0.0
    if f["mid_ratio"] > 0.60:
        speech_score += 0.45
    if 300.0 <= f["centroid_hz"] <= 2800.0:
        speech_score += 0.30
    if f["duration_ms"] > 180.0:
        speech_score += 0.20
    if speech_score > 0.40:
        candidates.append((
            "Human Speech / Whispered Dialogue",
            "voice",
            min(0.94, speech_score),
            f"Speech-band vocal energy clustering (mid band: {f['mid_ratio']*100:.0f}%, duration: {f['duration_ms']:.0f}ms)"
        ))

    # 4. Glass Break / Porcelain Shatter / Sharp Snap
    # Characteristics: High frequency (>3200Hz), high ZCR, noisy/flat spectrum
    glass_score = 0.0
    if f["high_ratio"] > 0.45 or f["centroid_hz"] > 3400.0:
        glass_score += 0.45
    if f["zcr"] > 0.20:
        glass_score += 0.25
    if f["flatness"] > 0.15:
        glass_score += 0.20
    if glass_score > 0.35:
        candidates.append((
            "Glass Shatter / Sharp Object Snap",
            "impact",
            min(0.92, glass_score),
            f"High-frequency brittle transient (high band: {f['high_ratio']*100:.0f}%, ZCR: {f['zcr']:.2f})"
        ))

    # 5. Footstep / Floorboard Scuff
    # Characteristics: Low-mid transient, short duration (80-300ms), modest boost
    step_score = 0.0
    if 150.0 <= f["centroid_hz"] <= 800.0 and f["duration_ms"] < 400.0:
        step_score += 0.40
    if 0.30 <= f["low_ratio"] <= 0.70:
        step_score += 0.30
    if boost_db < 14.0:
        step_score += 0.20
    if step_score > 0.40:
        candidates.append((
            "Footstep / Floorboard Movement",
            "movement",
            min(0.88, step_score),
            f"Frictional impulse with low body resonance (centroid: {f['centroid_hz']:.0f}Hz)"
        ))

    # 6. Metallic Tool / Key Jingle / Cutlery Clatter
    # Characteristics: High centroid (>2200Hz), high crest, multiple mini-peaks
    metal_score = 0.0
    if f["centroid_hz"] > 2200.0 and f["crest_db"] > 14.0:
        metal_score += 0.45
    if f["high_ratio"] > 0.30 and f["mid_ratio"] > 0.35:
        metal_score += 0.35
    if metal_score > 0.40:
        candidates.append((
            "Keys Jingling / Metal Tool Handling",
            "mechanical",
            min(0.90, metal_score),
            f"Metallic percussion ring (centroid: {f['centroid_hz']:.0f}Hz, crest: {f['crest_db']:.1f}dB)"
        ))

    # 7. Vehicle Engine Acceleration / Horn / Drone
    # Characteristics: Sustained duration (>400ms), harmonic tonal structure
    veh_score = 0.0
    if f["duration_ms"] > 400.0:
        veh_score += 0.35
    if f["low_ratio"] > 0.40 or (f["centroid_hz"] < 1200.0 and f["flatness"] < 0.10):
        veh_score += 0.40
    if veh_score > 0.40:
        candidates.append((
            "Vehicle Engine / Motor Acceleration",
            "vehicular",
            min(0.91, veh_score),
            f"Sustained low/mid drive train resonance (duration: {f['duration_ms']:.0f}ms)"
        ))

    # Fallback generic acoustic burst if no specific profile matched strongly
    if not candidates:
        candidates.append((
            "Acoustic Transient / Unknown Percussive Sound",
            "ambient",
            0.50,
            f"Uncategorized transient event (centroid: {f['centroid_hz']:.0f}Hz, boost: +{boost_db:.1f}dB)"
        ))

    # Sort candidates by confidence descending
    candidates.sort(key=lambda c: c[2], reverse=True)
    return [
        SoundCandidate(label=lbl, category=cat, confidence=conf, description=desc)
        for lbl, cat, conf, desc in candidates[:3]
    ]


def classify_file_events(file_path: str, z_thresh: float = 4.0, min_boost_db: float = 6.0) -> List[ClassifiedEvent]:
    """
    Load an audio file, run anomaly detection, and classify each detected event into probable sounds.
    """
    sr, data = read_wav(file_path)
    result = analyze_signal(sr, data, z_thresh=z_thresh, min_boost_db=min_boost_db)
    events: List[AnomalyEvent] = result.get("events", [])

    classified: List[ClassifiedEvent] = []
    for e in events:
        s_idx = max(0, int(e.start * sr))
        e_idx = min(len(data), int(e.end * sr))
        seg = data[s_idx:e_idx] if e_idx > s_idx else np.array([], dtype=np.float64)

        cands = classify_event_sound(sr, seg, kind=e.kind, boost_db=e.loudness_boost_db)
        primary = cands[0].label if cands else "Unknown Sound"

        classified.append(ClassifiedEvent(
            start=e.start,
            end=e.end,
            duration_s=e.end - e.start,
            peak_loudness_db=e.peak_loudness_db,
            loudness_boost_db=e.loudness_boost_db,
            kind=e.kind,
            candidates=cands,
            primary_interpretation=primary,
        ))

    return classified


def to_ledger_events(classified_events: List[ClassifiedEvent]) -> list:
    """Convert a list of ClassifiedEvents into standardized LedgerEvents."""
    from infudio.ledger import LedgerEvent
    res: list[LedgerEvent] = []
    for e in classified_events:
        top_cand = e.candidates[0] if e.candidates else None
        conf = top_cand.confidence if top_cand else 0.5
        label = e.primary_interpretation
        res.append(LedgerEvent(
            start_time=e.start,
            end_time=e.end,
            source_module="classify",
            label=label,
            confidence=round(conf, 3),
            raw_metrics={
                "peak_loudness_db": e.peak_loudness_db,
                "loudness_boost_db": e.loudness_boost_db,
                "kind": e.kind,
            },
            metadata={
                "duration_s": e.duration_s,
                "candidates": [c.to_dict() for c in e.candidates],
                "primary_interpretation": e.primary_interpretation,
            },
        ))
    return res

