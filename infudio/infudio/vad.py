"""Voice Activity Detector (VAD) for surfacing speech segments in audio evidence.

Lightweight, pure NumPy voice presence detection based on speech band energy,
spectral flatness (formant harmonics), and dynamic noise floor tracking.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any
import numpy as np

from infudio.audio_io import read_wav


@dataclass
class SpeechSegment:
    start: float
    end: float
    duration: float
    confidence: float
    mean_db: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class VADResult:
    total_speech_seconds: float
    speech_ratio: float
    segments: list[SpeechSegment]

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_speech_seconds": round(self.total_speech_seconds, 3),
            "speech_ratio": round(self.speech_ratio, 4),
            "segments": [s.to_dict() for s in self.segments],
        }


def detect_voice_activity(
    sr: int,
    data: np.ndarray,
    frame_ms: float = 25.0,
    hop_ms: float = 10.0,
    min_speech_ms: float = 250.0,
    hangover_ms: float = 200.0,
) -> VADResult:
    """Detect voice/speech activity intervals in a 1D audio signal."""
    if data.ndim > 1:
        data = np.mean(data, axis=0)

    N = len(data)
    if N < sr * 0.1:  # < 100ms
        return VADResult(total_speech_seconds=0.0, speech_ratio=0.0, segments=[])

    frame_len = max(64, int(sr * frame_ms / 1000.0))
    hop_len = max(32, int(sr * hop_ms / 1000.0))
    n_frames = 1 + (N - frame_len) // hop_len

    if n_frames < 4:
        return VADResult(total_speech_seconds=0.0, speech_ratio=0.0, segments=[])

    # STFT across frames
    idx = np.arange(frame_len)[None, :] + np.arange(n_frames)[:, None] * hop_len
    window = np.hanning(frame_len)
    frames = data[idx] * window

    fft_out = np.fft.rfft(frames, n=frame_len, axis=-1)
    mag = np.abs(fft_out)
    freqs = np.fft.rfftfreq(frame_len, d=1.0 / sr)

    # 1. Total energy & RMS per frame
    energy = np.sum(mag ** 2, axis=-1) + 1e-12
    rms = np.sqrt(np.mean(frames ** 2, axis=-1) + 1e-12)
    rms_db = 20.0 * np.log10(rms + 1e-12)

    # Estimate noise floor (15th percentile of RMS dB)
    noise_floor_db = float(np.percentile(rms_db, 15))

    # 2. Vocal band energy ratio (300 Hz - 3400 Hz)
    vocal_mask = (freqs >= 300.0) & (freqs <= 3400.0)
    vocal_energy = np.sum(mag[:, vocal_mask] ** 2, axis=-1) + 1e-12
    vocal_ratio = vocal_energy / energy

    # 3. Spectral flatness in vocal band
    vocal_mag = mag[:, vocal_mask] + 1e-12
    log_vocal = np.log(vocal_mag)
    geom_mean = np.exp(np.mean(log_vocal, axis=-1))
    arith_mean = np.mean(vocal_mag, axis=-1)
    flatness = geom_mean / arith_mean

    # Frame is speech if vocal ratio is high, flatness is low (harmonic structure), and above noise floor
    is_speech_frame = (
        (vocal_ratio > 0.40)
        & (flatness < 0.45)
        & (rms_db > (noise_floor_db + 7.0))
        & (rms_db > -60.0)
    )

    # Hangover smoothing (bridge gaps < hangover_ms)
    hangover_frames = int(hangover_ms / hop_ms)
    smoothed = is_speech_frame.copy()
    gap = 0
    for i in range(len(smoothed)):
        if is_speech_frame[i]:
            if 0 < gap <= hangover_frames:
                smoothed[i - gap: i] = True
            gap = 0
        else:
            gap += 1

    # Group consecutive speech frames into segments
    min_frames = int(min_speech_ms / hop_ms)
    segments: list[SpeechSegment] = []
    in_seg = False
    seg_start = 0

    for i, active in enumerate(smoothed):
        if active and not in_seg:
            in_seg = True
            seg_start = i
        elif not active and in_seg:
            in_seg = False
            seg_len = i - seg_start
            if seg_len >= min_frames:
                t_start = seg_start * hop_ms / 1000.0
                t_end = i * hop_ms / 1000.0
                dur = t_end - t_start
                m_db = float(np.mean(rms_db[seg_start:i]))
                conf = float(np.clip(np.mean(vocal_ratio[seg_start:i]) * (1.0 - np.mean(flatness[seg_start:i])), 0.2, 0.99))
                segments.append(SpeechSegment(
                    start=round(t_start, 3),
                    end=round(t_end, 3),
                    duration=round(dur, 3),
                    confidence=round(conf, 3),
                    mean_db=round(m_db, 1),
                ))

    if in_seg:
        seg_len = len(smoothed) - seg_start
        if seg_len >= min_frames:
            t_start = seg_start * hop_ms / 1000.0
            t_end = len(smoothed) * hop_ms / 1000.0
            dur = t_end - t_start
            m_db = float(np.mean(rms_db[seg_start:]))
            conf = float(np.clip(np.mean(vocal_ratio[seg_start:]) * (1.0 - np.mean(flatness[seg_start:])), 0.2, 0.99))
            segments.append(SpeechSegment(
                start=round(t_start, 3),
                end=round(t_end, 3),
                duration=round(dur, 3),
                confidence=round(conf, 3),
                mean_db=round(m_db, 1),
            ))

    total_speech = sum(s.duration for s in segments)
    total_dur = N / sr if sr > 0 else 1.0
    speech_ratio = min(1.0, total_speech / max(total_dur, 1e-6))

    return VADResult(
        total_speech_seconds=round(total_speech, 3),
        speech_ratio=round(speech_ratio, 4),
        segments=segments,
    )


def vad_file(path: str) -> VADResult:
    """Run voice activity detection directly on an audio file."""
    sr, data = read_wav(path)
    return detect_voice_activity(sr, data)


def to_ledger_events(result: VADResult) -> list:
    """Convert a VADResult into a list of standardized LedgerEvents."""
    from infudio.ledger import LedgerEvent
    events: list[LedgerEvent] = []
    for s in result.segments:
        events.append(LedgerEvent(
            start_time=s.start,
            end_time=s.end,
            source_module="vad",
            label="speech",
            confidence=s.confidence,
            raw_metrics={
                "mean_db": s.mean_db,
                "duration": s.duration,
            },
            metadata={
                "total_speech_seconds": result.total_speech_seconds,
                "speech_ratio": result.speech_ratio,
            },
        ))
    return events
