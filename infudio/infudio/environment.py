"""Environmental tone detection: find stable spectral peaks in audio."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import signal

from infudio.features import BAND_NAMES, BAND_EDGES


@dataclass
class Tone:
    """A stable environmental tone detected in the audio.

    Attributes
    ----------
    freq_hz : float
        Median frequency in Hz.
    level_db : float
        Peak level in dB.
    stability : float
        Frequency stability in [0, 1] (1 = perfectly stable).
    band : str
        Human-readable band name (e.g. ``"mid"``).
    """

    freq_hz: float
    level_db: float
    stability: float
    band: str


@dataclass
class HarmonicSeries:
    """A detected fundamental tone and its associated harmonic overtones.

    Attributes
    ----------
    f0_hz : float
        Fundamental frequency in Hz.
    level_db : float
        Level of the fundamental tone in dB.
    harmonics : list[float]
        Frequencies of detected overtones (2*f0, 3*f0, etc.).
    band : str
        Human-readable band name of the fundamental.
    """

    f0_hz: float
    level_db: float
    harmonics: list[float]
    band: str


def find_harmonic_series(tones: list[Tone], tol_ratio: float = 0.04) -> list[HarmonicSeries]:
    """Group stable tones into fundamental frequencies and their harmonics."""
    if not tones:
        return []
    sorted_by_freq = sorted(tones, key=lambda t: t.freq_hz)
    assigned: set[int] = set()
    series_list: list[HarmonicSeries] = []
    for i, t1 in enumerate(sorted_by_freq):
        if i in assigned:
            continue
        harmonics: list[float] = []
        for j in range(i + 1, len(sorted_by_freq)):
            if j in assigned:
                continue
            ratio = sorted_by_freq[j].freq_hz / max(t1.freq_hz, 1e-6)
            nearest_k = round(ratio)
            if nearest_k >= 2 and abs(ratio - nearest_k) <= tol_ratio * nearest_k:
                harmonics.append(sorted_by_freq[j].freq_hz)
                assigned.add(j)
        if harmonics:
            assigned.add(i)
            series_list.append(
                HarmonicSeries(
                    f0_hz=t1.freq_hz,
                    level_db=t1.level_db,
                    harmonics=harmonics,
                    band=t1.band,
                )
            )
    return series_list


def steady_tones(sr: int, x: NDArray[np.float64], min_prominence_db: float = 6.0,
                 stable_tol: float = 0.05, noise_ref_db: float = -65.0) -> list[Tone]:
    """Convenience wrapper: find stable tones in a mono signal."""
    return EnvironmentAnalyzer(sr, noise_ref_db=noise_ref_db).analyze(
        np.asarray(x, dtype=np.float64), min_prominence_db=min_prominence_db, stable_tol=stable_tol
    )


class EnvironmentAnalyzer:
    """Find stable environmental tones via median spectrum peak analysis.

    Parameters
    ----------
    sr : int
        Sample rate.
    n_fft : int
        FFT window size.
    hop : int
        Hop size in samples.
    noise_ref_db : float
        Noise floor reference in dB for prominence filtering.
    """

    def __init__(self, sr: int, n_fft: int = 2048, hop: int = 512, noise_ref_db: float = -65.0) -> None:
        self.sr: int = sr
        self.n_fft: int = n_fft
        self.hop: int = hop
        self.noise_ref_db: float = noise_ref_db
        self._win: NDArray[np.float64] = signal.get_window("hann", n_fft, fftbins=True)

    def analyze(self, x: NDArray[np.float64], min_prominence_db: float = 6.0,
                stable_tol: float = 0.05) -> list[Tone]:
        """Analyze a signal and return a list of detected stable tones."""
        samples = np.asarray(x, dtype=np.float64)
        f, t, mag = signal.stft(
            samples,
            fs=self.sr,
            window=self._win,
            nperseg=self.n_fft,
            noverlap=self.n_fft - self.hop,
            detrend=False,
            padded=False,
            boundary=None,
        )
        if mag.size == 0:
            return []
        mag = np.abs(mag)
        db = 20.0 * np.log10(mag + 1e-12)
        median_db = np.median(db, axis=1)
        peaks, _ = signal.find_peaks(median_db, prominence=min_prominence_db)
        tones: list[Tone] = []
        for p in peaks:
            base = median_db[p]
            if base - self.noise_ref_db < min_prominence_db:
                continue
            lo = max(0, p - 4)
            hi = min(median_db.size, p + 5)
            col_max = np.argmax(db[lo:hi], axis=0) + lo
            active = db[col_max, np.arange(db.shape[1])] > self.noise_ref_db + 6.0
            freqs = f[col_max[active]]
            if freqs.size < 4:
                continue
            jitter = float(np.std(freqs) / (np.median(freqs) + 1e-12))
            if jitter > stable_tol:
                continue
            tones.append(
                Tone(
                    freq_hz=float(np.median(freqs)),
                    level_db=round(float(median_db[p]), 1),
                    stability=round(1.0 - jitter / stable_tol, 3),
                    band=self._band_of(float(np.median(freqs))),
                )
            )
        tones.sort(key=lambda t: t.level_db, reverse=True)
        return tones

    def _band_of(self, freq: float) -> str:
        """Map a frequency to its human-readable band name."""
        idx = max(0, int(np.searchsorted(BAND_EDGES, freq)) - 1)
        return BAND_NAMES[min(idx, len(BAND_NAMES) - 1)]

    def analyze_with_harmonics(self, x: NDArray[np.float64], min_prominence_db: float = 6.0,
                               stable_tol: float = 0.05) -> tuple[list[Tone], list[HarmonicSeries]]:
        """Analyze a signal and return detected tones along with grouped harmonic series."""
        tones = self.analyze(x, min_prominence_db=min_prominence_db, stable_tol=stable_tol)
        series = find_harmonic_series(tones)
        return tones, series


@dataclass
class SceneClassification:
    """Acoustic-scene classification for an audio recording.

    Attributes
    ----------
    scene_type : str
        One of "indoor_small_room", "indoor_large_room", "outdoor_urban",
        "outdoor_natural_water", "outdoor_windy", "outdoor_crowd", or "inconclusive".
    confidence : float
        Estimated confidence in [0.0, 1.0].
    supporting_metrics : dict
        Numeric details and evidence for the classification.
    """

    scene_type: str
    confidence: float
    supporting_metrics: dict


def estimate_rt60(sr: int, x: NDArray[np.float64]) -> float:
    """Estimate reverberation time (RT60) using transient decay fitting (T20 extrapolation).

    Parameters
    ----------
    sr : int
        Sample rate in Hz.
    x : NDArray[np.float64]
        Mono audio signal.

    Returns
    -------
    float
        Estimated RT60 in seconds.
    """
    samples = np.asarray(x, dtype=np.float64)
    if samples.size < sr * 0.2:
        return 0.15

    frame_len = max(128, int(0.02 * sr))
    hop = max(64, int(0.01 * sr))
    n_frames = (samples.size - frame_len) // hop
    if n_frames < 10:
        return 0.15

    # Compute short-time frame energy in dB
    shape = (n_frames, frame_len)
    strides = (samples.strides[0] * hop, samples.strides[0])
    frames = np.lib.stride_tricks.as_strided(samples, shape=shape, strides=strides)
    energy = np.mean(frames ** 2, axis=1)
    energy_db = 10.0 * np.log10(energy + 1e-12)

    # Find peaks with some prominence
    peaks, _ = signal.find_peaks(energy_db, distance=int(0.1 * sr / hop), prominence=6.0)
    rt60_candidates: list[float] = []

    dt = hop / float(sr)
    for p in peaks:
        # Trace decay until energy rises or drops by 25 dB
        peak_val = energy_db[p]
        end_idx = min(len(energy_db), p + int(1.5 * sr / hop))
        decay_segment = energy_db[p:end_idx] - peak_val

        # Look for T20 range: -5 dB to -25 dB
        t20_indices = np.where((decay_segment <= -5.0) & (decay_segment >= -25.0))[0]
        if len(t20_indices) >= 5:
            t = t20_indices * dt
            vals = decay_segment[t20_indices]
            # Linear regression: slope in dB/s
            slope, _ = np.polyfit(t, vals, 1)
            if slope < -5.0:  # Valid downward decay
                rt60 = float(-60.0 / slope)
                if 0.05 <= rt60 <= 5.0:
                    rt60_candidates.append(rt60)

    if rt60_candidates:
        return float(np.median(rt60_candidates))

    # Fallback: Schroeder backward integration approximation on entire envelope
    norm_energy = energy / (np.max(energy) + 1e-12)
    schroeder = np.cumsum(norm_energy[::-1])[::-1]
    schroeder_db = 10.0 * np.log10(schroeder / (schroeder[0] + 1e-12) + 1e-12)
    valid_pts = np.where((schroeder_db <= -5.0) & (schroeder_db >= -25.0))[0]
    if len(valid_pts) >= 5:
        t = valid_pts * dt
        slope, _ = np.polyfit(t, schroeder_db[valid_pts], 1)
        if slope < -2.0:
            return float(np.clip(-60.0 / slope, 0.05, 5.0))

    return 0.20


def classify_scene(sr: int, x: NDArray[np.float64]) -> SceneClassification:
    """Classify acoustic environment from reverberation, spectral distribution, and temporal dynamics.

    Parameters
    ----------
    sr : int
        Sample rate.
    x : NDArray[np.float64]
        Mono audio signal.

    Returns
    -------
    SceneClassification
        Acoustic scene classification with confidence and supporting metrics.
    """
    samples = np.asarray(x, dtype=np.float64)
    if samples.size == 0:
        return SceneClassification(
            scene_type="inconclusive",
            confidence=0.0,
            supporting_metrics={"reason": "empty_signal"},
        )

    # 1. RT60 Reverberation decay
    rt60_s = round(estimate_rt60(sr, samples), 3)

    # 2. Spectral power distribution across bands
    n_fft = min(2048, samples.size)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    fft_mag = np.abs(np.fft.rfft(samples[:n_fft]))
    psd = fft_mag ** 2
    total_power = np.sum(psd) + 1e-12

    low_power = np.sum(psd[freqs < 500]) / total_power
    mid_power = np.sum(psd[(freqs >= 500) & (freqs < 3000)]) / total_power
    high_power = np.sum(psd[(freqs >= 3000) & (freqs < 8000)]) / total_power
    water_band_power = np.sum(psd[(freqs >= 1000) & (freqs < 8000)]) / total_power

    # 3. Spectral Flatness
    eps = 1e-12
    log_psd = np.log(psd + eps)
    geo_mean = np.exp(np.mean(log_psd))
    arith_mean = np.mean(psd) + eps
    spectral_flatness = float(np.clip(geo_mean / arith_mean, 0.0, 1.0))

    # 4. Temporal RMS dynamics (variance over 100ms frames)
    frame_len = max(64, int(0.1 * sr))
    n_f = samples.size // frame_len
    if n_f > 1:
        truncated = samples[: n_f * frame_len].reshape(n_f, frame_len)
        frame_rms = np.sqrt(np.mean(truncated ** 2, axis=1))
        temporal_rms_variance = float(np.std(frame_rms) / (np.mean(frame_rms) + 1e-9))
    else:
        temporal_rms_variance = 0.1

    # Candidate scoring heuristics
    scores: dict[str, float] = {}

    # outdoor_natural_water: wideband noise (1k-8k), high flatness (>0.25), very steady envelope (low variance)
    water_score = (
        0.45 * min(1.0, water_band_power / 0.5)
        + 0.35 * min(1.0, spectral_flatness / 0.30)
        + 0.20 * max(0.0, 1.0 - temporal_rms_variance / 0.6)
    )
    if rt60_s > 0.45:
        water_score *= 0.6  # Natural water is typically outdoors
    scores["outdoor_natural_water"] = float(np.clip(water_score, 0.0, 1.0))

    # outdoor_windy: low-frequency dominant (<500Hz), gusting modulation (moderate-to-high temporal variance), dry RT60
    wind_score = (
        0.55 * min(1.0, low_power / 0.65)
        + 0.30 * min(1.0, temporal_rms_variance / 0.5)
        + 0.15 * max(0.0, 1.0 - rt60_s / 0.4)
    )
    scores["outdoor_windy"] = float(np.clip(wind_score, 0.0, 1.0))

    # indoor_large_room: long RT60 (>0.7s)
    if rt60_s >= 0.70:
        large_room_score = min(1.0, 0.60 + (rt60_s - 0.70) / 1.5)
    else:
        large_room_score = max(0.0, (rt60_s - 0.40) / 0.30) * 0.4
    scores["indoor_large_room"] = float(np.clip(large_room_score, 0.0, 1.0))

    # indoor_small_room: moderate RT60 (0.25s - 0.70s)
    if 0.25 <= rt60_s < 0.70:
        dist_from_center = abs(rt60_s - 0.45) / 0.25
        small_room_score = 0.80 - 0.35 * dist_from_center
    elif rt60_s < 0.25:
        small_room_score = max(0.0, rt60_s / 0.25) * 0.4
    else:
        small_room_score = max(0.0, 1.0 - (rt60_s - 0.70) / 0.5) * 0.3
    scores["indoor_small_room"] = float(np.clip(small_room_score, 0.0, 1.0))

    # outdoor_urban: traffic rumble (<500Hz), low-to-mid RT60, moderate flatness
    urban_score = (
        0.40 * min(1.0, low_power / 0.50)
        + 0.35 * max(0.0, 1.0 - rt60_s / 0.50)
        + 0.25 * min(1.0, temporal_rms_variance / 0.70)
    )
    scores["outdoor_urban"] = float(np.clip(urban_score, 0.0, 1.0))

    # outdoor_crowd: mid-band dominant (500-3000Hz), moderate variance, short RT60
    crowd_score = (
        0.50 * min(1.0, mid_power / 0.55)
        + 0.30 * max(0.0, 1.0 - rt60_s / 0.55)
        + 0.20 * min(1.0, temporal_rms_variance / 0.60)
    )
    scores["outdoor_crowd"] = float(np.clip(crowd_score, 0.0, 1.0))

    # Sort candidates by score descending
    sorted_candidates = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    top_scene, top_score = sorted_candidates[0]
    second_scene, second_score = sorted_candidates[1]

    supporting_metrics = {
        "rt60_s": rt60_s,
        "spectral_flatness": round(spectral_flatness, 4),
        "low_freq_ratio": round(float(low_power), 4),
        "mid_freq_ratio": round(float(mid_power), 4),
        "high_freq_ratio": round(float(high_power), 4),
        "temporal_rms_variance": round(temporal_rms_variance, 4),
        "candidate_scores": {k: round(v, 3) for k, v in sorted_candidates},
    }

    # Uncertainty / Inconclusive check:
    # If top score is low (<0.40) or margin between top two is razor thin (<0.12), emit inconclusive
    margin = top_score - second_score
    supporting_metrics["margin"] = round(margin, 3)

    if top_score < 0.40 or margin < 0.12:
        return SceneClassification(
            scene_type="inconclusive",
            confidence=round(top_score, 3),
            supporting_metrics=supporting_metrics,
        )

    return SceneClassification(
        scene_type=top_scene,
        confidence=round(top_score, 3),
        supporting_metrics=supporting_metrics,
    )


def to_ledger_events(
    tones: list[Tone] | None = None,
    scene: SceneClassification | None = None,
    clip_duration: float = 0.0,
) -> list:
    """Convert detected tones and scene classification into LedgerEvent instances."""
    from infudio.ledger import LedgerEvent

    events = []

    # 1. Environmental tones
    if tones:
        for t in tones:
            freq = t.freq_hz
            if 48.0 <= freq <= 52.0:
                label = "mains_hum_50hz"
            elif 58.0 <= freq <= 62.0:
                label = "mains_hum_60hz"
            elif 98.0 <= freq <= 102.0 or 118.0 <= freq <= 122.0 or 148.0 <= freq <= 152.0 or 178.0 <= freq <= 182.0:
                label = f"mains_harmonic_{int(round(freq))}hz"
            else:
                label = f"steady_tone_{int(round(freq))}hz"

            events.append(
                LedgerEvent(
                    start_time=0.0,
                    end_time=clip_duration,
                    source_module="environment",
                    label=label,
                    confidence=float(t.stability),
                    raw_metrics={
                        "freq_hz": round(t.freq_hz, 2),
                        "level_db": round(t.level_db, 1),
                        "stability": round(t.stability, 3),
                        "band": t.band,
                    },
                    metadata={"description": f"Environmental tone at {round(t.freq_hz, 1)} Hz ({t.band})"},
                )
            )

    # 2. Scene classification
    if scene:
        events.append(
            LedgerEvent(
                start_time=0.0,
                end_time=clip_duration,
                source_module="environment",
                label=scene.scene_type,
                confidence=float(scene.confidence),
                raw_metrics=scene.supporting_metrics,
                metadata={
                    "scene_type": scene.scene_type,
                    "description": f"Acoustic scene classification: {scene.scene_type} (conf: {scene.confidence:.0%})",
                },
            )
        )

    return events

