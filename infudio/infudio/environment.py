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

