"""STFT-based audio feature extraction: bands, MFCC, spectral stats, ZCR, onset."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy import signal
from scipy.fft import dct
from scipy.signal import lfilter

BAND_NAMES: tuple[str, ...] = ("sub", "bass", "low_mid", "mid", "high_mid", "presence", "brilliance", "air")
BAND_EDGES: NDArray[np.float64] = np.array([20.0, 60.0, 120.0, 250.0, 500.0, 2000.0, 4000.0, 8000.0, 16000.0])

N_MELS: int = 40
N_MFCC: int = 13


def _mel_filterbank(sr: int, n_fft: int, n_mels: int = N_MELS,
                    fmin: float = 0.0, fmax: float | None = None) -> NDArray[np.float64]:
    """Build a triangular mel filterbank matrix of shape ``(n_mels, n_fft//2+1)``."""
    if fmax is None:
        fmax = sr / 2.0
    n_freq = n_fft // 2 + 1
    mel_hi = 2595.0 * np.log10(1.0 + fmax / 700.0)
    mel_lo = 2595.0 * np.log10(1.0 + fmin / 700.0)
    mels = np.linspace(mel_lo, mel_hi, n_mels + 2)
    hz = 700.0 * (10.0 ** (mels / 2595.0) - 1.0)
    bins = np.floor((n_fft + 1) * hz / sr).astype(int)
    filt = np.zeros((n_mels, n_freq))
    freqs = np.arange(n_freq)
    for i in range(n_mels):
        lo, mid, hi = int(bins[i]), int(bins[i + 1]), int(bins[i + 2])
        if mid > lo:
            filt[i, lo:mid] = (freqs[lo:mid] - lo) / (mid - lo)
        if hi > mid:
            filt[i, mid:hi] = (hi - freqs[mid:hi]) / (hi - mid)
    return filt


def compute_delta(feat: NDArray[np.float64], width: int = 5) -> NDArray[np.float64]:
    """Compute temporal delta coefficients along the last axis."""
    was_1d = (feat.ndim == 1)
    if was_1d:
        feat = feat[None, :]
    n_frames = feat.shape[1]
    if n_frames < 2:
        out = np.zeros_like(feat)
        return out[0] if was_1d else out
    half = max(1, width // 2)
    padded = np.pad(feat, ((0, 0), (half, half)), mode="edge")
    kernel = np.arange(-half, half + 1)
    denom = 2.0 * sum(i ** 2 for i in range(1, half + 1))
    delta = np.zeros_like(feat)
    for i in range(len(kernel)):
        delta += kernel[i] * padded[:, i:i + n_frames]
    out = delta / max(denom, 1e-6)
    return out[0] if was_1d else out


class FeatureExtractor:
    """Compute per-frame audio features via short-time Fourier transform.

    Parameters
    ----------
    sr : int
        Sample rate in Hz.
    n_fft : int
        FFT window size.
    hop : int
        Hop size in samples (frame advance).
    """

    def __init__(self, sr: int = 44100, n_fft: int = 2048, hop: int = 512) -> None:
        self.sr: int = sr
        self.n_fft: int = n_fft
        self.hop: int = hop
        self._win: NDArray[np.float64] = signal.get_window("hann", n_fft, fftbins=True)
        self._n_bands: int = len(BAND_NAMES)
        self._sumbin: NDArray[np.int_] = np.zeros(BAND_EDGES.size, dtype=int)
        for i, edge in enumerate(BAND_EDGES):
            self._sumbin[i] = int(edge * n_fft / sr)
        self._freq: NDArray[np.float64] = np.fft.rfftfreq(n_fft, 1.0 / sr)
        self._mel: NDArray[np.float64] = _mel_filterbank(sr, n_fft)

    def stft(self, x: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Compute the magnitude STFT. Returns ``(freqs, times, magnitude)``."""
        f, t, z = signal.stft(
            np.ascontiguousarray(x, dtype=np.float64),
            fs=self.sr,
            window=self._win,
            nperseg=self.n_fft,
            noverlap=self.n_fft - self.hop,
            detrend=False,
            padded=False,
            boundary=None,
        )
        return f, t, np.abs(z)

    def band_power_db(self, mag: NDArray[np.float64]) -> NDArray[np.float64]:
        """Compute per-band power in dB. Shape ``(n_bands, n_frames)``."""
        if mag.ndim == 1:
            mag = mag.reshape(-1, 1)
        power = mag ** 2
        n_frames = mag.shape[1]
        bands = np.zeros((self._n_bands, n_frames))
        for i in range(self._n_bands):
            lo = self._sumbin[i]
            hi = self._sumbin[i + 1]
            bands[i] = power[lo:hi].sum(axis=0)
        return 10.0 * np.log10(bands + 1e-12)

    def spectrum_stats(self, mag: NDArray[np.float64], frame: int) -> dict[str, float]:
        """Compute spectral centroid, spread, rolloff, flatness, and flux for one frame."""
        m = mag[:, frame]
        p = m ** 2
        total = p.sum()
        if total <= 0:
            return dict(centroid=0.0, spread=0.0, rolloff=0.0, flatness=0.0, flux=0.0)
        centroid = (self._freq * p).sum() / total
        spread = np.sqrt((p * (self._freq - centroid) ** 2).sum() / total)
        cutoff = 0.85 * total
        acc = np.cumsum(p)
        rolloff = self._freq[np.searchsorted(acc, cutoff)]
        geometric_mean = np.exp(np.log(p + 1e-12).mean())
        flatness = geometric_mean / (total / p.size + 1e-12)
        flux = 0.0
        if frame > 0:
            prev = mag[:, frame - 1] ** 2
            prev = prev / (prev.sum() + 1e-12)
            cur = p / (total + 1e-12)
            flux = np.sqrt(((cur - prev) ** 2).sum())
        return dict(centroid=centroid, spread=spread, rolloff=rolloff, flatness=flatness, flux=flux)

    def all_spectrum_stats(self, mag: NDArray[np.float64]) -> dict[str, NDArray[np.float64]]:
        """Vectorized spectral centroid, spread, rolloff, flatness, and flux across all frames."""
        p = mag ** 2
        totals = p.sum(axis=0)
        n_frames = mag.shape[1]
        if n_frames == 0:
            zeros = np.zeros(0)
            return dict(centroid=zeros, spread=zeros, rolloff=zeros, flatness=zeros, flux=zeros)
        nz_totals = np.where(totals <= 0, 1.0, totals)
        valid = totals > 0

        # Centroid
        freq_p = self._freq[:, None] * p
        centroid = np.where(valid, freq_p.sum(axis=0) / nz_totals, 0.0)

        # Spread
        dev = (self._freq[:, None] - centroid[None, :]) ** 2
        spread = np.where(valid, np.sqrt((p * dev).sum(axis=0) / nz_totals), 0.0)

        # Rolloff (85% energy cutoff)
        cutoffs = 0.85 * totals
        cumsum_p = np.cumsum(p, axis=0)
        idx = np.argmax(cumsum_p >= cutoffs[None, :], axis=0)
        rolloff = np.where(valid, self._freq[idx], 0.0)

        # Flatness
        geom_mean = np.exp(np.log(p + 1e-12).mean(axis=0))
        arith_mean = totals / p.shape[0] + 1e-12
        flatness = np.where(valid, geom_mean / arith_mean, 0.0)

        # Spectral flux
        flux = np.zeros(n_frames)
        if n_frames > 1:
            p_norm = p / (totals[None, :] + 1e-12)
            diff = p_norm[:, 1:] - p_norm[:, :-1]
            flux[1:] = np.sqrt((diff ** 2).sum(axis=0))

        return dict(centroid=centroid, spread=spread, rolloff=rolloff, flatness=flatness, flux=flux)

    def mel_db(self, mag: NDArray[np.float64]) -> NDArray[np.float64]:
        """Compute mel-scaled power in dB. Shape ``(n_mels, n_frames)``."""
        power = mag ** 2
        mel_power = self._mel @ power
        return 10.0 * np.log10(mel_power + 1e-12)

    def delta(self, feat: NDArray[np.float64], width: int = 5) -> NDArray[np.float64]:
        """Compute delta coefficients along the time axis."""
        return compute_delta(feat, width=width)

    def delta2(self, feat: NDArray[np.float64], width: int = 5) -> NDArray[np.float64]:
        """Compute delta-delta (acceleration) coefficients along the time axis."""
        return compute_delta(self.delta(feat, width=width), width=width)

    def mfcc(self, mag: NDArray[np.float64], n_mfcc: int = N_MFCC) -> NDArray[np.float64]:
        """Compute MFCC coefficients. Shape ``(n_mfcc, n_frames)``."""
        mel = self.mel_db(mag)
        return dct(mel, type=2, axis=0, norm="ortho")[:n_mfcc]

    def spectral_contrast(self, mag: NDArray[np.float64], n_contrast: int = 7) -> NDArray[np.float64]:
        """Compute spectral contrast per octave band. Shape ``(n_contrast, n_frames)``."""
        n_frames = mag.shape[1]
        contrast = np.zeros((n_contrast, n_frames))
        for i in range(n_contrast):
            lo_bin = self._sumbin[i]
            hi_bin = self._sumbin[i + 1]
            if hi_bin <= lo_bin:
                continue
            seg_db = 20.0 * np.log10(mag[lo_bin:hi_bin] + 1e-12)
            k = max(1, int(0.2 * (hi_bin - lo_bin)))
            idx = np.argsort(seg_db, axis=0)
            peaks = np.take_along_axis(seg_db, idx[-k:], axis=0).mean(axis=0)
            valleys = np.take_along_axis(seg_db, idx[:k], axis=0).mean(axis=0)
            contrast[i] = peaks - valleys
        return contrast

    def zero_crossing_rate(self, x: NDArray[np.float64], frame_indices: list[int]) -> NDArray[np.float64]:
        """Compute per-frame zero-crossing rate."""
        n_frames = len(frame_indices)
        zcr = np.zeros(n_frames)
        half = self.hop // 2
        for i, start in enumerate(frame_indices):
            seg = x[start - half:start + half + 1]
            if seg.size < 2:
                continue
            zcr[i] = (np.diff(np.signbit(seg)) != 0).sum() / (seg.size - 1)
        return zcr

    def onset_strength(self, flux: NDArray[np.float64]) -> NDArray[np.float64]:
        """Compute onset strength from spectral flux (rectified half-wave + IIR smooth)."""
        onset = np.maximum(flux - np.concatenate(([0.0], flux[:-1])), 0.0)
        onset = lfilter([1.0], [1.0, -0.9], onset)
        return onset

    def summary(self, x: NDArray[np.float64]) -> dict | None:
        """Return aggregate per-feature statistics (min/mean/max/std) across all frames.

        Returns ``None`` if the signal is too short to produce any frames.
        """
        spec = self.compute(x)
        if spec is None:
            return None
        arrays = {
            "bands_db": spec["bands_db"],
            "mfcc": spec["mfcc"],
            "mfcc_delta": spec["mfcc_delta"],
            "mfcc_delta2": spec["mfcc_delta2"],
            "spectral_contrast": spec["spectral_contrast"],
            "centroid": spec["centroid"],
            "spread": spec["spread"],
            "rolloff": spec["rolloff"],
            "flatness": spec["flatness"],
            "flux": spec["flux"],
            "zcr": spec["zcr"],
            "onset_strength": spec["onset_strength"],
            "rms_frame_db": spec["rms_frame_db"],
        }
        result: dict = {
            "sr": self.sr,
            "duration": round(x.size / self.sr, 3),
            "frame_rate": self.sr / self.hop,
            "rms_db": round(spec["rms_db"], 2),
            "frames": {},
        }
        for name, arr in arrays.items():
            result["frames"][name] = {
                "min": float(np.min(arr)),
                "max": float(np.max(arr)),
                "mean": float(np.mean(arr)),
                "std": float(np.std(arr)),
            }
        return result

    def rms_frame(self, x: NDArray[np.float64], frame_indices: list[int]) -> NDArray[np.float64]:
        """Compute per-frame RMS level in dB."""
        n_frames = len(frame_indices)
        rms = np.zeros(n_frames)
        half = self.hop // 2
        for i, start in enumerate(frame_indices):
            seg = x[start - half:start + half + 1]
            if seg.size == 0:
                continue
            rms[i] = np.sqrt((seg ** 2).mean() + 1e-12)
        return 20.0 * np.log10(rms + 1e-12)

    def compute(self, x: NDArray[np.float64]) -> dict | None:
        """Run the full feature pipeline and return all features, or ``None`` if empty."""
        x = np.asarray(x, dtype=np.float64)
        if x.size < self.n_fft:
            return None
        f, t, mag = self.stft(x)
        if mag.size == 0:
            return None
        bands_db = self.band_power_db(mag)
        rms_db = 10.0 * np.log10((x ** 2).mean() + 1e-12)
        n_frames = bands_db.shape[1]
        stats = self.all_spectrum_stats(mag)
        frame_starts = [int(round(ti * self.sr)) for ti in t]
        zcr = self.zero_crossing_rate(x, frame_starts)
        flux = stats["flux"]
        mfcc_mat = self.mfcc(mag)
        mfcc_delta = self.delta(mfcc_mat)
        mfcc_delta2 = self.delta2(mfcc_mat)
        return {
            "sr": self.sr,
            "frame_rate": self.sr / self.hop,
            "t": np.arange(n_frames) / (self.sr / self.hop),
            "rms_db": rms_db,
            "rms_frame_db": self.rms_frame(x, frame_starts),
            "bands_db": bands_db,
            "mfcc": mfcc_mat,
            "mfcc_delta": mfcc_delta,
            "mfcc_delta2": mfcc_delta2,
            "spectral_contrast": self.spectral_contrast(mag),
            "centroid": stats["centroid"],
            "spread": stats["spread"],
            "rolloff": stats["rolloff"],
            "flatness": stats["flatness"],
            "flux": flux,
            "zcr": zcr,
            "onset_strength": self.onset_strength(flux),
        }
