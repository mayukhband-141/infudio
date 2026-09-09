"""Test signal synthesis: sine, sweep, noise, burst, silence, concatenation."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.io import wavfile


def sine(freq_hz: float, sr: int, seconds: float, amp: float = 0.5, phase: float = 0.0) -> NDArray[np.float64]:
    """Generate a sine wave at *freq_hz* for *seconds* duration."""
    t = np.arange(int(sr * seconds)) / sr
    return amp * np.sin(2.0 * np.pi * freq_hz * t + phase)


def sweep(f0: float, f1: float, sr: int, seconds: float, amp: float = 0.5,
          kind: str = "log") -> NDArray[np.float64]:
    """Generate a frequency sweep from *f0* to *f1* Hz.

    Parameters
    ----------
    kind : str
        ``"log"`` for logarithmic sweep, anything else for linear.
    """
    t = np.arange(int(sr * seconds)) / sr
    if f0 <= 0 or f1 <= 0:
        raise ValueError(f"f0 and f1 must be positive, got f0={f0}, f1={f1}")
    if kind == "log":
        ratio = f1 / f0
        if abs(ratio - 1.0) < 1e-12:
            return sine(f0, sr, seconds, amp=amp)
        phase = 2.0 * np.pi * f0 * seconds * (np.exp(t / seconds * np.log(ratio)) - 1.0) / np.log(ratio)
    else:
        phase = 2.0 * np.pi * (f0 * t + 0.5 * (f1 - f0) / seconds * t ** 2)
    return amp * np.sin(phase)


def white_noise(sr: int, seconds: float, amp: float = 0.1, seed: int | None = None) -> NDArray[np.float64]:
    """Generate white Gaussian noise."""
    rng = np.random.default_rng(seed)
    return amp * rng.standard_normal(int(sr * seconds))


def burst(duration_s: float, sr: int, freq_hz: float = 1000.0, amp: float = 0.5,
          attack: float = 10e-3, release: float = 100e-3) -> NDArray[np.float64]:
    """Generate a short burst with attack/release envelope."""
    n = int(sr * duration_s)
    t = np.arange(n) / sr
    tone = amp * np.sin(2.0 * np.pi * freq_hz * t)
    env = np.ones(n)
    a = max(1, int(sr * attack))
    r = max(1, int(sr * release))
    env[:a] = np.linspace(0.0, 1.0, a)
    env[-r:] = np.linspace(1.0, 0.0, r)
    return tone * env


def silence(sr: int, seconds: float) -> NDArray[np.float64]:
    """Generate silence (zeros) for *seconds* duration."""
    return np.zeros(int(sr * seconds), dtype=np.float64)


def concatenate(*signals: NDArray[np.float64]) -> NDArray[np.float64]:
    """Concatenate multiple signals into one array."""
    return np.concatenate([np.asarray(s, dtype=np.float64) for s in signals])


def stereo_pair(left: NDArray[np.float64], right: NDArray[np.float64]) -> NDArray[np.float64]:
    """Combine two mono signals into a stereo pair (n, 2)."""
    l = np.asarray(left, dtype=np.float64)
    r = np.asarray(right, dtype=np.float64)
    n = min(l.size, r.size)
    return np.stack([l[:n], r[:n]], axis=1)


def write_wav(path: str, sr: int, data: NDArray[np.float64]) -> None:
    """Write audio data to a 16-bit WAV file, normalised by global peak."""
    data = np.asarray(data, dtype=np.float64)
    if data.size == 0:
        data16 = np.zeros(1, dtype=np.int16)
        wavfile.write(path, sr, data16)
        return
    peak = np.max(np.abs(data)) + 1e-12
    data16 = (data / peak * (2 ** 15 - 1)).astype(np.int16)
    wavfile.write(path, sr, data16)
