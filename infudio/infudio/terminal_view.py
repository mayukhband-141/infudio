"""Lightweight ASCII/Unicode terminal audio visualizer."""

from __future__ import annotations

import numpy as np
from infudio.audio_io import read_wav
from infudio.features import FeatureExtractor, BAND_NAMES

BLOCKS = (" ", " ", "▂", "▃", "▄", "▅", "▆", "▇", "█")
ASCII_RAMP = (" ", ".", ":", "-", "=", "+", "*", "#", "%", "@")


def render_spectrogram(path: str, width: int = 70, height: int = 16, use_ascii: bool = False) -> str:
    """Render an audio spectrogram as a multi-line string for terminal output.

    Parameters
    ----------
    path : str
        Input WAV file path.
    width : int
        Number of horizontal columns (time bins).
    height : int
        Number of vertical rows (frequency bins).
    use_ascii : bool
        If True, use plain ASCII characters instead of Unicode blocks.

    Returns
    -------
    str
        Multi-line formatted spectrogram.
    """
    sr, data = read_wav(path)
    duration = data.size / sr
    fe = FeatureExtractor(sr)
    f, t, mag = fe.stft(data)
    if mag.size == 0:
        return "empty audio signal"

    db = 20.0 * np.log10(mag + 1e-12)
    vmin, vmax = -80.0, 0.0
    norm = np.clip((db - vmin) / (vmax - vmin), 0.0, 1.0)

    n_f, n_t = norm.shape
    t_bins = np.linspace(0, n_t, width + 1, dtype=int)
    f_bins = np.linspace(0, n_f, height + 1, dtype=int)

    grid = np.zeros((height, width))
    for r in range(height):
        r_lo, r_hi = f_bins[r], max(f_bins[r] + 1, f_bins[r + 1])
        for c in range(width):
            c_lo, c_hi = t_bins[c], max(t_bins[c] + 1, t_bins[c + 1])
            grid[r, c] = norm[r_lo:r_hi, c_lo:c_hi].mean()

    ramp = ASCII_RAMP if use_ascii else BLOCKS
    n_levels = len(ramp)

    lines: list[str] = []
    header = f"=== Spectrogram: {path} ({duration:.2f}s @ {sr}Hz) ==="
    lines.append(header)

    for r in reversed(range(height)):
        freq_val = f[min(n_f - 1, f_bins[r + 1])]
        freq_str = f"{freq_val:>5.0f}Hz |"
        row_chars = []
        for c in range(width):
            lvl = int(grid[r, c] * (n_levels - 1))
            row_chars.append(ramp[lvl])
        lines.append(freq_str + "".join(row_chars) + "|")

    axis = "       +" + "-" * width + "+"
    time_label = f"0.0s{' ' * max(0, width - 8)}{duration:.1f}s"
    lines.append(axis)
    lines.append("        " + time_label)

    spec = fe.compute(data)
    if spec is not None:
        lines.append("\n=== Frequency Band Energy ===")
        bands = spec["bands_db"]
        avg_bands = bands.mean(axis=1)
        min_b = float(avg_bands.min())
        max_b = float(avg_bands.max())
        span = max(1.0, max_b - min_b)
        bar_w = 30
        for name, val in zip(BAND_NAMES, avg_bands):
            filled = int(max(0, (val - min_b) / span) * bar_w)
            bar = "#" * filled + "-" * (bar_w - filled)
            lines.append(f"  {name:<11} [{bar}] {val:>5.1f} dB")

    return "\n".join(lines)
