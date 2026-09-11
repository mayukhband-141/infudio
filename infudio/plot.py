"""Multi-panel feature visualization (waveform, spectrogram, bands, MFCC, RMS)."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402

from infudio.audio_io import read_wav
from infudio.features import FeatureExtractor, BAND_NAMES


def plot_file(path: str, output: str | None = None, show: bool = False) -> str | None:
    """Render a 5-panel feature PNG for a WAV file.

    Parameters
    ----------
    path : str
        Input WAV file path.
    output : str, optional
        Output PNG path.  Defaults to ``<basename>.png``.
    show : bool
        If True, display the plot interactively.

    Returns
    -------
    str or None
        The output path, or None if nothing was written.
    """
    sr, data = read_wav(path)
    fe = FeatureExtractor(sr)
    spec = fe.compute(data)
    if spec is None:
        raise ValueError("no frames to plot")

    t = spec["t"]
    fig, axes = plt.subplots(5, 1, figsize=(12, 14), sharex=True)

    ax = axes[0]
    time_axis = np.arange(data.size) / sr
    ax.plot(time_axis, data, linewidth=0.6)
    ax.set_ylabel("amplitude")
    ax.set_ylim(-1.05, 1.05)
    ax.set_title(f"{data.size / sr:.2f}s @ {sr}Hz")

    ax = axes[1]
    f, tt, mag = fe.stft(data)
    pcm = ax.pcolormesh(tt, f, 20.0 * np.log10(mag + 1e-12), shading="auto",
                        cmap="magma", norm=Normalize(vmin=-100, vmax=0))
    ax.set_ylabel("freq (Hz)")
    ax.set_ylim(0, sr / 2)
    fig.colorbar(pcm, ax=ax)

    ax = axes[2]
    ax.plot(t, spec["bands_db"].T, linewidth=0.8)
    ax.set_ylabel("band power (dB)")
    ax.legend(BAND_NAMES, fontsize=7, ncol=4)

    ax = axes[3]
    ax.imshow(spec["mfcc"], aspect="auto", origin="lower", interpolation="nearest")
    ax.set_ylabel("MFCC coeff")

    ax = axes[4]
    ax.plot(t, spec["rms_frame_db"], label="RMS (dB)")
    ax.plot(t, spec["onset_strength"], label="onset")
    ax.set_ylabel("level/onset")
    ax.legend(fontsize=7)
    ax.set_xlabel("time (s)")

    fig.tight_layout()
    if output:
        fig.savefig(output, dpi=120)
        print(f"wrote {output}")
    if show:
        plt.show()
    plt.close(fig)
    return output
