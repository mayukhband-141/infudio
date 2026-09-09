"""WAV file I/O, chunk iteration, and live microphone capture."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.io import wavfile


def _normalize_wav_data(data: np.ndarray) -> NDArray[np.float64]:
    """Normalise integer and floating-point audio data to [-1.0, 1.0) float64."""
    if data.dtype == np.uint8:
        return (data.astype(np.float64) - 128.0) / 128.0
    elif data.dtype.kind == "i":
        return data.astype(np.float64) / (np.iinfo(data.dtype).max + 1)
    elif data.dtype.kind == "f":
        return data.astype(np.float64)
    else:
        raise ValueError(f"unsupported wav dtype: {data.dtype}")


def read_wav(path: str) -> tuple[int, NDArray[np.float64]]:
    """Read a WAV file and return ``(sample_rate, mono_float64_data)``.

    Multi-channel files are down-mixed to mono.  Integer formats are
    normalised to ``[-1, 1)`` float64.
    """
    sr, data = wavfile.read(path)
    data = _normalize_wav_data(data)
    if data.ndim > 1:
        data = data.mean(axis=1)
    return sr, data


def read_wav_channels(path: str) -> tuple[int, list[NDArray[np.float64]]]:
    """Read a WAV file and return ``(sample_rate, [channel_0, channel_1, ...])``.

    Each channel is returned as a 1D float64 array normalized to ``[-1, 1)``.
    """
    sr, data = wavfile.read(path)
    data = _normalize_wav_data(data)
    if data.ndim == 1:
        return sr, [data]
    return sr, [data[:, ch] for ch in range(data.shape[1])]


def read_audio(path: str) -> tuple[int, NDArray[np.float64]]:
    """Read an audio file (WAV, FLAC, OGG, MP3) and return ``(sample_rate, mono_float64_data)``.

    Multi-channel files are down-mixed to mono.
    """
    import os
    ext = os.path.splitext(path)[1].lower()
    if ext != ".wav":
        try:
            import soundfile as sf
            data, sr = sf.read(path, dtype="float64")
            if data.ndim > 1:
                data = data.mean(axis=1)
            return sr, np.asarray(data, dtype=np.float64)
        except ImportError as e:
            raise RuntimeError(
                f"reading '{ext}' files requires soundfile. Install with: pip install soundfile"
            ) from e
    return read_wav(path)


def read_audio_channels(path: str) -> tuple[int, list[NDArray[np.float64]]]:
    """Read an audio file and return ``(sample_rate, [channel_0, channel_1, ...])``."""
    import os
    ext = os.path.splitext(path)[1].lower()
    if ext != ".wav":
        try:
            import soundfile as sf
            data, sr = sf.read(path, dtype="float64")
            if data.ndim == 1:
                return sr, [np.asarray(data, dtype=np.float64)]
            return sr, [np.asarray(data[:, ch], dtype=np.float64) for ch in range(data.shape[1])]
        except ImportError as e:
            raise RuntimeError(
                f"reading '{ext}' files requires soundfile. Install with: pip install soundfile"
            ) from e
    return read_wav_channels(path)


def iter_wav_chunks(path: str, chunk_seconds: float):
    """Yield ``(sr, chunk)`` pairs from a WAV file, each *chunk_seconds* long."""
    sr, data = read_wav(path)
    n_per_chunk = max(1, int(sr * chunk_seconds))
    for i in range(0, data.size, n_per_chunk):
        yield sr, data[i:i + n_per_chunk]


def iter_live_chunks(seconds: float | None = None, chunk_seconds: float = 1.0,
                     sr: int = 48000, device: int | None = None,
                     channels: int = 1):
    """Yield ``(sr, chunk)`` pairs from a live microphone stream.

    Parameters
    ----------
    seconds : float, optional
        Total capture duration.  ``None`` runs until the caller stops iteration.
    chunk_seconds : float
        Length of each yielded chunk in seconds.
    sr : int
        Sample rate.
    device : int, optional
        sounddevice input device index.
    channels : int
        Number of input channels (down-mixed to mono).
    """
    try:
        import sounddevice as sd
    except ImportError as e:
        raise RuntimeError(
            "sounddevice is required for live capture. Install with: pip install infudio"
        ) from e
    n_chunk = int(sr * chunk_seconds)
    from collections import deque
    buffer: deque[NDArray[np.float64]] = deque()
    total_samples: int = 0
    try:
        stream = sd.InputStream(
            samplerate=sr,
            channels=channels,
            dtype="float32",
            device=device,
            blocksize=int(sr * 0.1),
        )
    except sd.PortAudioError as e:
        raise RuntimeError(
            f"could not open audio input device {device!r} (channels={channels}, "
            f"sr={sr}): {e}. Pass a valid --device index (see `python -m "
            "sounddevice` to list devices)."
        ) from e
    stream.start()
    elapsed: float = 0.0
    try:
        while True:
            frame, _ = stream.read(int(sr * 0.1))
            if frame.ndim > 1:
                frame = frame.mean(axis=1)
            buf = frame.ravel().astype(np.float64)
            buffer.append(buf)
            total_samples += buf.size
            elapsed += buf.size / sr
            while total_samples >= n_chunk:
                joined = np.concatenate(list(buffer))
                yield sr, joined[:n_chunk].copy()
                leftover = joined[n_chunk:]
                buffer.clear()
                if leftover.size > 0:
                    buffer.append(leftover)
                total_samples = leftover.size
            if seconds is not None and elapsed >= seconds:
                break
    finally:
        stream.stop()
        stream.close()


# Convenient alias
load_audio = read_audio
