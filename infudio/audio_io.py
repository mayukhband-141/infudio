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


VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v", ".flv", ".wmv", ".ts", ".3gp"}
AUDIO_EXTENSIONS = {".mp3", ".flac", ".ogg", ".m4a", ".aac", ".wma", ".opus"}


def extract_audio_ffmpeg(
    path: str,
    target_sr: int | None = None,
    mono: bool = True,
) -> tuple[int, NDArray[np.float64] | list[NDArray[np.float64]]]:
    """Extract audio from video or audio files using FFmpeg via pipe.

    Returns (sample_rate, mono_data) if mono=True, or (sample_rate, [ch0, ch1, ...]) if mono=False.
    """
    import io
    import shutil
    import subprocess

    if not shutil.which("ffmpeg"):
        raise RuntimeError(
            "FFmpeg is not installed or not found on PATH. "
            "Please install FFmpeg to process video and non-WAV media."
        )

    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(path), "-vn", "-acodec", "pcm_s16le"]
    if mono:
        cmd.extend(["-ac", "1"])
    if target_sr is not None:
        cmd.extend(["-ar", str(target_sr)])
    cmd.extend(["-f", "wav", "pipe:1"])

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    stdout_data, stderr_data = proc.communicate()
    if proc.returncode != 0 or not stdout_data:
        err_msg = stderr_data.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"FFmpeg failed to extract audio from '{path}': {err_msg}")

    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", wavfile.WavFileWarning)
        sr, data = wavfile.read(io.BytesIO(stdout_data))
    norm_data = _normalize_wav_data(data)
    if mono:
        if norm_data.ndim > 1:
            norm_data = norm_data.mean(axis=1)
        return sr, norm_data
    else:
        if norm_data.ndim == 1:
            return sr, [norm_data]
        return sr, [norm_data[:, ch] for ch in range(norm_data.shape[1])]


def read_wav(path: str) -> tuple[int, NDArray[np.float64]]:
    """Read a WAV file and return ``(sample_rate, mono_float64_data)``.

    Multi-channel files are down-mixed to mono. Integer formats are
    normalised to ``[-1, 1)`` float64. Automatically falls back to FFmpeg
    for video containers and non-standard WAV files.
    """
    import os
    ext = os.path.splitext(path)[1].lower()
    if ext in VIDEO_EXTENSIONS:
        return extract_audio_ffmpeg(path, mono=True)

    try:
        sr, data = wavfile.read(path)
        data = _normalize_wav_data(data)
        if data.ndim > 1:
            data = data.mean(axis=1)
        return sr, data
    except Exception:
        import shutil
        if shutil.which("ffmpeg"):
            return extract_audio_ffmpeg(path, mono=True)
        raise


def read_wav_channels(path: str) -> tuple[int, list[NDArray[np.float64]]]:
    """Read a WAV file and return ``(sample_rate, [channel_0, channel_1, ...])``.

    Each channel is returned as a 1D float64 array normalized to ``[-1, 1)``.
    Automatically falls back to FFmpeg for video containers and non-standard WAV files.
    """
    import os
    ext = os.path.splitext(path)[1].lower()
    if ext in VIDEO_EXTENSIONS:
        return extract_audio_ffmpeg(path, mono=False)

    try:
        sr, data = wavfile.read(path)
        data = _normalize_wav_data(data)
        if data.ndim == 1:
            return sr, [data]
        return sr, [data[:, ch] for ch in range(data.shape[1])]
    except Exception:
        import shutil
        if shutil.which("ffmpeg"):
            return extract_audio_ffmpeg(path, mono=False)
        raise


def read_audio(path: str) -> tuple[int, NDArray[np.float64]]:
    """Read an audio or video file and return ``(sample_rate, mono_float64_data)``.

    Multi-channel files are down-mixed to mono.
    """
    import os
    ext = os.path.splitext(path)[1].lower()
    if ext in VIDEO_EXTENSIONS:
        return extract_audio_ffmpeg(path, mono=True)
    if ext != ".wav":
        try:
            import soundfile as sf
            data, sr = sf.read(path, dtype="float64")
            if data.ndim > 1:
                data = data.mean(axis=1)
            return sr, np.asarray(data, dtype=np.float64)
        except ImportError as e:
            import shutil
            if shutil.which("ffmpeg"):
                try:
                    return extract_audio_ffmpeg(path, mono=True)
                except Exception:
                    pass
            raise RuntimeError(
                f"reading '{ext}' files requires soundfile. Install with: pip install soundfile"
            ) from e
    return read_wav(path)


def read_audio_channels(path: str) -> tuple[int, list[NDArray[np.float64]]]:
    """Read an audio or video file and return ``(sample_rate, [channel_0, channel_1, ...])``."""
    import os
    ext = os.path.splitext(path)[1].lower()
    if ext in VIDEO_EXTENSIONS:
        return extract_audio_ffmpeg(path, mono=False)
    if ext != ".wav":
        try:
            import soundfile as sf
            data, sr = sf.read(path, dtype="float64")
            if data.ndim == 1:
                return sr, [np.asarray(data, dtype=np.float64)]
            return sr, [np.asarray(data[:, ch], dtype=np.float64) for ch in range(data.shape[1])]
        except ImportError as e:
            import shutil
            if shutil.which("ffmpeg"):
                try:
                    return extract_audio_ffmpeg(path, mono=False)
                except Exception:
                    pass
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
    except (ImportError, OSError) as e:
        raise RuntimeError(
            "sounddevice and PortAudio library are required for live capture. "
            "Install with: pip install infudio (and ensure libportaudio is installed)"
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
