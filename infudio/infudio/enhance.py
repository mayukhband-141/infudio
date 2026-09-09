"""
Forensic Audio Enhancement and Noise Suppression Engine for Infudio.
Designed for surveillance audio, wiretaps, hidden mics, and courtroom evidence.
100% CPU-only, pure NumPy and SciPy.
"""

from __future__ import annotations

from typing import Any, Dict, Optional
import numpy as np
import scipy.signal
import scipy.io.wavfile

from infudio.audio_io import load_audio


def highpass_filter(
    data: np.ndarray,
    sr: int,
    cutoff_hz: float = 80.0,
    order: int = 4
) -> np.ndarray:
    """Attenuate low-frequency rumble, wind, and handling noise."""
    nyquist = 0.5 * sr
    norm_cutoff = min(cutoff_hz / nyquist, 0.99)
    if norm_cutoff <= 0.001:
        return data.copy()
    sos = scipy.signal.butter(order, norm_cutoff, btype="highpass", output="sos")
    if data.ndim == 1:
        return scipy.signal.sosfiltfilt(sos, data)
    return np.array([scipy.signal.sosfiltfilt(sos, data[:, ch]) for ch in range(data.shape[1])]).T


def lowpass_filter(
    data: np.ndarray,
    sr: int,
    cutoff_hz: float = 4000.0,
    order: int = 4
) -> np.ndarray:
    """Attenuate high-frequency hiss, preamp noise, and RF whine."""
    nyquist = 0.5 * sr
    norm_cutoff = min(cutoff_hz / nyquist, 0.99)
    if norm_cutoff <= 0.001:
        return data.copy()
    sos = scipy.signal.butter(order, norm_cutoff, btype="lowpass", output="sos")
    if data.ndim == 1:
        return scipy.signal.sosfiltfilt(sos, data)
    return np.array([scipy.signal.sosfiltfilt(sos, data[:, ch]) for ch in range(data.shape[1])]).T


def bandpass_filter(
    data: np.ndarray,
    sr: int,
    low_hz: float = 300.0,
    high_hz: float = 3400.0,
    order: int = 4
) -> np.ndarray:
    """Isolate human voice clarity band (standard telephone/forensic speech band)."""
    nyquist = 0.5 * sr
    low = max(low_hz / nyquist, 0.001)
    high = min(high_hz / nyquist, 0.99)
    if low >= high:
        return data.copy()
    sos = scipy.signal.butter(order, [low, high], btype="bandpass", output="sos")
    if data.ndim == 1:
        return scipy.signal.sosfiltfilt(sos, data)
    return np.array([scipy.signal.sosfiltfilt(sos, data[:, ch]) for ch in range(data.shape[1])]).T


def notch_hum_filter(
    data: np.ndarray,
    sr: int,
    base_freq_hz: float = 50.0,
    q: float = 30.0,
    harmonics: int = 3
) -> np.ndarray:
    """
    Remove electrical power grid hum (50 Hz or 60 Hz) and its prominent harmonics.
    """
    out = data.copy().astype(np.float64)
    nyquist = 0.5 * sr
    
    for h in range(1, harmonics + 1):
        target_f = base_freq_hz * h
        if target_f >= nyquist * 0.95:
            break
        b, a = scipy.signal.iirnotch(target_f, q, fs=sr)
        if out.ndim == 1:
            out = scipy.signal.filtfilt(b, a, out)
        else:
            for ch in range(out.shape[1]):
                out[:, ch] = scipy.signal.filtfilt(b, a, out[:, ch])
                
    return out


def spectral_subtraction_denoise(
    data: np.ndarray,
    sr: int,
    noise_reduce_db: float = 12.0,
    n_fft: int = 1024,
    hop_length: int = 256
) -> np.ndarray:
    """
    Stationary noise reduction via spectral subtraction.
    Estimates stationary background noise profile from the lowest-energy frames.
    """
    if len(data) < n_fft * 2:
        return data.copy()

    # Process channel by channel
    if data.ndim == 2 and data.shape[1] > 1:
        processed_channels = []
        for ch in range(data.shape[1]):
            denoised_ch = _spectral_subtraction_1d(
                data[:, ch], sr, noise_reduce_db, n_fft, hop_length
            )
            processed_channels.append(denoised_ch)
        return np.column_stack(processed_channels)
    else:
        sig = data[:, 0] if data.ndim == 2 else data
        return _spectral_subtraction_1d(sig, sr, noise_reduce_db, n_fft, hop_length)


def _spectral_subtraction_1d(
    sig: np.ndarray,
    sr: int,
    noise_reduce_db: float,
    n_fft: int,
    hop_length: int
) -> np.ndarray:
    f, t, Zxx = scipy.signal.stft(
        sig, fs=sr, nperseg=n_fft, noverlap=n_fft - hop_length, boundary="zeros"
    )
    mag = np.abs(Zxx)
    phase = np.angle(Zxx)

    # Estimate noise from the lowest 15% energy frames
    frame_energy = np.mean(mag ** 2, axis=0)
    num_noise_frames = max(2, int(0.15 * len(frame_energy)))
    quietest_idx = np.argsort(frame_energy)[:num_noise_frames]
    noise_mag = np.median(mag[:, quietest_idx], axis=1, keepdims=True)

    # Reduction factor
    alpha = 10.0 ** (noise_reduce_db / 20.0) - 1.0
    beta = 0.05  # Spectral floor to eliminate musical noise artifacts

    subtracted_mag = mag - (alpha * 0.4) * noise_mag
    clean_mag = np.maximum(subtracted_mag, beta * mag)

    # Reconstruct complex spectrum and inverse STFT
    clean_Zxx = clean_mag * np.exp(1j * phase)
    _, reconstructed = scipy.signal.istft(
        clean_Zxx, fs=sr, nperseg=n_fft, noverlap=n_fft - hop_length, boundary="zeros"
    )

    # Match original length
    if len(reconstructed) > len(sig):
        reconstructed = reconstructed[: len(sig)]
    elif len(reconstructed) < len(sig):
        reconstructed = np.pad(reconstructed, (0, len(sig) - len(reconstructed)))

    return reconstructed


def normalize_audio(data: np.ndarray, target_peak: float = 0.95) -> np.ndarray:
    """Normalize peak amplitude to target_peak (0.0 to 1.0)."""
    peak = np.max(np.abs(data))
    if peak <= 1e-9:
        return data.copy()
    return data * (target_peak / peak)


def enhance_audio(
    data: np.ndarray,
    sr: int,
    preset: str = "speech",
    denoise_db: float = 6.0,
    normalize: bool = True
) -> np.ndarray:
    """
    Apply forensic audio enhancement pipeline using preset or custom parameters.
    
    Presets:
      - 'speech': Voice isolation (300-3400 Hz bandpass + noise reduction + normalization)
      - 'clarity': Broad clarity band (200-4500 Hz bandpass + mild denoise)
      - 'rumble_cut': Attenuate low rumble (< 100 Hz)
      - 'hiss_cut': Attenuate high hiss (> 4000 Hz)
      - 'notch50': 50 Hz power grid hum notch
      - 'notch60': 60 Hz power grid hum notch
      - 'denoise_only': Spectral subtraction noise reduction only
    """
    sig = data.astype(np.float64).copy()
    preset = preset.lower()

    if preset == "speech":
        sig = highpass_filter(sig, sr, cutoff_hz=150.0)
        sig = lowpass_filter(sig, sr, cutoff_hz=3400.0)
        if denoise_db > 0:
            sig = spectral_subtraction_denoise(sig, sr, noise_reduce_db=denoise_db)
    elif preset == "clarity":
        sig = highpass_filter(sig, sr, cutoff_hz=180.0)
        sig = lowpass_filter(sig, sr, cutoff_hz=4800.0)
        if denoise_db > 0:
            sig = spectral_subtraction_denoise(sig, sr, noise_reduce_db=denoise_db * 0.7)
    elif preset == "rumble_cut":
        sig = highpass_filter(sig, sr, cutoff_hz=100.0)
    elif preset == "hiss_cut":
        sig = lowpass_filter(sig, sr, cutoff_hz=4000.0)
    elif preset == "notch50":
        sig = notch_hum_filter(sig, sr, base_freq_hz=50.0, harmonics=4)
    elif preset == "notch60":
        sig = notch_hum_filter(sig, sr, base_freq_hz=60.0, harmonics=4)
    elif preset == "denoise_only":
        if denoise_db > 0:
            sig = spectral_subtraction_denoise(sig, sr, noise_reduce_db=denoise_db)

    if normalize:
        sig = normalize_audio(sig, target_peak=0.95)

    return sig


def enhance_file(
    input_path: str,
    output_path: str,
    preset: str = "speech",
    denoise_db: float = 6.0,
    normalize: bool = True
) -> Dict[str, Any]:
    """
    Load an audio file, enhance it, and write the result to output_path.
    """
    sr, data = load_audio(input_path)
    peak_before = float(np.max(np.abs(data)))
    
    enhanced = enhance_audio(
        data, sr=sr, preset=preset, denoise_db=denoise_db, normalize=normalize
    )
    peak_after = float(np.max(np.abs(enhanced)))

    # Convert to 16-bit PCM for universal compatibility
    out_16 = np.clip(enhanced * 32767.0, -32768, 32767).astype(np.int16)
    scipy.io.wavfile.write(output_path, sr, out_16)

    duration = float(len(data) / sr if data.ndim == 1 else len(data) / sr)
    return {
        "input_path": input_path,
        "output_path": output_path,
        "sample_rate": sr,
        "duration": duration,
        "channels": 1 if data.ndim == 1 else data.shape[1],
        "preset": preset,
        "denoise_db": denoise_db,
        "peak_before": round(peak_before, 4),
        "peak_after": round(peak_after, 4),
    }
