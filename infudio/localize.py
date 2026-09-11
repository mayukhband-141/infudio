"""Sound localization: GCC-PHAT delay estimation, azimuth, distance ratio."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

SPEED_OF_SOUND: float = 343.0


def gcc_phat_delay(x: NDArray[np.float64], y: NDArray[np.float64], sr: int,
                   max_tau: float | None = None) -> float:
    """Estimate the inter-channel time delay using GCC-PHAT.

    Parameters
    ----------
    x, y : array-like
        Mono audio signals from two channels.
    sr : int
        Sample rate.
    max_tau : float, optional
        Maximum delay in seconds to consider.

    Returns
    -------
    float
        Estimated delay in seconds (positive means *y* leads *x*).
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = min(x.size, y.size)
    if n < 2:
        return 0.0
    nfft = 1 << (n - 1).bit_length()
    x = x[:n] - x[:n].mean()
    y = y[:n] - y[:n].mean()
    X = np.fft.rfft(x, nfft)
    Y = np.fft.rfft(y, nfft)
    cross = np.conj(X) * Y
    cross = cross / (np.abs(cross) + 1e-12)
    r = np.fft.irfft(cross, nfft)
    lag = int(np.argmax(np.abs(r)))
    if lag > nfft // 2:
        lag -= nfft
    if max_tau is not None:
        max_samples = min(int(max_tau * sr), nfft // 2)
        if abs(lag) <= max_samples:
            return float(lag / sr)
        best = 0
        best_val = -1.0
        for cand in range(-max_samples, max_samples + 1):
            idx = (cand + nfft) % nfft
            val = np.abs(r[idx])
            if val > best_val:
                best_val = val
                best = cand
        return float(best / sr)
    return float(lag / sr)


def estimate_azimuth(delay_s: float, mic_spacing_m: float, sr: int,
                     ref_angle_deg: float = 0.0) -> float:
    """Map a time delay to azimuth in degrees via arcsin.

    Parameters
    ----------
    delay_s : float
        Inter-channel delay in seconds.
    mic_spacing_m : float
        Distance between microphones in metres.
    sr : int
        Sample rate.
    ref_angle_deg : float
        Reference angle offset in degrees.

    Returns
    -------
    float
        Azimuth in degrees (clamped to ±90°).
    """
    raw = delay_s * SPEED_OF_SOUND / max(mic_spacing_m, 1e-6)
    clamped = np.clip(raw, -1.0, 1.0)
    return float(np.degrees(np.arcsin(clamped)) + ref_angle_deg)


def estimate_distance_ratio(reference_db: float, measured_db: float) -> float:
    """Compute the inverse-square-law distance ratio from two dB levels."""
    return float(10.0 ** ((reference_db - measured_db) / 20.0))


class DirectionLocalizer:
    """Estimate sound source direction from a two-channel recording.

    Parameters
    ----------
    sr : int
        Sample rate.
    mic_spacing_m : float
        Microphone spacing in metres.
    ref_angle_deg : float
        Reference angle offset in degrees.
    """

    def __init__(self, sr: int, mic_spacing_m: float = 0.15, ref_angle_deg: float = 0.0) -> None:
        self.sr: int = sr
        self.mic_spacing_m: float = mic_spacing_m
        self.ref_angle_deg: float = ref_angle_deg

    def locate(self, channels: list[NDArray[np.float64]], ref_db: float | None = None) -> dict | None:
        """Estimate azimuth from two audio channels.

        Parameters
        ----------
        channels : list
            Two mono audio arrays.
        ref_db : float, optional
            If provided, also compute ``distance_ratio_to_ref``.

        Returns
        -------
        dict or None
            ``{"delay_s": ..., "azimuth_deg": ...}`` (plus ``distance_ratio_to_ref`` if *ref_db* given).
        """
        if len(channels) < 2:
            return None
        delay = gcc_phat_delay(channels[0], channels[1], self.sr)
        azimuth = estimate_azimuth(delay, self.mic_spacing_m, self.sr, self.ref_angle_deg)
        result: dict = {"delay_s": round(delay, 5), "azimuth_deg": round(azimuth, 1)}
        if ref_db is not None and len(channels) >= 1:
            measured = 20.0 * np.log10(np.abs(channels[0]).mean() + 1e-12)
            result["distance_ratio_to_ref"] = round(estimate_distance_ratio(ref_db, measured), 2)
        return result


def to_ledger_events(loc_result: dict | None, start_time: float = 0.0, end_time: float = 0.0) -> list:
    """Convert a DirectionLocalizer result dict to a list of LedgerEvent instances."""
    if not loc_result:
        return []
    from infudio.ledger import LedgerEvent
    azimuth = loc_result.get("azimuth_deg")
    label = f"azimuth_{azimuth:+.1f}deg" if azimuth is not None else "direction_unknown"
    metrics = {k: v for k, v in loc_result.items()}
    return [
        LedgerEvent(
            start_time=start_time,
            end_time=end_time,
            source_module="localize",
            label=label,
            confidence=0.85 if azimuth is not None else 0.5,
            raw_metrics=metrics,
            metadata={"description": f"Direction of arrival: {azimuth}° azimuth"},
        )
    ]

