"""Live microphone anomaly detection via streaming feature extraction."""

from __future__ import annotations

import json
import time

import numpy as np
from numpy.typing import NDArray

from infudio.audio_io import iter_live_chunks
from infudio.features import FeatureExtractor, BAND_NAMES
from infudio.detect import EventDetector, AnomalyEvent


def _event_to_dict(e: AnomalyEvent, delay: float) -> dict:
    """Serialize an anomaly event to a JSON-compatible dict."""
    return {
        "type": "event",
        "kind": e.kind,
        "start": round(e.start, 3),
        "end": round(e.end, 3),
        "delay": round(delay, 3),
        "peak_loudness_db": round(e.peak_loudness_db, 1),
        "loudness_boost_db": round(e.loudness_boost_db, 1),
        "dominant_bands": [
            {"name": name, "z": round(z, 1)} for name, z in e.dominant_bands
        ],
    }


class LiveListener:
    """Streaming anomaly detector for live microphone input.

    Parameters
    ----------
    sr : int
        Sample rate.
    chunk_seconds : float
        Length of each analysis chunk in seconds.
    z_thresh : float
        Anomaly score threshold.
    min_gap : float
        Gap required to close an event (seconds).
    min_boost_db : float
        Minimum loudness boost to flag a frame.
    warn_below_db : float
        RMS threshold for low-level warning.
    warn_above_db : float
        RMS threshold for high-level warning.
    """

    def __init__(self, sr: int = 48000, chunk_seconds: float = 1.0, z_thresh: float = 4.0,
                 min_gap: float = 0.5, min_boost_db: float = 9.0,
                 warn_below_db: float = -45.0, warn_above_db: float = -3.0) -> None:
        self.sr: int = sr
        self.chunk_seconds: float = chunk_seconds
        self.fe = FeatureExtractor(sr)
        self.det = EventDetector(BAND_NAMES, self.sr / self.fe.hop,
                                 z_thresh=z_thresh, min_gap=min_gap, min_boost_db=min_boost_db)
        self.warn_below_db: float = warn_below_db
        self.warn_above_db: float = warn_above_db
        self.t0: float = time.monotonic()
        self._carry: NDArray[np.float64] = np.zeros(0, dtype=np.float64)

    def _elapsed(self) -> float:
        return time.monotonic() - self.t0

    def process_chunk(self, sr: int, x: NDArray[np.float64], print_fn=print, emit_json=None) -> int:
        """Process one audio chunk and print any detected events. Returns event count."""
        x = np.asarray(x, dtype=np.float64)
        if self._carry.size > 0:
            x_full = np.concatenate([self._carry, x])
        else:
            x_full = x

        if x_full.size < self.fe.n_fft:
            self._carry = x_full.copy()
            return 0

        spec = self.fe.compute(x_full)
        if spec is None or spec["bands_db"].shape[1] == 0:
            self._carry = x_full.copy()
            return 0

        n_frames = spec["bands_db"].shape[1]
        consumed_samples = n_frames * self.fe.hop
        if consumed_samples < x_full.size:
            self._carry = x_full[consumed_samples:].copy()
        else:
            self._carry = np.zeros(0, dtype=np.float64)

        count = 0
        for i in range(spec["bands_db"].shape[1]):
            events = self.det.feed(
                spec["bands_db"][:, i],
                spec["flux"][i],
                dt=1.0 / spec["frame_rate"],
            )
            for e in events:
                count += 1
                delay = self._elapsed()
                if emit_json is not None:
                    emit_json(_event_to_dict(e, delay))
                bands = " ".join(f"{name}(z={z:.1f})" for name, z in e.dominant_bands)
                print_fn(
                    f"[{delay:7.1f}s] EVENT {e.kind}: "
                    f"{e.start:.2f}s-{e.end:.2f}s peak={e.peak_loudness_db:.1f}dB "
                    f"boost={e.loudness_boost_db:.1f}dB bands: {bands}"
                )
        rms = 10.0 * np.log10((x ** 2).mean() + 1e-12)
        if rms < self.warn_below_db:
            print_fn(f"[{self._elapsed():7.1f}s] level low ({rms:.1f}dB)")
            if emit_json is not None:
                emit_json({"type": "level", "level": "low", "rms_db": round(rms, 1)})
        elif rms > self.warn_above_db:
            print_fn(f"[{self._elapsed():7.1f}s] level high ({rms:.1f}dB)")
            if emit_json is not None:
                emit_json({"type": "level", "level": "high", "rms_db": round(rms, 1)})
        return count

    def run(self, seconds: float | None = None, device: int | None = None,
            channels: int = 1, print_fn=print, emit_json=None) -> list[AnomalyEvent]:
        """Stream from the microphone and detect events until stopped.

        Returns any trailing open events flushed on close.
        """
        closing_events: list[AnomalyEvent] = []
        for sr, chunk in iter_live_chunks(seconds=seconds, chunk_seconds=self.chunk_seconds,
                                          sr=self.sr, device=device, channels=channels):
            self.process_chunk(sr, chunk, print_fn=print_fn, emit_json=emit_json)
        closing_events.extend(self.det.close())
        if closing_events:
            for e in closing_events:
                elapsed = self._elapsed()
                print_fn(f"[{elapsed:7.1f}s] TRAILING {e.kind}: {e.start:.2f}s")
                if emit_json is not None:
                    emit_json({**_event_to_dict(e, elapsed), "kind": "trailing_" + e.kind})
        return closing_events
