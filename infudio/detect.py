"""Event detector: state machine that groups anomalous frames into events."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from infudio.baseline import AdaptiveBaseline
from infudio.scorers import ZScoreScorer


@dataclass
class AnomalyEvent:
    """A detected anomalous event in an audio signal.

    Attributes
    ----------
    start : float
        Event start time in seconds.
    end : float
        Event end time in seconds.
    peak_loudness_db : float
        Peak loudness in dB during the event.
    baseline_db : float
        Baseline loudness in dB at the time of detection.
    loudness_boost_db : float
        Difference between peak and baseline loudness (dB).
    dominant_bands : list
        Top frequency bands driving the anomaly, as ``(name, z_score)`` pairs.
    novelty : float
        Spectral flux at event onset.
    kind : str
        Semantic label: ``"burst"``, ``"snap"``, ``"thump"``, or ``"tail"``.
    """

    start: float
    end: float
    peak_loudness_db: float
    baseline_db: float
    loudness_boost_db: float
    dominant_bands: list = field(default_factory=list)
    novelty: float = 0.0
    kind: str = "burst"

    def duration(self) -> float:
        """Return the event duration in seconds."""
        return self.end - self.start


class EventDetector:
    """Streaming event detector that ingests per-frame band power and flux.

    A frame is flagged as "high" when the scorer anomaly exceeds ``z_thresh``
    **and** the loudness boost exceeds ``min_boost_db``.  Consecutive high
    frames are grouped into ``AnomalyEvent`` objects.

    Parameters
    ----------
    band_names : tuple[str, ...]
        Names of the frequency bands.
    frame_rate : float
        Frames per second (sr / hop).
    z_thresh : float
        Anomaly score threshold to flag a frame.
    min_gap : float
        Seconds the signal must stay below threshold before closing an event.
    min_boost_db : float
        Minimum loudness boost over baseline to flag a frame.
    scorer : optional
        Anomaly scorer (``ZScoreScorer`` or ``ForestScorer``).  Defaults to
        ``ZScoreScorer`` with an ``AdaptiveBaseline``.
    """

    def __init__(self, band_names: tuple[str, ...], frame_rate: float, z_thresh: float = 4.0,
                 min_gap: float = 0.5, min_boost_db: float = 9.0, scorer=None) -> None:
        self.band_names = band_names
        self.frame_rate = frame_rate
        self.z_thresh = z_thresh
        self.min_gap = min_gap
        self.min_boost_db = min_boost_db
        self.n_bands = len(band_names)
        if scorer is None:
            scorer = ZScoreScorer(AdaptiveBaseline(self.n_bands, alpha=0.04))
        self.scorer = scorer
        self.baseline = scorer.baseline
        self._active: float | None = None
        self._peak: float = 0.0
        self._t_last_high: float | None = None
        self._t: float = 0.0
        self._last_z: NDArray[np.float64] | None = None

    def _tick(self, dt: float) -> None:
        self._t += dt

    def feed(self, bands_db: NDArray[np.float64], flux: float, dt: float = 1.0) -> list[AnomalyEvent]:
        """Process one frame and return any newly completed events."""
        events: list[AnomalyEvent] = []
        self.scorer.update(bands_db)
        self._tick(dt)
        if not self.scorer.is_warm():
            return events

        z = self.baseline.score(bands_db)
        self._last_z = z
        anom = self.scorer.score(bands_db)
        db = float(np.max(bands_db))
        base = float(np.max(self.baseline.mean))
        boost = db - base

        is_high = (anom >= self.z_thresh) and (boost >= self.min_boost_db)

        if is_high and self._active is None:
            self._active = self._t
            self._peak = db
            self._t_last_high = self._t
        elif is_high and self._active is not None:
            self._peak = max(self._peak, db)
            self._t_last_high = self._t

        if self._active is not None:
            if is_high:
                pass
            elif (self._t - self._t_last_high) > self.min_gap:
                dominant = self._dominant_bands(z)
                dur = self._t - self._active
                nov = round(float(flux), 4)
                events.append(
                    AnomalyEvent(
                        start=round(self._active, 2),
                        end=round(self._t, 2),
                        peak_loudness_db=round(self._peak, 1),
                        baseline_db=round(base, 1) if np.isfinite(base) else 0.0,
                        loudness_boost_db=round(self._peak - base, 1),
                        dominant_bands=dominant,
                        novelty=nov,
                        kind=self._kind(dominant, duration=dur, novelty=nov),
                    )
                )
                self._active = None
                self._peak = 0.0
                self._t_last_high = None
        return events

    def close(self) -> list[AnomalyEvent]:
        """Flush any trailing open event as a ``tail``."""
        if self._active is None:
            return []
        events = [
            AnomalyEvent(
                start=round(self._active, 2),
                end=round(self._t, 2),
                peak_loudness_db=round(self._peak, 1),
                baseline_db=round(float(np.max(self.baseline.mean)), 1),
                loudness_boost_db=round(self._peak - float(np.max(self.baseline.mean)), 1),
                dominant_bands=self._dominant_bands(self._last_z) if self._last_z is not None else [],
                novelty=0.0,
                kind="tail",
            )
        ]
        self._active = None
        return events

    def _dominant_bands(self, z: NDArray[np.float64], top: int = 2) -> list[tuple[str, float]]:
        idx = np.argsort(z)[-top:]
        return [(self.band_names[i], float(z[i])) for i in idx][::-1]

    def _kind(self, dominant: list[tuple[str, float]], duration: float = 0.0,
              novelty: float = 0.0) -> str:
        names = [b for b, _ in dominant]
        if "sub" in names:
            return "rumble" if duration > 0.8 else "thump"
        if "presence" in names or "brilliance" in names or "air" in names:
            if 0.0 < duration < 0.06:
                return "click"
            if "air" in names and "brilliance" in names and novelty < 0.3:
                return "hiss"
            return "snap"
        if ("mid" in names or "high_mid" in names) and novelty < 0.2 and duration > 0.3:
            return "whistle"
        return "burst"


def to_ledger_events(events: list[AnomalyEvent]) -> list:
    """Convert a list of AnomalyEvents into standardized LedgerEvents."""
    from infudio.ledger import LedgerEvent
    res: list[LedgerEvent] = []
    for e in events:
        conf = float(np.clip(0.3 + (e.loudness_boost_db / 30.0) * 0.5 + min(0.2, e.novelty), 0.1, 0.99))
        res.append(LedgerEvent(
            start_time=e.start,
            end_time=e.end,
            source_module="detect",
            label=e.kind,
            confidence=round(conf, 3),
            raw_metrics={
                "peak_loudness_db": e.peak_loudness_db,
                "baseline_db": e.baseline_db,
                "loudness_boost_db": e.loudness_boost_db,
                "novelty": e.novelty,
                "dominant_bands": e.dominant_bands,
            },
            metadata={
                "duration": e.duration(),
            },
        ))
    return res


def detect_file_anomalies(path: str, **kwargs) -> list[AnomalyEvent]:
    """Detect anomalous events in an audio file."""
    from infudio.analyze import analyze_file
    if "z_threshold" in kwargs and "z_thresh" not in kwargs:
        kwargs["z_thresh"] = kwargs.pop("z_threshold")
    return analyze_file(path, **kwargs)["events"]
