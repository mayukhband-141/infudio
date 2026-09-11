"""End-to-end analysis orchestration for audio files and signals."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from infudio.audio_io import read_wav
from infudio.detect import AnomalyEvent, EventDetector
from infudio.environment import EnvironmentAnalyzer, Tone
from infudio.features import FeatureExtractor, BAND_NAMES


def analyze_signal(sr: int, x: NDArray[np.float64], z_thresh: float = 4.0,
                   min_gap: float = 0.5, min_boost_db: float = 9.0,
                   min_prominence_db: float = 6.0, scorer=None) -> dict:
    """Run the full detection + environment pipeline on a mono signal.

    Returns a dict with keys: ``sr``, ``duration``, ``rms_db``, ``events``, ``tones``.
    """
    x = np.asarray(x, dtype=np.float64)
    fe = FeatureExtractor(sr)
    spec = fe.compute(x)
    if spec is None:
        return {
            "sr": sr,
            "duration": round(x.size / sr, 3) if sr > 0 else 0.0,
            "rms_db": 0.0,
            "events": [],
            "tones": [],
        }
    det = EventDetector(BAND_NAMES, spec["frame_rate"], z_thresh, min_gap, min_boost_db, scorer=scorer)
    events: list[AnomalyEvent] = []
    n_frames = spec["bands_db"].shape[1]
    for i in range(n_frames):
        events.extend(det.feed(spec["bands_db"][:, i], spec["flux"][i], dt=1.0 / spec["frame_rate"]))
    events.extend(det.close())
    tones: list[Tone] = EnvironmentAnalyzer(sr).analyze(x, min_prominence_db=min_prominence_db)
    tones.sort(key=lambda t: t.level_db, reverse=True)
    return {
        "sr": sr,
        "duration": round(x.size / sr, 3),
        "rms_db": round(spec["rms_db"], 1),
        "events": events,
        "tones": tones,
        "scorer": det.scorer,
    }


def analyze_file(path: str, *args, **kwargs) -> dict:
    """Run ``analyze_signal`` on a WAV file path."""
    sr, data = read_wav(path)
    result = analyze_signal(sr, data, *args, **kwargs)
    result["file"] = path
    return result


class AudioAnalyzer:
    """High-level Python API for end-to-end audio intelligence analysis.

    Parameters
    ----------
    z_thresh : float
        Anomaly threshold to flag an event.
    scorer : str or object
        Scorer name ('z', 'mad', 'rolling', 'mahalanobis', 'forest', 'lof') or scorer instance.
    min_gap : float
        Minimum gap in seconds before closing an event.
    min_boost_db : float
        Minimum loudness boost (dB) over baseline.
    min_prominence_db : float
        Minimum peak prominence (dB) for environmental tone detection.
    """

    def __init__(self, z_thresh: float = 4.0, scorer: str = "z", min_gap: float = 0.5,
                 min_boost_db: float = 9.0, min_prominence_db: float = 6.0) -> None:
        self.z_thresh = z_thresh
        self.scorer_name = scorer
        self.min_gap = min_gap
        self.min_boost_db = min_boost_db
        self.min_prominence_db = min_prominence_db

    def analyze(self, source: str | NDArray[np.float64], sr: int | None = None) -> dict:
        """Run analysis on an audio file path or in-memory numpy array.

        Returns a dict with: ``sr``, ``duration``, ``rms_db``, ``events``, ``tones``, ``scorer``
        (and ``file`` if a path was passed).
        """
        scorer = None
        if isinstance(self.scorer_name, str) and self.scorer_name != "z":
            from infudio.scorers import build_scorer

            class _DummyArgs:
                window = 128
                history = 400
                refit = 30
                seed = 0
                n_estimators = 100
                contamination = 0.05
                n_neighbors = 20
                alpha = 0.04
                warmup = 40
                reg = 1.0

            scorer = build_scorer(self.scorer_name, len(BAND_NAMES), _DummyArgs())
        elif not isinstance(self.scorer_name, str):
            scorer = self.scorer_name

        if isinstance(source, str):
            return analyze_file(
                source,
                z_thresh=self.z_thresh,
                min_gap=self.min_gap,
                min_boost_db=self.min_boost_db,
                min_prominence_db=self.min_prominence_db,
                scorer=scorer,
            )
        if sr is None:
            raise ValueError("sample rate 'sr' must be provided when analyzing an in-memory array")
        return analyze_signal(
            sr,
            source,
            z_thresh=self.z_thresh,
            min_gap=self.min_gap,
            min_boost_db=self.min_boost_db,
            min_prominence_db=self.min_prominence_db,
            scorer=scorer,
        )
