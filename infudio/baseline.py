"""Adaptive running baseline using Welford-style EMA for anomaly detection."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


class AdaptiveBaseline:
    """Per-band running mean and variance via exponential moving average.

    During the first ``warmup`` frames the decay is ``1/(count+1)`` (batch
    mean), then switches to a fixed ``alpha`` for steady-state tracking.

    Parameters
    ----------
    ndim : int
        Number of feature dimensions (bands).
    alpha : float
        EMA decay rate after warmup.
    warmup : int
        Number of frames before switching to fixed-alpha decay.
    min_std : float
        Floor on ``std()`` to prevent division by zero on flat signals.
    """

    def __init__(self, ndim: int, alpha: float = 0.04, warmup: int = 40, min_std: float = 1.0) -> None:
        self.ndim: int = ndim
        self.alpha: float = alpha
        self.min_std: float = min_std
        self.warmup: int = warmup
        self.count: int = 0
        self.mean: NDArray[np.float64] = np.zeros(ndim)
        self.m2: NDArray[np.float64] = np.zeros(ndim)

    def update(self, vec: NDArray[np.float64]) -> None:
        """Incorporate a new observation vector into the running baseline."""
        vec = np.asarray(vec, dtype=np.float64)
        if self.count < self.warmup:
            decay = 1.0 / (self.count + 1)
        else:
            decay = self.alpha
        self.count += 1
        delta = vec - self.mean
        self.mean += decay * delta
        if self.count > 1:
            self.m2 += decay * (delta ** 2 - self.m2) * (1 - decay)
        if self.count == 1:
            self.m2 = np.zeros(self.ndim)
            self.mean = vec.copy()

    def std(self) -> NDArray[np.float64]:
        """Current per-band standard deviation (floored at ``min_std``)."""
        return np.sqrt(self.m2) + self.min_std

    def score(self, vec: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the z-score of *vec* against the running baseline."""
        vec = np.asarray(vec, dtype=np.float64)
        return (vec - self.mean) / self.std()

    def is_warm(self) -> bool:
        """True once at least ``warmup`` frames have been processed."""
        return self.count >= self.warmup

    def to_dict(self) -> dict:
        """Serialize baseline parameters and state to a dict."""
        return {
            "ndim": self.ndim,
            "alpha": self.alpha,
            "warmup": self.warmup,
            "min_std": self.min_std,
            "count": self.count,
            "mean": self.mean.tolist(),
            "m2": self.m2.tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> AdaptiveBaseline:
        """Deserialize an AdaptiveBaseline from a dict."""
        bl = cls(
            ndim=int(data["ndim"]),
            alpha=float(data["alpha"]),
            warmup=int(data["warmup"]),
            min_std=float(data["min_std"]),
        )
        bl.count = int(data["count"])
        bl.mean = np.array(data["mean"], dtype=np.float64)
        bl.m2 = np.array(data["m2"], dtype=np.float64)
        return bl

    def save(self, path: str) -> None:
        """Save baseline state to a JSON file."""
        import json
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> AdaptiveBaseline:
        """Load baseline state from a JSON file."""
        import json
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)

