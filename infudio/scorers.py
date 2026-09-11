"""Anomaly scorers: z-score, MAD, rolling z-score, IsolationForest, LOF.

Each scorer has the same streaming interface used by ``EventDetector``:

- ``update(vec)`` — incorporate one new observation
- ``is_warm()`` — True once enough data has been seen
- ``score(vec)`` — anomaly score (higher = more anomalous)
- ``baseline`` — an ``AdaptiveBaseline`` (or compatible) used for loudness
  boost computation by the detector
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from infudio.baseline import AdaptiveBaseline


class ZScoreScorer:
    """Scores anomalies using the max z-score across all bands.

    Parameters
    ----------
    baseline : AdaptiveBaseline
        The running baseline used for z-score computation.
    """

    def __init__(self, baseline: AdaptiveBaseline) -> None:
        self.baseline = baseline

    def update(self, vec: NDArray[np.float64]) -> None:
        """Update the underlying baseline with a new observation."""
        self.baseline.update(vec)

    def is_warm(self) -> bool:
        """True once the baseline has warmed up."""
        return self.baseline.is_warm()

    def score(self, vec: NDArray[np.float64]) -> float:
        """Return the maximum z-score across all bands."""
        return float(np.max(self.baseline.score(vec)))


class MADScorer:
    """Median Absolute Deviation scorer — a robust z-score.

    Uses per-band median and median-absolute-deviation (scaled to estimate the
    standard deviation) instead of mean/variance, so it is far less sensitive
    to a few extreme frames than the EMA baseline.

    Parameters
    ----------
    ndim : int
        Number of input feature dimensions.
    window : int
        Size of the buffer used to compute median/MAD.
    min_scale : float
        Floor on the MAD scale to avoid division by zero on flat signals.
    """

    def __init__(self, ndim: int, window: int = 256, min_scale: float = 1.0) -> None:
        self.ndim: int = ndim
        self.window: int = int(window)
        self.min_scale: float = min_scale
        self.baseline = AdaptiveBaseline(ndim, alpha=0.04)
        self._buf: NDArray[np.float64] = np.zeros((self.window, ndim))
        self._count: int = 0

    def update(self, vec: NDArray[np.float64]) -> None:
        self.baseline.update(vec)
        v = np.asarray(vec, dtype=np.float64).ravel()
        self._buf[self._count % self.window] = v
        self._count += 1

    def is_warm(self) -> bool:
        return self._count >= self.window

    def score(self, vec: NDArray[np.float64]) -> float:
        v = np.asarray(vec, dtype=np.float64).ravel()
        n = min(self._count, self.window)
        data = self._buf[:n]
        med = np.median(data, axis=0)
        mad = np.median(np.abs(data - med), axis=0)
        scale = 1.4826 * mad + self.min_scale
        return float(np.max(np.abs(v - med) / scale))


class RollingZScorer:
    """Fixed-window rolling z-score scorer.

    Unlike the EMA baseline, this computes the mean and std over a fixed-size
    trailing window of recent frames, so the baseline adapts at a stable rate.

    Parameters
    ----------
    ndim : int
        Number of input feature dimensions.
    window : int
        Trailing window size in frames.
    min_std : float
        Floor on the standard deviation.
    """

    def __init__(self, ndim: int, window: int = 128, min_std: float = 1.0) -> None:
        self.ndim: int = ndim
        self.window: int = int(window)
        self.min_std: float = min_std
        self.baseline = AdaptiveBaseline(ndim, alpha=0.04)
        self._buf: NDArray[np.float64] = np.zeros((self.window, ndim))
        self._count: int = 0

    def update(self, vec: NDArray[np.float64]) -> None:
        self.baseline.update(vec)
        v = np.asarray(vec, dtype=np.float64).ravel()
        self._buf[self._count % self.window] = v
        self._count += 1

    def is_warm(self) -> bool:
        return self._count >= self.window

    def score(self, vec: NDArray[np.float64]) -> float:
        v = np.asarray(vec, dtype=np.float64).ravel()
        n = min(self._count, self.window)
        data = self._buf[:n]
        mean = data.mean(axis=0)
        std = data.std(axis=0) + self.min_std
        return float(np.max(np.abs(v - mean) / std))


class ForestScorer:
    """Streaming IsolationForest anomaly scorer.

    Buffers feature vectors and periodically refits an
    ``sklearn.ensemble.IsolationForest``.  ``score()`` returns the negative
    decision function so that outliers yield positive scores.

    Parameters
    ----------
    n_dims : int
        Number of input feature dimensions.
    history : int
        Maximum number of frames stored for fitting.
    refit_every : int
        Refit the forest every *refit_every* frames (once warm).
    n_estimators : int
        Number of trees in the forest.
    contamination : float
        Expected proportion of outliers.
    seed : int
        Random seed for reproducibility.
    min_frames : int
        Minimum number of frames before any scoring begins.  Before the
        forest is fitted the scorer falls back to the adaptive z-score so
        short clips still yield useful anomaly scores.
    """

    def __init__(self, n_dims: int, history: int = 400, refit_every: int = 30,
                 n_estimators: int = 100, contamination: float = 0.05, seed: int = 0,
                 min_frames: int = 40) -> None:
        self.n_dims: int = n_dims
        self.history: int = int(history)
        self.refit_every: int = int(refit_every)
        self.n_estimators: int = n_estimators
        self.contamination: float = contamination
        self.seed: int = seed
        self.min_frames: int = int(min_frames)
        self.baseline = AdaptiveBaseline(n_dims, alpha=0.04)
        self._buf: NDArray[np.float64] = np.zeros((self.history, n_dims))
        self._count: int = 0
        self._since_fit: int = 0
        self._forest = None

    def update(self, vec: NDArray[np.float64]) -> None:
        """Incorporate a new observation; refit the forest when cadence is met."""
        v = np.asarray(vec, dtype=np.float64).ravel()
        self.baseline.update(v)
        self._buf[self._count % self.history] = v
        self._count += 1
        self._since_fit += 1
        if self._count >= self.history and self._since_fit >= self.refit_every:
            self._refit()
            self._since_fit = 0

    def _refit(self) -> None:
        """Refit the IsolationForest on the buffered data."""
        try:
            from sklearn.ensemble import IsolationForest
        except ImportError as e:
            raise RuntimeError(
                "scikit-learn is required for ForestScorer. Install with: pip install infudio[ml]"
            ) from e
        n = min(self._count, self.history)
        data = self._z_normalize(self._buf[:n])
        forest = IsolationForest(
            n_estimators=self.n_estimators,
            contamination=self.contamination,
            random_state=self.seed,
            n_jobs=1,
        )
        forest.fit(data)
        self._forest = forest

    def _z_normalize(self, data: NDArray[np.float64]) -> NDArray[np.float64]:
        """Standardize *data* with the baseline mean/std for scale stability.

        ML scorers are sensitive to absolute input level (dB).  Normalizing
        every band against the running baseline makes the forest/LOF robust to
        quiet vs loud recordings.  Flat bands (zero variance) get a tiny jitter
        so the normalizer stays well-conditioned.
        """
        d = np.asarray(data, dtype=np.float64).copy()
        if d.ndim == 1:
            d = d[None, :]
        eps = 1e-9
        std = self.baseline.std()
        nz = np.where(std <= self.baseline.min_std + eps, self.baseline.min_std, std)
        centered = d - self.baseline.mean
        out = centered / nz
        flat = nz <= self.baseline.min_std + eps
        if np.any(flat) and d.shape[0] > 0:
            rng = np.random.default_rng(self.seed)
            jitter = rng.normal(0.0, 0.1, d.shape)
            out[:, flat] = out[:, flat] + jitter[:, flat]
        return out

    def is_warm(self) -> bool:
        """True once enough frames have been seen to produce a score.

        Scoring starts once ``min_frames`` have been observed; the forest is
        used from the first refit onward, otherwise the adaptive z-score acts
        as a fallback.
        """
        return self._count >= self.min_frames

    def score(self, vec: NDArray[np.float64]) -> float:
        """Return the anomaly score (positive = outlier) for *vec*.

        Uses the fitted IsolationForest when available, otherwise falls back to
        the adaptive baseline z-score so short clips still detect anomalies.
        """
        if self._forest is None:
            return float(np.max(self.baseline.score(vec)))
        x = self._z_normalize(np.asarray(vec, dtype=np.float64).ravel())
        d = float(self._forest.decision_function(x)[0])
        return float(-d)


class LOFScorer:
    """Streaming Local Outlier Factor scorer.

    Refits an ``sklearn.neighbors.LocalOutlierFactor`` periodically and scores
    each frame with the negative LOF (outliers yield positive scores).

    Parameters
    ----------
    n_dims : int
        Number of input feature dimensions.
    history : int
        Maximum number of frames stored for fitting.
    refit_every : int
        Refit cadence in frames (once warm).
    n_neighbors : int
        Number of neighbours for LOF.
    contamination : float
        Expected proportion of outliers.
    seed : int
        Random seed for reproducibility.
    min_frames : int
        Minimum number of frames before any scoring begins.  Before the LOF
        model is fitted the scorer falls back to the adaptive z-score so short
        clips still yield useful anomaly scores.
    """

    def __init__(self, n_dims: int, history: int = 400, refit_every: int = 30,
                 n_neighbors: int = 20, contamination: float = 0.05, seed: int = 0,
                 min_frames: int = 40) -> None:
        self.n_dims: int = n_dims
        self.history: int = int(history)
        self.refit_every: int = int(refit_every)
        self.n_neighbors: int = n_neighbors
        self.contamination: float = contamination
        self.seed: int = seed
        self.min_frames: int = int(min_frames)
        self.baseline = AdaptiveBaseline(n_dims, alpha=0.04)
        self._buf: NDArray[np.float64] = np.zeros((self.history, n_dims))
        self._count: int = 0
        self._since_fit: int = 0
        self._lof = None

    def update(self, vec: NDArray[np.float64]) -> None:
        v = np.asarray(vec, dtype=np.float64).ravel()
        self.baseline.update(v)
        self._buf[self._count % self.history] = v
        self._count += 1
        self._since_fit += 1
        if self._count >= self.history and self._since_fit >= self.refit_every:
            self._refit()
            self._since_fit = 0

    def _refit(self) -> None:
        try:
            from sklearn.neighbors import LocalOutlierFactor
        except ImportError as e:
            raise RuntimeError(
                "scikit-learn is required for LOFScorer. Install with: pip install infudio[ml]"
            ) from e
        n = min(self._count, self.history)
        data = self._buf[:n].copy()
        std = data.std(axis=0)
        flat = std < 1e-6
        if flat.any():
            rng = np.random.default_rng(self.seed)
            data[:, flat] += rng.normal(0.0, 1.0, (n, int(flat.sum())))
        nn = max(2, min(self.n_neighbors, n - 1))
        lof = LocalOutlierFactor(
            n_neighbors=nn,
            contamination=self.contamination,
            novelty=True,
            n_jobs=1,
        )
        lof.fit(data)
        self._lof = lof

    def is_warm(self) -> bool:
        """True once enough frames have been seen to produce a score."""
        return self._count >= self.min_frames

    def score(self, vec: NDArray[np.float64]) -> float:
        """Return the anomaly score (positive = outlier) for *vec*.

        Uses the fitted LOF model when available, otherwise falls back to the
        adaptive baseline z-score so short clips still detect anomalies.
        """
        if self._lof is not None:
            try:
                neg = float(
                    self._lof.decision_function(np.asarray(vec, dtype=np.float64).reshape(1, -1))[0]
                )
                return float(-neg)
            except ValueError:
                pass
        return float(np.max(self.baseline.score(vec)))


class MahalanobisScorer:
    """Online Mahalanobis distance anomaly scorer.

    Maintains a running mean and covariance matrix across feature dimensions
    using an exponentially weighted moving average. Scores observations by their
    regularized Mahalanobis distance from the baseline distribution:
        d = sqrt((x - mu)^T * (Sigma + reg * I)^(-1) * (x - mu))

    Parameters
    ----------
    ndim : int
        Number of input feature dimensions.
    alpha : float
        EMA decay factor for mean and covariance updates.
    warmup : int
        Number of initial frames before scoring is considered warm.
    regularization : float
        Diagonal regularization added to the covariance matrix to guarantee
        invertibility and numerical stability on correlated or flat bands.
    """

    def __init__(self, ndim: int, alpha: float = 0.04, warmup: int = 40,
                 regularization: float = 1.0) -> None:
        self.ndim: int = ndim
        self.alpha: float = alpha
        self.warmup: int = warmup
        self.regularization: float = regularization
        self.baseline = AdaptiveBaseline(ndim, alpha=alpha, warmup=warmup)
        self.mean: NDArray[np.float64] = np.zeros(ndim)
        self.cov: NDArray[np.float64] = np.eye(ndim) * regularization
        self._count: int = 0

    def update(self, vec: NDArray[np.float64]) -> None:
        v = np.asarray(vec, dtype=np.float64).ravel()
        self.baseline.update(v)
        self._count += 1
        if self._count == 1:
            self.mean = v.copy()
            self.cov = np.eye(self.ndim) * self.regularization
            return

        decay = 1.0 / self._count if self._count <= self.warmup else self.alpha
        diff = v - self.mean
        self.mean += decay * diff
        outer = np.outer(diff, v - self.mean)
        self.cov = (1.0 - decay) * self.cov + decay * outer

    def is_warm(self) -> bool:
        return self._count >= self.warmup

    def score(self, vec: NDArray[np.float64]) -> float:
        v = np.asarray(vec, dtype=np.float64).ravel()
        diff = v - self.mean
        reg_cov = self.cov + np.eye(self.ndim) * self.regularization
        try:
            inv = np.linalg.pinv(reg_cov)
            dist = float(np.sqrt(np.maximum(0.0, diff @ inv @ diff)))
            return dist
        except np.linalg.LinAlgError:
            return float(np.max(self.baseline.score(vec)))


SCORER_BUILDERS = {
    "z": lambda ndim, args: ZScoreScorer(AdaptiveBaseline(ndim, alpha=0.04)),
    "mad": lambda ndim, args: MADScorer(ndim, window=getattr(args, "window", 128)),
    "rolling": lambda ndim, args: RollingZScorer(ndim, window=getattr(args, "window", 128)),
    "mahalanobis": lambda ndim, args: MahalanobisScorer(
        ndim,
        alpha=getattr(args, "alpha", 0.04),
        warmup=getattr(args, "warmup", 40),
        regularization=getattr(args, "reg", 1.0),
    ),
    "forest": lambda ndim, args: ForestScorer(
        ndim,
        history=getattr(args, "history", 400),
        refit_every=getattr(args, "refit", 30),
        seed=getattr(args, "seed", 0),
        n_estimators=getattr(args, "n_estimators", 100),
        contamination=getattr(args, "contamination", 0.05),
    ),
    "lof": lambda ndim, args: LOFScorer(
        ndim,
        history=getattr(args, "history", 400),
        refit_every=getattr(args, "refit", 30),
        seed=getattr(args, "seed", 0),
        n_neighbors=getattr(args, "n_neighbors", 20),
        contamination=getattr(args, "contamination", 0.05),
    ),
}
"""Registry mapping scorer names to builder functions taking ``(ndim, args)``."""


def build_scorer(name: str, ndim: int, args) -> object:
    """Build a scorer by name from the registry.

    Raises ``ValueError`` for unknown names.
    """
    if name not in SCORER_BUILDERS:
        raise ValueError(
            f"unknown scorer '{name}'. Choose from: {', '.join(sorted(SCORER_BUILDERS))}"
        )
    return SCORER_BUILDERS[name](ndim, args)
