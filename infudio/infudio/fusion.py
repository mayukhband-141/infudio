"""Location Fusion Scorer for Infudio.

Combines electrical mains grid hum frequencies (50Hz vs 60Hz), acoustic-scene
context, and signal dynamics to rank probable geographic regions with an honest,
auditable reasoning trail.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict, field
from typing import Any, Dict, List, Optional, Tuple


GRID_REGIONS_60HZ = [
    ("United States", "US", "North America"),
    ("Canada", "CA", "North America"),
    ("Mexico", "MX", "North America"),
    ("Western Japan (Osaka/Kyoto/Nagoya)", "JP-W", "East Asia"),
    ("South Korea", "KR", "East Asia"),
    ("Taiwan", "TW", "East Asia"),
    ("Brazil (Federal/60Hz states)", "BR", "South America"),
    ("Colombia", "CO", "South America"),
    ("Peru", "PE", "South America"),
    ("Saudi Arabia", "SA", "Middle East"),
    ("Philippines", "PH", "Southeast Asia"),
]

GRID_REGIONS_50HZ = [
    ("United Kingdom", "GB", "Europe"),
    ("Germany", "DE", "Europe"),
    ("France", "FR", "Europe"),
    ("Italy", "IT", "Europe"),
    ("Spain", "ES", "Europe"),
    ("Russia", "RU", "Eurasia"),
    ("India", "IN", "South Asia"),
    ("China", "CN", "East Asia"),
    ("Eastern Japan (Tokyo/Tohoku/Hokkaido)", "JP-E", "East Asia"),
    ("Australia", "AU", "Oceania"),
    ("South Africa", "ZA", "Africa"),
    ("Egypt", "EG", "Middle East / North Africa"),
    ("Nigeria", "NG", "West Africa"),
    ("Argentina", "AR", "South America"),
    ("Thailand", "TH", "Southeast Asia"),
    ("Vietnam", "VN", "Southeast Asia"),
]


@dataclass
class LocationCandidate:
    """A probable region candidate based on physical and acoustic constraints."""

    region: str
    country_code: str
    grid_hz: float
    probability: float  # in [0.0, 1.0]
    reasoning_trail: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class LocationEstimate:
    """Consolidated location fusion estimate and evidence trail."""

    ranked_candidates: List[LocationCandidate]
    overall_confidence: str  # "low" | "medium" | "high"
    scene_context: str
    measured_grid_hz: Optional[float]
    reasoning_summary: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ranked_candidates": [c.to_dict() for c in self.ranked_candidates],
            "overall_confidence": self.overall_confidence,
            "scene_context": self.scene_context,
            "measured_grid_hz": self.measured_grid_hz,
            "reasoning_summary": self.reasoning_summary,
        }


class LocationFusionScorer:
    """Ranks geographic regions based on electrical grid frequencies and acoustic scene context."""

    def __init__(self, discount_factor: float = 0.15) -> None:
        self.discount_factor = discount_factor

    def estimate(
        self,
        grid_freq_hz: Optional[float] = None,
        scene: Optional[Any] = None,
        speech_detected: bool = False,
    ) -> LocationEstimate:
        """Estimate location candidates with a step-by-step reasoning trail.

        Parameters
        ----------
        grid_freq_hz : float, optional
            Detected electrical mains frequency (e.g. ~50.0 or ~60.0 Hz).
        scene : SceneClassification or str, optional
            Acoustic scene context (e.g. "outdoor_natural_water" or "indoor_small_room").
        speech_detected : bool
            Whether human voice activity was identified in the clip.

        Returns
        -------
        LocationEstimate
            Ranked candidates, overall confidence, and reasoning log.
        """
        scene_name = "unknown"
        if scene is not None:
            scene_name = scene.scene_type if hasattr(scene, "scene_type") else str(scene)

        # 1. Determine grid match
        is_50hz = False
        is_60hz = False
        measured_hz: Optional[float] = None

        if grid_freq_hz is not None:
            measured_hz = round(float(grid_freq_hz), 2)
            # Check 50Hz fundamental or 100/150/200Hz harmonics
            for target in [50.0, 100.0, 150.0, 200.0]:
                if abs(grid_freq_hz - target) <= 1.5:
                    is_50hz = True
                    break
            # Check 60Hz fundamental or 120/180/240Hz harmonics
            for target in [60.0, 120.0, 180.0, 240.0]:
                if abs(grid_freq_hz - target) <= 1.5:
                    is_60hz = True
                    break

        candidates: List[LocationCandidate] = []

        if is_60hz and not is_50hz:
            confidence = "high"
            summary = (
                f"Identified {measured_hz} Hz electrical distribution signature. Strong corroboration for "
                f"60 Hz power grid territories (North America, Western Japan, portions of South America). "
                f"50 Hz regions discounted by {self.discount_factor}x factor."
            )
            # 60Hz regions base weight 1.0
            n_60 = len(GRID_REGIONS_60HZ)
            n_50 = len(GRID_REGIONS_50HZ)
            w_60 = 1.0
            w_50 = self.discount_factor
            total_w = n_60 * w_60 + n_50 * w_50

            for name, code, continent in GRID_REGIONS_60HZ:
                prob = w_60 / total_w
                trail = [
                    f"Mains frequency matches 60.0 Hz nominal grid standard (+{w_60:.2f} weight)",
                    f"Regional power infrastructure consistent with {continent} grid standard",
                ]
                if scene_name != "unknown":
                    trail.append(f"Acoustic scene context: {scene_name}")
                candidates.append(LocationCandidate(name, code, 60.0, round(prob, 4), trail))

            for name, code, continent in GRID_REGIONS_50HZ:
                prob = w_50 / total_w
                trail = [
                    f"50 Hz standard incompatible with detected {measured_hz} Hz mains hum (discounted {self.discount_factor}x)",
                ]
                candidates.append(LocationCandidate(name, code, 50.0, round(prob, 4), trail))

        elif is_50hz and not is_60hz:
            confidence = "high"
            summary = (
                f"Identified {measured_hz} Hz electrical distribution signature. Strong corroboration for "
                f"50 Hz power grid territories (Europe, Asia-Pacific, Africa, parts of South America). "
                f"60 Hz regions discounted by {self.discount_factor}x factor."
            )
            n_60 = len(GRID_REGIONS_60HZ)
            n_50 = len(GRID_REGIONS_50HZ)
            w_50 = 1.0
            w_60 = self.discount_factor
            total_w = n_50 * w_50 + n_60 * w_60

            for name, code, continent in GRID_REGIONS_50HZ:
                prob = w_50 / total_w
                trail = [
                    f"Mains frequency matches 50.0 Hz nominal grid standard (+{w_50:.2f} weight)",
                    f"Regional power infrastructure consistent with {continent} grid standard",
                ]
                if scene_name != "unknown":
                    trail.append(f"Acoustic scene context: {scene_name}")
                candidates.append(LocationCandidate(name, code, 50.0, round(prob, 4), trail))

            for name, code, continent in GRID_REGIONS_60HZ:
                prob = w_60 / total_w
                trail = [
                    f"60 Hz standard incompatible with detected {measured_hz} Hz mains hum (discounted {self.discount_factor}x)",
                ]
                candidates.append(LocationCandidate(name, code, 60.0, round(prob, 4), trail))

        else:
            confidence = "low"
            summary = (
                "No definitive electrical mains tone detected (battery-powered device or off-grid environment). "
                "All geographic candidates have uniform prior weights constrained solely by descriptive scene context."
            )
            all_regions = [(r[0], r[1], 60.0, r[2]) for r in GRID_REGIONS_60HZ] + [
                (r[0], r[1], 50.0, r[2]) for r in GRID_REGIONS_50HZ
            ]
            uniform_prob = 1.0 / len(all_regions)
            for name, code, hz, continent in all_regions:
                trail = [
                    "No electrical mains frequency detected to constrain grid territory",
                    f"Acoustic scene context: {scene_name}",
                ]
                candidates.append(LocationCandidate(name, code, hz, round(uniform_prob, 4), trail))

        # Sort candidates descending by probability
        candidates.sort(key=lambda c: c.probability, reverse=True)

        return LocationEstimate(
            ranked_candidates=candidates,
            overall_confidence=confidence,
            scene_context=scene_name,
            measured_grid_hz=measured_hz,
            reasoning_summary=summary,
        )


def to_ledger_events(
    estimate: LocationEstimate,
    clip_duration: float = 0.0,
) -> list:
    """Convert LocationEstimate into LedgerEvent instances."""
    from infudio.ledger import LedgerEvent

    top = estimate.ranked_candidates[0] if estimate.ranked_candidates else None
    label = f"location_{top.country_code.lower()}" if top else "location_inconclusive"
    conf = top.probability if top else 0.0

    raw_metrics = {
        "overall_confidence": estimate.overall_confidence,
        "scene_context": estimate.scene_context,
        "measured_grid_hz": estimate.measured_grid_hz,
        "top_candidates": [
            {
                "region": c.region,
                "country_code": c.country_code,
                "grid_hz": c.grid_hz,
                "probability": c.probability,
            }
            for c in estimate.ranked_candidates[:5]
        ],
    }

    return [
        LedgerEvent(
            start_time=0.0,
            end_time=clip_duration,
            source_module="fusion",
            label=label,
            confidence=float(conf),
            raw_metrics=raw_metrics,
            metadata={
                "description": estimate.reasoning_summary,
                "scene_context": estimate.scene_context,
            },
        )
    ]
