"""
Unified Timestamped Event Ledger for Infudio.
Central immutable repository for all events extracted across signal processing,
VAD, transient detection, physical classification, environmental acoustics,
forensic auditing, direction of arrival, and multi-source location fusion.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional


@dataclass
class LedgerEvent:
    """A single timestamped observation or deduction from an Infudio pipeline module."""

    start_time: float          # seconds from clip start
    end_time: float            # == start_time for instantaneous events
    source_module: str         # "vad" | "detect" | "classify" | "environment" | "forensics" | "localize" | "fusion" | "compare"
    label: str                 # e.g. "speech", "gunshot", "60hz_hum", "clipping", "azimuth_45deg"
    confidence: float          # 0.0-1.0
    raw_metrics: Dict[str, Any] = field(default_factory=dict)  # numeric details, e.g. {"spectral_centroid": 3400, "z_score": 8.2}
    metadata: Dict[str, Any] = field(default_factory=dict)
    event_id: str = field(default_factory=lambda: f"ev_{uuid.uuid4().hex[:8]}")

    def __post_init__(self) -> None:
        self.start_time = float(self.start_time)
        self.end_time = float(self.end_time)
        if self.end_time < self.start_time:
            self.end_time = self.start_time
        self.confidence = float(max(0.0, min(1.0, self.confidence)))

    @property
    def duration(self) -> float:
        return self.end_time - self.start_time

    def overlaps_time(self, t: float) -> bool:
        """Return True if time t (in seconds) falls within [start_time, end_time]."""
        if self.start_time == self.end_time:
            return abs(self.start_time - t) < 0.05  # 50ms tolerance for point events
        return self.start_time <= t <= self.end_time

    def to_dict(self) -> Dict[str, Any]:
        return {
            "event_id": self.event_id,
            "start_time": round(self.start_time, 4),
            "end_time": round(self.end_time, 4),
            "duration": round(self.duration, 4),
            "source_module": self.source_module,
            "label": self.label,
            "confidence": round(self.confidence, 4),
            "raw_metrics": self.raw_metrics,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "LedgerEvent":
        return cls(
            start_time=data["start_time"],
            end_time=data["end_time"],
            source_module=data["source_module"],
            label=data["label"],
            confidence=data.get("confidence", 1.0),
            raw_metrics=data.get("raw_metrics", {}),
            metadata=data.get("metadata", {}),
            event_id=data.get("event_id") or f"ev_{uuid.uuid4().hex[:8]}",
        )


class EventLedger:
    """Timestamp-ordered shared ledger of all events from an audio evidence file."""

    def __init__(self, events: Optional[List[LedgerEvent]] = None) -> None:
        self._events: List[LedgerEvent] = []
        if events:
            self.add_all(events)

    def add(self, event: LedgerEvent) -> None:
        """Add a single LedgerEvent to the ledger."""
        self._events.append(event)

    def add_all(self, events: List[LedgerEvent]) -> None:
        """Add multiple LedgerEvents to the ledger."""
        for ev in events:
            self.add(ev)

    def sorted_events(self) -> List[LedgerEvent]:
        """Return events chronologically sorted by start_time, then end_time."""
        return sorted(self._events, key=lambda e: (e.start_time, e.end_time, e.source_module))

    def by_module(self, source_module: str) -> List[LedgerEvent]:
        """Return all events originating from a specific module."""
        return [e for e in self.sorted_events() if e.source_module == source_module]

    def by_label(self, label: str) -> List[LedgerEvent]:
        """Return all events matching a specific label."""
        return [e for e in self.sorted_events() if e.label.lower() == label.lower()]

    def overlapping(self, t: float) -> List[LedgerEvent]:
        """Return all events active at timestamp t (in seconds)."""
        return [e for e in self.sorted_events() if e.overlaps_time(t)]

    def time_slice(self, start: float, end: float) -> List[LedgerEvent]:
        """Return all events intersecting the window [start, end]."""
        return [
            e for e in self.sorted_events()
            if max(e.start_time, start) <= min(e.end_time, end)
        ]

    def to_list(self) -> List[Dict[str, Any]]:
        """Serialize all events to a list of dicts in chronological order."""
        return [e.to_dict() for e in self.sorted_events()]

    def to_json(self, indent: Optional[int] = None) -> str:
        """Serialize all events to a JSON string."""
        return json.dumps(self.to_list(), indent=indent)

    def __len__(self) -> int:
        return len(self._events)

    def __iter__(self):
        return iter(self.sorted_events())

    def __repr__(self) -> str:
        return f"<EventLedger ({len(self._events)} events)>"
