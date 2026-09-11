"""
Multi-File Surveillance Batch Triage Engine for Infudio.
Processes folders of surveillance recordings (e.g. SD card dumps, wiretaps),
calculates forensic integrity, voice activity, and acoustic anomalies across all files,
and generates an evidentiary Master Case Dossier ranked by priority.
"""

from __future__ import annotations

import os
import glob
import hashlib
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional

from infudio.audio_io import load_audio
from infudio.analyze import AudioAnalyzer
from infudio.forensics import audit_file, AuditReport
from infudio.vad import vad_file, VADResult

AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac"}


@dataclass
class FileTriageSummary:
    file_path: str
    file_name: str
    file_size_bytes: int
    sha256: str
    duration_s: float
    sample_rate: int
    channels: int
    event_count: int
    max_anomaly_score: float
    mean_anomaly_score: float
    speech_duration_s: float
    speech_ratio_pct: float
    speech_segments_count: int
    integrity_score: float
    tamper_verdict: str
    priority_level: str  # HIGH, MEDIUM, LOW
    notes: List[str] = field(default_factory=list)


@dataclass
class BatchTriageReport:
    directory: str
    total_files_scanned: int
    total_duration_s: float
    total_speech_duration_s: float
    total_anomalies_detected: int
    high_priority_count: int
    medium_priority_count: int
    low_priority_count: int
    files: List[FileTriageSummary] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _compute_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def triage_file_summary(file_path: str, threshold: float = 5.0) -> FileTriageSummary:
    """Triage a single audio file and determine priority and summary metrics."""
    file_name = os.path.basename(file_path)
    file_size = os.path.getsize(file_path)
    file_sha = _compute_sha256(file_path)

    # 1. Forensic Audit
    audit_rep = audit_file(file_path)

    # 2. VAD
    vad_rep = vad_file(file_path)

    # 3. Anomaly Analysis
    analyzer = AudioAnalyzer(z_thresh=threshold)
    sr, data = load_audio(file_path)
    analysis = analyzer.analyze(data, sr=sr)
    events = analysis.get("events", [])

    event_count = len(events)
    scores = [
        max([z for _, z in e.dominant_bands], default=e.loudness_boost_db)
        for e in events
    ]
    max_score = float(max(scores, default=0.0))
    mean_score = float(sum(scores) / max(1, event_count))

    duration = float(len(data) / sr if data.ndim == 1 else len(data) / sr)
    channels = 1 if data.ndim == 1 else data.shape[1]

    # Priority determination
    priority = "LOW"
    notes = []

    if audit_rep.integrity_score < 75.0:
        priority = "HIGH"
        notes.append(f"Tamper risk: {audit_rep.verdict}")

    if vad_rep.speech_ratio > 0.05 and event_count > 0:
        priority = "HIGH"
        notes.append(f"Voice activity + {event_count} acoustic anomalies")
    elif vad_rep.speech_ratio > 0.10:
        priority = "MEDIUM"
        notes.append("Significant voice activity detected")
    elif event_count >= 3 or max_score >= threshold * 1.5:
        priority = "MEDIUM"
        notes.append(f"{event_count} notable acoustic anomalies (max score {max_score:.1f})")
    elif event_count > 0:
        priority = "LOW"
        notes.append(f"{event_count} minor background transient(s)")
    else:
        notes.append("Clean ambient background, no significant events")

    return FileTriageSummary(
        file_path=file_path,
        file_name=file_name,
        file_size_bytes=file_size,
        sha256=file_sha,
        duration_s=round(duration, 2),
        sample_rate=sr,
        channels=channels,
        event_count=event_count,
        max_anomaly_score=round(max_score, 2),
        mean_anomaly_score=round(mean_score, 2),
        speech_duration_s=round(vad_rep.total_speech_seconds, 2),
        speech_ratio_pct=round(vad_rep.speech_ratio * 100.0, 1),
        speech_segments_count=len(vad_rep.segments),
        integrity_score=audit_rep.integrity_score,
        tamper_verdict=audit_rep.verdict,
        priority_level=priority,
        notes=notes,
    )


def batch_triage_directory(
    directory: str,
    threshold: float = 5.0,
    recursive: bool = False
) -> BatchTriageReport:
    """
    Scan an entire directory of surveillance recordings, triage each file,
    and rank them by priority.
    """
    if not os.path.isdir(directory):
        raise ValueError(f"Directory not found: {directory}")

    matched_files = []
    if recursive:
        for root, _, files in os.walk(directory):
            for f in files:
                if os.path.splitext(f)[1].lower() in AUDIO_EXTENSIONS:
                    matched_files.append(os.path.join(root, f))
    else:
        for f in os.listdir(directory):
            full = os.path.join(directory, f)
            if os.path.isfile(full) and os.path.splitext(f)[1].lower() in AUDIO_EXTENSIONS:
                matched_files.append(full)

    matched_files.sort()
    summaries: List[FileTriageSummary] = []
    total_dur = 0.0
    total_speech_dur = 0.0
    total_events = 0

    for path in matched_files:
        try:
            summary = triage_file_summary(path, threshold=threshold)
            summaries.append(summary)
            total_dur += summary.duration_s
            total_speech_dur += summary.speech_duration_s
            total_events += summary.event_count
        except Exception as err:
            # Fallback for corrupt or unreadable files
            pass

    # Sort files by priority (HIGH -> MEDIUM -> LOW) then by max_anomaly_score descending
    priority_map = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}
    summaries.sort(key=lambda s: (priority_map.get(s.priority_level, 3), -s.max_anomaly_score))

    high_c = sum(1 for s in summaries if s.priority_level == "HIGH")
    med_c = sum(1 for s in summaries if s.priority_level == "MEDIUM")
    low_c = sum(1 for s in summaries if s.priority_level == "LOW")

    return BatchTriageReport(
        directory=os.path.abspath(directory),
        total_files_scanned=len(summaries),
        total_duration_s=round(total_dur, 2),
        total_speech_duration_s=round(total_speech_dur, 2),
        total_anomalies_detected=total_events,
        high_priority_count=high_c,
        medium_priority_count=med_c,
        low_priority_count=low_c,
        files=summaries,
    )


def export_batch_dossier_markdown(report: BatchTriageReport, export_path: str) -> None:
    """Generate a court-ready Master Surveillance Triage Dossier in GitHub-flavored Markdown."""
    lines = [
        f"# Master Surveillance Batch Triage Dossier",
        f"",
        f"**Target Directory**: `{report.directory}`  ",
        f"**Files Scanned**: {report.total_files_scanned}  ",
        f"**Cumulative Audio Duration**: {report.total_duration_s:.1f}s ({(report.total_duration_s/60.0):.1f} min)  ",
        f"**Cumulative Speech Duration**: {report.total_speech_duration_s:.1f}s ({report.total_speech_duration_s/60.0:.1f} min)  ",
        f"**Total Acoustic Anomalies**: {report.total_anomalies_detected}  ",
        f"**Priority Breakdown**: 🔴 High: {report.high_priority_count} | 🟡 Medium: {report.medium_priority_count} | 🟢 Low: {report.low_priority_count}",
        f"",
        f"---",
        f"",
        f"## Priority Triage Index",
        f"",
        f"| Priority | File Name | Duration | Speech % | Events | Max Score | Integrity | Primary Notes |",
        f"| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]

    for f in report.files:
        p_badge = "🔴 HIGH" if f.priority_level == "HIGH" else ("🟡 MED" if f.priority_level == "MEDIUM" else "🟢 LOW")
        note_str = "; ".join(f.notes) if f.notes else "None"
        lines.append(
            f"| **{p_badge}** | `{f.file_name}` | {f.duration_s:.1f}s | {f.speech_ratio_pct:.1f}% | {f.event_count} | {f.max_anomaly_score:.1f} | {f.integrity_score:.0f}/100 | {note_str} |"
        )

    lines.extend([
        f"",
        f"---",
        f"",
        f"## Evidence Item Details & Chain of Custody",
        f"",
    ])

    for idx, f in enumerate(report.files, 1):
        lines.extend([
            f"### {idx}. `{f.file_name}` [{f.priority_level} PRIORITY]",
            f"- **Path**: `{f.file_path}`",
            f"- **SHA-256**: `{f.sha256}`",
            f"- **Audio Format**: {f.sample_rate} Hz, {f.channels} ch, {f.duration_s:.2f} seconds ({f.file_size_bytes:,} bytes)",
            f"- **Integrity Verdict**: **{f.tamper_verdict}** (Score: {f.integrity_score:.0f}/100)",
            f"- **Voice Activity**: {f.speech_duration_s:.2f}s ({f.speech_ratio_pct:.1f}%), {f.speech_segments_count} detected speech segments",
            f"- **Acoustic Anomalies**: {f.event_count} events (Peak score: {f.max_anomaly_score:.2f}, Mean: {f.mean_anomaly_score:.2f})",
            f"- **Investigative Findings**: {'; '.join(f.notes)}",
            f"",
        ])

    with open(export_path, "w", encoding="utf-8") as out:
        out.write("\n".join(lines) + "\n")
