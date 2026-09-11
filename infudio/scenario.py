"""Forensic Scenario Builder Engine for Infudio.

Reconstructs chronological physical scenarios and competing investigative hypotheses
from acoustic sound classifications, speech intervals, environmental acoustics,
and multi-module ledger events. Supports both a deterministic offline rule engine
and local Ollama (gemma3:4b) LLM synthesis.
"""

from __future__ import annotations

import datetime
import json
import os
import urllib.request
import urllib.error
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Union

from infudio.audio_io import read_wav
from infudio.analyze import analyze_signal
from infudio.classify import classify_file_events, ClassifiedEvent, to_ledger_events as classify_to_ledger
from infudio.vad import vad_file, VADResult, to_ledger_events as vad_to_ledger
from infudio.detect import detect_file_anomalies, to_ledger_events as detect_to_ledger
from infudio.environment import (
    steady_tones,
    find_harmonic_series,
    classify_scene,
    SceneClassification,
    to_ledger_events as env_to_ledger,
)
from infudio.forensics import audit_file, AuditReport, to_ledger_events as forensics_to_ledger
from infudio.ledger import EventLedger, LedgerEvent
from infudio.fusion import LocationFusionScorer, to_ledger_events as fusion_to_ledger

DEFAULT_OLLAMA_ENDPOINT = os.environ.get("INFUDIO_OLLAMA_ENDPOINT", "http://localhost:11434")
DEFAULT_MODEL = "gemma3:4b"


@dataclass
class ScenarioAction:
    time_str: str
    timestamp_s: float
    sound_label: str
    confidence_pct: float
    category: str
    deduced_action: str
    event_id: str = ""
    status: str = "unreviewed"  # "unreviewed" | "confirmed" | "rejected" | "edited"
    analyst_notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class UserAnnotation:
    """Human analyst review/override of a ledger event or timeline step."""

    event_id: str
    status: str = "unreviewed"  # "unreviewed" | "confirmed" | "rejected" | "edited"
    analyst_label: str = ""
    analyst_notes: str = ""
    modified_at: str = field(
        default_factory=lambda: datetime.datetime.now(datetime.timezone.utc).isoformat()
    )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AIHypothesis:
    """Versioned AI hypothesis layer."""

    version: int = 1
    timestamp: str = field(
        default_factory=lambda: datetime.datetime.now(datetime.timezone.utc).isoformat()
    )
    engine_used: str = ""
    executive_summary: str = ""
    primary_hypothesis: str = ""
    alternative_hypotheses: List[str] = field(default_factory=list)
    investigative_leads: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ScenarioDossier:
    file_name: str
    duration_s: float
    engine_used: str  # e.g. "ollama:gemma3:4b" or "deterministic_rule_engine"
    executive_summary: str
    chronological_ledger: List[ScenarioAction] = field(default_factory=list)
    primary_hypothesis: str = ""
    alternative_hypotheses: List[str] = field(default_factory=list)
    investigative_leads: List[str] = field(default_factory=list)
    environmental_context: str = ""
    tamper_status: str = ""
    # 3-Layer Versioned Reconstruction Architecture
    raw_ledger_events: List[Dict[str, Any]] = field(default_factory=list)
    ai_hypothesis: Optional[Dict[str, Any]] = None
    user_annotations: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _format_ts(s: float) -> str:
    m = int(s // 60)
    sec = s % 60
    return f"{m:02d}:{sec:05.2f}"


def build_timeline_ledger(
    ledger_or_events: Union[EventLedger, List[ClassifiedEvent]],
    vad_result: Optional[VADResult] = None,
) -> List[ScenarioAction]:
    """Merge events into a unified chronological action ledger.

    Accepts either a unified EventLedger or (classified_events, vad_result) pair.
    """
    if isinstance(ledger_or_events, EventLedger):
        items: List[ScenarioAction] = []
        events = ledger_or_events.sorted_events()
        for ev in events:
            # Format action deduction based on module and label
            cat = ev.raw_metrics.get("category", "ambient") if ev.source_module == "classify" else ev.source_module
            time_str = _format_ts(ev.start_time)
            conf_pct = round(ev.confidence * 100.0, 1)

            if ev.source_module == "classify":
                deduction = ev.metadata.get("description", ev.raw_metrics.get("description", "Transient acoustic event"))
                label = ev.label
                if "Door Latch" in label:
                    deduction = "Physical door latch turned, deadbolt engaged, or cabinet opened/closed"
                elif "Door Slam" in label:
                    deduction = "Heavy door slammed shut, heavy cargo dropped, or forceful impact"
                elif "Speech" in label:
                    deduction = "Vocal utterance or whispered dialogue exchange"
                elif "Glass" in label:
                    deduction = "Glassware shattered, window compromised, or brittle fracture"
                elif "Footstep" in label:
                    deduction = "Person walking, shift in standing position, or floorboard compression"
                elif "Keys" in label:
                    deduction = "Keyring handled, metal handcuffs manipulated, or tool picked up"
                elif "Vehicle" in label:
                    deduction = "Engine revved, vehicle accelerated, or passing motor vehicle"

                items.append(
                    ScenarioAction(
                        time_str=time_str,
                        timestamp_s=ev.start_time,
                        sound_label=label,
                        confidence_pct=conf_pct,
                        category=cat,
                        deduced_action=deduction,
                        event_id=ev.event_id,
                    )
                )

            elif ev.source_module == "vad":
                # Check for overlap with existing speech items
                if not any(abs(it.timestamp_s - ev.start_time) < 0.8 and ("Speech" in it.sound_label or it.category == "voice") for it in items):
                    dur = ev.duration
                    db_val = ev.raw_metrics.get("mean_db", -30.0)
                    items.append(
                        ScenarioAction(
                            time_str=time_str,
                            timestamp_s=ev.start_time,
                            sound_label="Dialogue / Voice Activity",
                            confidence_pct=conf_pct,
                            category="voice",
                            deduced_action=f"Active spoken dialogue exchange ({dur:.1f}s, {db_val:.1f} dB)",
                            event_id=ev.event_id,
                        )
                    )

            elif ev.source_module == "detect":
                # Check if covered by classified event within 0.3s
                if not any(abs(it.timestamp_s - ev.start_time) < 0.3 for it in items):
                    items.append(
                        ScenarioAction(
                            time_str=time_str,
                            timestamp_s=ev.start_time,
                            sound_label=f"Transient ({ev.label})",
                            confidence_pct=conf_pct,
                            category="transient",
                            deduced_action=f"Abrupt acoustic onset or transient spike ({ev.label})",
                            event_id=ev.event_id,
                        )
                    )

            elif ev.source_module == "forensics":
                items.append(
                    ScenarioAction(
                        time_str=time_str,
                        timestamp_s=ev.start_time,
                        sound_label=f"Integrity: {ev.label}",
                        confidence_pct=conf_pct,
                        category="forensics",
                        deduced_action=ev.metadata.get("description", "Acoustic anomaly or integrity alert"),
                        event_id=ev.event_id,
                    )
                )

            elif ev.source_module == "localize":
                items.append(
                    ScenarioAction(
                        time_str=time_str,
                        timestamp_s=ev.start_time,
                        sound_label=f"DOA: {ev.label}",
                        confidence_pct=conf_pct,
                        category="spatial",
                        deduced_action=ev.metadata.get("description", "Spatial arrival angle estimated"),
                        event_id=ev.event_id,
                    )
                )

        items.sort(key=lambda a: a.timestamp_s)
        return items

    # Backward-compatible list branch
    classified_events = ledger_or_events
    items: List[ScenarioAction] = []
    for e in classified_events:
        top = e.candidates[0] if e.candidates else None
        label = top.label if top else "Unknown Sound"
        conf = top.confidence * 100.0 if top else 50.0
        cat = top.category if top else "ambient"

        deduction = top.description if top else "Transient acoustic moment"
        if "Door Latch" in label:
            deduction = "Physical door latch turned, deadbolt engaged, or cabinet opened/closed"
        elif "Door Slam" in label:
            deduction = "Heavy door slammed shut, heavy cargo dropped, or forceful impact on floor"
        elif "Speech" in label:
            deduction = "Vocal utterance or whispered dialogue exchange"
        elif "Glass" in label:
            deduction = "Glassware shattered, window compromised, or brittle fracture"
        elif "Footstep" in label:
            deduction = "Person walking, shift in standing position, or floorboard compression"
        elif "Keys" in label:
            deduction = "Keyring handled, metal handcuffs manipulated, or tool picked up"
        elif "Vehicle" in label:
            deduction = "Engine revved, vehicle accelerated, or passing motor vehicle"

        items.append(
            ScenarioAction(
                time_str=_format_ts(e.start),
                timestamp_s=e.start,
                sound_label=label,
                confidence_pct=round(conf, 1),
                category=cat,
                deduced_action=deduction,
                event_id=getattr(e, "event_id", f"ev_cl_{int(e.start*100)}"),
            )
        )

    if vad_result:
        for seg in vad_result.segments:
            overlap = any(abs(it.timestamp_s - seg.start) < 0.8 and "Speech" in it.sound_label for it in items)
            if not overlap:
                items.append(
                    ScenarioAction(
                        time_str=_format_ts(seg.start),
                        timestamp_s=seg.start,
                        sound_label="Dialogue / Voice Activity",
                        confidence_pct=round(seg.confidence * 100.0, 1),
                        category="voice",
                        deduced_action=f"Active spoken dialogue exchange ({seg.duration:.1f}s, {seg.mean_db:.1f} dB)",
                        event_id=f"ev_vad_{int(seg.start*100)}",
                    )
                )

    items.sort(key=lambda a: a.timestamp_s)
    return items


def build_scenario_deterministic(
    file_name: str,
    duration_s: float,
    ledger: List[ScenarioAction],
    tones: list,
    harmonics: list,
    audit: AuditReport,
    scene: Optional[SceneClassification] = None,
    raw_ledger_events: Optional[List[Dict[str, Any]]] = None,
) -> ScenarioDossier:
    """Deterministic heuristic scenario reconstruction when offline or without Ollama."""
    scene_text = f"Scene: {scene.scene_type} ({scene.confidence:.0%})" if scene else ""
    if harmonics:
        env_text = (
            f"Continuous electrical/motor harmonic series detected at {harmonics[0].f0_hz:.1f} Hz ({harmonics[0].band}) "
            f"indicating powered indoor equipment or stationary vehicle idling. {scene_text}"
        ).strip()
    elif tones:
        env_text = (
            f"Stable background ambient tone detected at {tones[0].freq_hz:.1f} Hz ({tones[0].band}). {scene_text}"
        ).strip()
    elif scene:
        env_text = f"Acoustic Scene classified as {scene.scene_type} (confidence: {scene.confidence:.0%})."
    else:
        env_text = "Clean, diffuse ambient background with no dominant stationary machinery or powerline tones."

    tamper_text = f"Integrity Score: {audit.integrity_score}/100 ({audit.verdict})"

    if not ledger:
        hyp = AIHypothesis(
            version=1,
            engine_used="deterministic_rule_engine",
            executive_summary="The recording captures a quiescent, uninterrupted ambient environment with no anomalous acoustic actions or dialogue.",
            primary_hypothesis="Unoccupied room or quiet monitoring period with no physical disturbances.",
            alternative_hypotheses=["Target was silent or absent during this surveillance window."],
            investigative_leads=["Verify target schedule and corroborate presence via auxiliary logs."],
        )
        return ScenarioDossier(
            file_name=file_name,
            duration_s=duration_s,
            engine_used=hyp.engine_used,
            executive_summary=hyp.executive_summary,
            chronological_ledger=[],
            primary_hypothesis=hyp.primary_hypothesis,
            alternative_hypotheses=hyp.alternative_hypotheses,
            investigative_leads=hyp.investigative_leads,
            environmental_context=env_text,
            tamper_status=tamper_text,
            raw_ledger_events=raw_ledger_events or [],
            ai_hypothesis=hyp.to_dict(),
            user_annotations={},
        )

    # Count categories
    has_speech = any(a.category == "voice" for a in ledger)
    has_latch = any("Door Latch" in a.sound_label for a in ledger)
    has_slam = any("Door Slam" in a.sound_label for a in ledger)
    has_footsteps = any("Footstep" in a.sound_label for a in ledger)
    has_vehicle = any(a.category == "vehicular" for a in ledger)
    has_glass = any("Glass" in a.sound_label for a in ledger)

    if has_speech and (has_latch or has_slam):
        exec_sum = (
            f"Physical entry/exit or compartment access coincided with human conversation. "
            f"Acoustic signatures indicate deliberate privacy or containment during dialogue."
        )
        primary_hyp = (
            f"Individuals met in the monitored space. At approximately {ledger[0].time_str}, dialogue took place, "
            f"interrupted or secured by a door latch/closure mechanism, after which confidential discussion continued."
        )
        alt_hyps = [
            "A desk drawer, briefcase, or lockbox was opened and closed while the subject was speaking.",
            "An exterior door was accessed by a third party entering or leaving adjacent premises.",
        ]
        leads = [
            "Cross-reference electronic access logs, keycards, or deadbolt sensors at the specified timestamps.",
            "Review hallway or entry CCTV for individuals entering or exiting at the acoustic transition times.",
            "Compare voice formants with known persons of interest.",
        ]
    elif has_vehicle:
        exec_sum = "Acoustic profile is consistent with vehicle operation, mobile surveillance, or curbside transit."
        primary_hyp = "Target vehicle started, accelerated, or passed the surveillance pickup point."
        alt_hyps = ["Commercial transport or heavy delivery vehicle passed closely outside the premises."]
        leads = ["Corroborate GPS tracker data or traffic camera feeds at the event timestamps."]
    elif has_glass:
        exec_sum = "Critical high-frequency fracture detected. Indication of perimeter breach or object breakage."
        primary_hyp = "Forced entry, vandalism, or accidental destruction of glassware occurred."
        alt_hyps = ["Drop of a ceramic mug, plate, or light fixture during normal movement."]
        leads = ["Inspect physical premises for shattered glass, damaged windows, or disturbed display cases."]
    elif has_speech:
        exec_sum = f"Human voice activity dominates the recording ({len([a for a in ledger if a.category == 'voice'])} distinct dialogue intervals)."
        primary_hyp = "Direct verbal conversation took place within proximity to the recording device."
        alt_hyps = ["Audio picked up television, radio, or speakerphone audio rather than in-person dialogue."]
        leads = ["Perform voice biometric alignment against target voice samples."]
    else:
        exec_sum = f"{len(ledger)} physical transient events detected without active vocal dialogue."
        primary_hyp = "Physical movement, object displacement, or mechanical operation occurred in the area."
        alt_hyps = ["Structural settling, HVAC duct expansion, or external seismic vibrations."]
        leads = ["Check equipment maintenance logs and building occupancy sensors."]

    hyp = AIHypothesis(
        version=1,
        engine_used="deterministic_rule_engine",
        executive_summary=exec_sum,
        primary_hypothesis=primary_hyp,
        alternative_hypotheses=alt_hyps,
        investigative_leads=leads,
    )

    return ScenarioDossier(
        file_name=file_name,
        duration_s=duration_s,
        engine_used=hyp.engine_used,
        executive_summary=hyp.executive_summary,
        chronological_ledger=ledger,
        primary_hypothesis=hyp.primary_hypothesis,
        alternative_hypotheses=hyp.alternative_hypotheses,
        investigative_leads=hyp.investigative_leads,
        environmental_context=env_text,
        tamper_status=tamper_text,
        raw_ledger_events=raw_ledger_events or [],
        ai_hypothesis=hyp.to_dict(),
        user_annotations={},
    )


def build_scenario_ollama(
    file_name: str,
    duration_s: float,
    ledger: List[ScenarioAction],
    tones: list,
    harmonics: list,
    audit: AuditReport,
    scene: Optional[SceneClassification] = None,
    raw_ledger_events: Optional[List[Dict[str, Any]]] = None,
    model: str = DEFAULT_MODEL,
    endpoint: str = DEFAULT_OLLAMA_ENDPOINT,
) -> ScenarioDossier:
    """Synthesize a complete forensic investigative scenario using local Ollama."""
    fallback = build_scenario_deterministic(
        file_name, duration_s, ledger, tones, harmonics, audit, scene, raw_ledger_events
    )

    ledger_str = (
        "\n".join(
            [
                f"- [{a.time_str}] {a.sound_label} (Confidence: {a.confidence_pct:.0f}%, Category: {a.category}): {a.deduced_action}"
                for a in ledger
            ]
        )
        if ledger
        else "None detected (continuous quiet ambience)."
    )

    env_str = f"Tones: {len(tones)} detected; Harmonics: {len(harmonics)} series."
    if scene:
        env_str += f" Scene: {scene.scene_type} ({scene.confidence:.0%})."
    audit_str = f"Integrity: {audit.integrity_score}/100 ({audit.verdict}), Clipping: {audit.clipping_count} samples."

    system_prompt = (
        "You are an expert Senior Forensic Audio Intelligence Investigator assisting a Private Investigator. "
        "You are provided with a chronological acoustic timeline of detected physical sounds, voice activity, "
        "and environmental signatures extracted from a surveillance recording.\n"
        "Your task is to reconstruct the most probable physical scenario of what happened in the space.\n"
        "You must output valid JSON matching this exact schema:\n"
        "{\n"
        '  "executive_summary": "2-3 concise sentences summarizing what took place",\n'
        '  "primary_hypothesis": "The most likely real-world investigative narrative explanation of the events in sequence",\n'
        '  "alternative_hypotheses": ["Alternative explanation 1 to avoid confirmation bias", "Alternative explanation 2"],\n'
        '  "investigative_leads": ["Actionable lead 1 for the investigator (e.g. check keycards, CCTV, phone logs)", "Actionable lead 2"]\n'
        "}\n"
        "Do not include commentary outside the JSON block."
    )

    user_prompt = (
        f"SURVEILLANCE EVIDENCE CASE FILE: {file_name}\n"
        f"Duration: {duration_s:.1f} seconds\n"
        f"Forensic Integrity: {audit_str}\n"
        f"Environmental Acoustic Baseline: {env_str}\n\n"
        f"CHRONOLOGICAL ACOUSTIC TIMELINE LEDGER:\n{ledger_str}\n\n"
        "Reconstruct the forensic scenario now."
    )

    try:
        body = json.dumps(
            {
                "model": model,
                "system": system_prompt,
                "prompt": user_prompt,
                "format": "json",
                "stream": False,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            endpoint.rstrip("/") + "/api/generate",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = resp.read()
        obj = json.loads(data)
        raw_response = obj.get("response", "").strip()
        parsed = json.loads(raw_response)

        hyp = AIHypothesis(
            version=1,
            engine_used=f"ollama:{model}",
            executive_summary=parsed.get("executive_summary", fallback.executive_summary),
            primary_hypothesis=parsed.get("primary_hypothesis", fallback.primary_hypothesis),
            alternative_hypotheses=parsed.get("alternative_hypotheses", fallback.alternative_hypotheses),
            investigative_leads=parsed.get("investigative_leads", fallback.investigative_leads),
        )

        return ScenarioDossier(
            file_name=file_name,
            duration_s=duration_s,
            engine_used=hyp.engine_used,
            executive_summary=hyp.executive_summary,
            chronological_ledger=ledger,
            primary_hypothesis=hyp.primary_hypothesis,
            alternative_hypotheses=hyp.alternative_hypotheses,
            investigative_leads=hyp.investigative_leads,
            environmental_context=fallback.environmental_context,
            tamper_status=fallback.tamper_status,
            raw_ledger_events=raw_ledger_events or [],
            ai_hypothesis=hyp.to_dict(),
            user_annotations={},
        )
    except Exception as err:
        fallback.engine_used = f"deterministic_rule_engine (ollama fallback: {err})"
        if fallback.ai_hypothesis:
            fallback.ai_hypothesis["engine_used"] = fallback.engine_used
        return fallback


def build_scenario_from_file(
    file_path: str,
    use_ollama: bool = True,
    model: str = DEFAULT_MODEL,
    endpoint: str = DEFAULT_OLLAMA_ENDPOINT,
    z_thresh: float = 4.0,
) -> ScenarioDossier:
    """End-to-end scenario reconstruction from an audio file using unified event ledger."""
    sr, data = read_wav(file_path)
    dur = float(len(data) / sr if data.ndim == 1 else len(data) / sr)
    sig = data[:, 0] if data.ndim == 2 else data

    # 1. Pipeline modules
    classified = classify_file_events(file_path, z_thresh=z_thresh)
    vad_res = vad_file(file_path)
    anomalies = detect_file_anomalies(file_path, z_threshold=z_thresh)
    tones = steady_tones(sr, sig)
    harmonics = find_harmonic_series(tones)
    scene = classify_scene(sr, sig)
    audit = audit_file(file_path)

    # 2. Compile Unified EventLedger
    event_ledger = EventLedger()
    event_ledger.add_all(classify_to_ledger(classified))
    event_ledger.add_all(vad_to_ledger(vad_res))
    event_ledger.add_all(detect_to_ledger(anomalies))
    event_ledger.add_all(env_to_ledger(tones=tones, scene=scene, clip_duration=dur))
    event_ledger.add_all(forensics_to_ledger(audit))

    # Location fusion
    mains_tone = next((t.freq_hz for t in tones if abs(t.freq_hz - 50.0) <= 2.0 or abs(t.freq_hz - 60.0) <= 2.0), None)
    loc_est = LocationFusionScorer().estimate(grid_freq_hz=mains_tone, scene=scene, speech_detected=len(vad_res.segments) > 0)
    event_ledger.add_all(fusion_to_ledger(loc_est, clip_duration=dur))

    # 3. Build action ledger from EventLedger
    ledger = build_timeline_ledger(event_ledger)
    raw_events = event_ledger.to_list()

    file_name = os.path.basename(file_path)
    if use_ollama:
        return build_scenario_ollama(
            file_name=file_name,
            duration_s=dur,
            ledger=ledger,
            tones=tones,
            harmonics=harmonics,
            audit=audit,
            scene=scene,
            raw_ledger_events=raw_events,
            model=model,
            endpoint=endpoint,
        )
    else:
        return build_scenario_deterministic(
            file_name=file_name,
            duration_s=dur,
            ledger=ledger,
            tones=tones,
            harmonics=harmonics,
            audit=audit,
            scene=scene,
            raw_ledger_events=raw_events,
        )


def export_scenario_markdown(dossier: ScenarioDossier, export_path: str) -> None:
    """Format the ScenarioDossier into a court-ready tripartite Markdown Investigation Report."""
    now_str = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines = [
        f"# FORENSIC INCIDENT SCENARIO DOSSIER & COURTROOM LEDGER",
        f"",
        f"- **Evidence File**: `{dossier.file_name}`",
        f"- **Duration**: {dossier.duration_s:.2f} seconds",
        f"- **Reconstruction Engine**: `{dossier.engine_used}`",
        f"- **Acoustic Environment**: {dossier.environmental_context}",
        f"- **Chain of Custody / Tamper Status**: {dossier.tamper_status}",
        f"- **Certified Export Timestamp**: {now_str}",
        f"",
        f"---",
        f"",
        f"## SECTION 1: RAW FORENSIC SIGNAL FINDINGS (UNIFIED EVENT LEDGER)",
        f"",
        f"The table below contains the un-edited, sensor-level events extracted across acoustic modules.",
        f"",
        f"| Event ID | Start (s) | End (s) | Source Module | Physical Label | Confidence | Raw Metrics & Evidence |",
        f"| :--- | :---: | :---: | :--- | :--- | :---: | :--- |",
    ]

    for ev in dossier.raw_ledger_events:
        eid = ev.get("event_id", "N/A")
        st = f"{ev.get('start_time', 0.0):.2f}"
        et = f"{ev.get('end_time', 0.0):.2f}"
        mod = ev.get("source_module", "N/A")
        lbl = ev.get("label", "N/A")
        conf = f"{ev.get('confidence', 0.0) * 100.0:.0f}%"
        evidence_str = str(ev.get("metadata", {}).get("description") or ev.get("raw_metrics", {}))
        # Keep evidence concise
        if len(evidence_str) > 80:
            evidence_str = evidence_str[:77] + "..."
        lines.append(f"| `{eid}` | {st} | {et} | `{mod}` | **{lbl}** | {conf} | {evidence_str} |")

    lines.extend([
        f"",
        f"---",
        f"",
        f"## SECTION 2: AI-SYNTHESIZED INVESTIGATIVE HYPOTHESES",
        f"",
        f"### Executive Incident Summary",
        f"",
        f"{dossier.executive_summary}",
        f"",
        f"### Primary Investigative Hypothesis",
        f"",
        f"{dossier.primary_hypothesis}",
        f"",
        f"### Competing Alternative Hypotheses (Bias Mitigation)",
        f"",
    ])
    for alt in dossier.alternative_hypotheses:
        lines.append(f"- {alt}")

    lines.extend([
        f"",
        f"### Recommended Investigative Inquiries",
        f"",
    ])
    for lead in dossier.investigative_leads:
        lines.append(f"- [ ] {lead}")

    lines.extend([
        f"",
        f"---",
        f"",
        f"## SECTION 3: HUMAN ANALYST CERTIFIED RECONSTRUCTION",
        f"",
        f"Interactive chronological timeline audited by the forensic analyst.",
        f"",
        f"| Timestamp | Sound Interpretation | Status | Analyst Override / Notes | Deduced Physical Action |",
        f"| :--- | :--- | :---: | :--- | :--- |",
    ])

    for a in dossier.chronological_ledger:
        ann = dossier.user_annotations.get(a.event_id, {})
        status = ann.get("status", a.status).upper()
        notes = ann.get("analyst_notes", a.analyst_notes) or "—"
        label = ann.get("analyst_label") or a.sound_label
        lines.append(
            f"| `{a.time_str}` | **{label}** | `{status}` | {notes} | {a.deduced_action} |"
        )

    lines.extend([
        f"",
        f"---",
        f"",
        f"*Report generated by Infudio Forensic Audio Intelligence Workstation. Pure CPU signal processing — zero external cloud transmission.*",
    ])

    with open(export_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
