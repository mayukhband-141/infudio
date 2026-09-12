"""Command-line interface for infudio."""

from __future__ import annotations

import argparse
import json
import os
import sys

from infudio.analyze import analyze_file
from infudio.features import BAND_NAMES, FeatureExtractor
from infudio.environment import steady_tones
from infudio.localize import DirectionLocalizer
from infudio.scorers import build_scorer
from infudio import audio_io, synth
import infudio.describe as describe
import infudio.plot as iplot
from infudio.listen import LiveListener


def _print_events(events) -> None:
    """Print a formatted table of anomalous events."""
    if not events:
        print("no anomalous events detected")
        return
    print(f"{'start':>7} {'end':>7} {'peak_db':>8} {'boost_db':>8} {'kind':>6}  dominant bands")
    for e in events:
        bands = " ".join(f"{name}={z:.1f}" for name, z in e.dominant_bands)
        print(f"{e.start:>7.2f} {e.end:>7.2f} {e.peak_loudness_db:>8.1f} {e.loudness_boost_db:>8.1f} {e.kind:>6}  {bands}")


def _print_tones(tones, harmonics=None) -> None:
    """Print a formatted table of stable tones."""
    if not tones:
        print("no stable tones detected")
        return
    print(f"{'freq_hz':>9} {'level_db':>9} {'stability':>9}  band")
    for t in tones:
        print(f"{t.freq_hz:>9.1f} {t.level_db:>9.1f} {t.stability:>9.3f}  {t.band}")
    if harmonics:
        print("\nharmonic series:")
        for h in harmonics:
            ov = ", ".join(f"{f:.1f}Hz" for f in h.harmonics)
            print(f"  f0={h.f0_hz:.1f}Hz ({h.band}) -> harmonics: [{ov}]")


def cmd_detect(args: argparse.Namespace) -> int:
    """Handle the ``detect`` subcommand."""
    scorer = None
    if getattr(args, "load_baseline", None):
        from infudio.baseline import AdaptiveBaseline
        bl = AdaptiveBaseline.load(args.load_baseline)
        if args.scorer != "z":
            scorer = build_scorer(args.scorer, len(BAND_NAMES), args)
            scorer.baseline = bl
        else:
            scorer = build_scorer("z", len(BAND_NAMES), args)
            scorer.baseline = bl
    elif args.scorer != "z":
        if args.scorer in ("forest", "lof") and not (0.0 < args.contamination <= 0.5):
            print(f"error: --contamination must be in (0, 0.5], got {args.contamination}", file=sys.stderr)
            return 1
        scorer = build_scorer(args.scorer, len(BAND_NAMES), args)
        if args.scorer in ("forest", "lof"):
            args.z_thresh = min(args.z_thresh, 0.1)

    result = analyze_file(
        args.file,
        z_thresh=args.z_thresh,
        min_gap=args.min_gap,
        min_boost_db=args.min_boost_db,
        scorer=scorer,
    )
    if getattr(args, "save_baseline", None):
        result["scorer"].baseline.save(args.save_baseline)
        print(f"saved baseline to {args.save_baseline}")

    print(f"{result['file']}: sr={result['sr']}Hz duration={result['duration']}s rms={result['rms_db']}dB")
    _print_events(result["events"])
    _print_tones(result["tones"])
    return 0


def cmd_triage(args: argparse.Namespace) -> int:
    """Handle the ``triage`` subcommand — unified evidence triage report."""
    import hashlib
    import numpy as np
    from infudio.audio_io import read_wav_channels
    from infudio.analyze import analyze_signal
    from infudio.environment import find_harmonic_series
    from infudio.localize import gcc_phat_delay, estimate_azimuth

    path = args.file
    try:
        with open(path, "rb") as f:
            raw_bytes = f.read()
    except Exception as e:
        print(f"error reading file: {e}", file=sys.stderr)
        return 1

    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    file_size = len(raw_bytes)

    try:
        sr, channels = read_wav_channels(path)
    except Exception as e:
        print(f"error decoding audio: {e}", file=sys.stderr)
        return 1

    x = np.mean(channels, axis=0) if len(channels) > 1 else channels[0]
    result = analyze_signal(
        sr,
        x,
        z_thresh=args.z_thresh,
        min_gap=args.min_gap,
        min_boost_db=args.min_boost_db,
    )
    harmonics = find_harmonic_series(result["tones"])

    azimuth_deg = None
    if len(channels) == 2:
        try:
            delay = gcc_phat_delay(channels[0], channels[1], sr)
            azimuth_deg = round(float(estimate_azimuth(delay)), 1)
        except Exception:
            pass

    def fmt_ts(s: float) -> str:
        h, r = divmod(int(s), 3600)
        m, sec = divmod(r, 60)
        ms = int((s % 1) * 1000)
        return f"{h:02d}:{m:02d}:{sec:02d}.{ms:03d}"

    from infudio.forensics import audit_signal
    from infudio.vad import detect_voice_activity

    audit = audit_signal(sr, x, filename=os.path.basename(path))
    vad = detect_voice_activity(sr, x)

    events = result["events"]

    if args.json:
        payload = {
            "file": path,
            "sha256": sha256,
            "file_size": file_size,
            "sr": sr,
            "duration": result["duration"],
            "rms_db": result["rms_db"],
            "has_doa": azimuth_deg is not None,
            "azimuth_deg": azimuth_deg,
            "audit": audit.to_dict(),
            "vad": vad.to_dict(),
            "events": [
                {
                    "start": e.start,
                    "end": e.end,
                    "kind": e.kind,
                    "peak_db": e.peak_loudness_db,
                    "boost_db": e.loudness_boost_db,
                    "novelty": round(e.novelty, 4),
                    "dominant_bands": e.dominant_bands,
                }
                for e in events
            ],
            "tones": [{"freq_hz": t.freq_hz, "level_db": t.level_db, "band": t.band} for t in result["tones"]],
            "harmonics": [{"f0_hz": h.f0_hz, "level_db": h.level_db, "harmonics": h.harmonics} for h in harmonics],
        }
        print(json.dumps(payload, indent=2))
        return 0

    bar = "=" * 72
    print(f"\n{bar}")
    print("  INFUDIO FORENSIC EVIDENCE TRIAGE REPORT")
    print(f"{bar}")
    print(f"  File:       {os.path.basename(path)} ({file_size / (1024 * 1024):.2f} MB)")
    print(f"  SHA-256:    {sha256}")
    dur_str = f"{fmt_ts(result['duration'])} ({result['duration']:.2f}s)"
    print(f"  Audio:      {dur_str} | {sr:,} Hz | {result['rms_db']:.1f} dB RMS")
    if azimuth_deg is not None:
        print(f"  Direction:  ~{azimuth_deg}° relative azimuth")

    print(f"\n  [FORENSIC INTEGRITY AUDIT]")
    print(f"   • Integrity Score: {audit.integrity_score}/100 — {audit.verdict}")
    print(f"   • Sample Clipping: {audit.clipping_count} samples ({audit.clipping_ratio * 100:.2f}%)")
    print(f"   • Suspicious Cuts: {len(audit.splices)} phase discontinuity candidates")
    print(f"   • Ambient Dropouts:{len(audit.dropouts)} digital silence intervals")

    print(f"\n  [VOICE ACTIVITY & DIALOGUE]")
    if vad.segments:
        print(f"   • Speech Present:  {vad.total_speech_seconds:.1f}s ({vad.speech_ratio * 100:.1f}%) across {len(vad.segments)} segment(s)")
    else:
        print("   • No human vocal/speech patterns detected.")

    print(f"\n  [ENVIRONMENTAL ACOUSTIC FINGERPRINTS]")
    if harmonics:
        for h in harmonics:
            ovs = ", ".join(f"{f:.1f}Hz" for f in h.harmonics)
            print(f"   • Motor/Mains Harmonic: f0={h.f0_hz:.1f}Hz ({h.level_db:.1f} dB) -> [{ovs}]")
    elif result["tones"]:
        for t in result["tones"][:5]:
            print(f"   • Steady Tone: {t.freq_hz:.1f}Hz ({t.level_db:.1f} dB, {t.band})")
    else:
        print("   • No persistent stationary tones detected.")

    print(f"\n  [SURFACED ANOMALOUS MOMENTS: {len(events)} FLAGGED]")
    if not events:
        print("   • No acoustic moments exceeded the adaptive deviation threshold.")
    else:
        print(f"   {'TIMESTAMP':<14} {'TYPE':<9} {'BOOST':<10} {'PEAK':<9} {'DOMINANT BANDS'}")
        print(f"   {'-'*14} {'-'*9} {'-'*10} {'-'*9} {'-'*24}")
        for e in events:
            ts = fmt_ts(e.start)
            bands = " ".join(f"{b}={z:.1f}σ" for b, z in e.dominant_bands)
            print(f"   {ts:<14} {e.kind.upper():<9} +{e.loudness_boost_db:<8.1f}dB {e.peak_loudness_db:<7.1f}dB {bands}")

    print(f"{bar}\n")

    if args.export:
        try:
            with open(args.export, "w", encoding="utf-8") as f:
                f.write(f"# INFUDIO EVIDENCE REPORT\n\n")
                f.write(f"- File: `{os.path.basename(path)}`\n")
                f.write(f"- SHA-256: `{sha256}`\n")
                f.write(f"- Duration: {result['duration']:.2f}s\n")
                f.write(f"- Sample Rate: {sr} Hz\n")
                f.write(f"- Forensic Integrity: **{audit.integrity_score}/100** ({audit.verdict})\n")
                f.write(f"- Speech Activity: {vad.total_speech_seconds:.1f}s ({vad.speech_ratio * 100:.1f}% of audio)\n\n")
                f.write(f"## Flagged Anomalous Events ({len(events)})\n\n")
                f.write(f"| Timestamp | Kind | Boost | Peak | Bands |\n| :--- | :--- | :--- | :--- | :--- |\n")
                for e in events:
                    bands = " ".join(f"{b}({z:.1f}σ)" for b, z in e.dominant_bands)
                    f.write(f"| {fmt_ts(e.start)} | {e.kind} | +{e.loudness_boost_db:.1f} dB | {e.peak_loudness_db:.1f} dB | {bands} |\n")
            print(f"saved dossier report to {args.export}")
        except Exception as e:
            print(f"error exporting dossier: {e}", file=sys.stderr)
            return 1

    return 0


def cmd_audit(args: argparse.Namespace) -> int:
    """Handle the ``audit`` subcommand — forensic tampering and splice detection."""
    from infudio.forensics import audit_file
    try:
        report = audit_file(args.file)
    except Exception as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
        return 0

    bar = "=" * 70
    print(f"\n{bar}")
    print(f"  FORENSIC INTEGRITY AUDIT: {os.path.basename(args.file)}")
    print(f"{bar}")
    print(f"  Integrity Score:   {report.integrity_score} / 100")
    print(f"  Verdict:           {report.verdict}")
    print(f"  Sample Clipping:   {report.clipping_count} samples ({report.clipping_ratio * 100:.2f}%)")
    print(f"  DC Baseline:       {report.dc_offset:+.5f}")
    print(f"  Digital Dropouts:  {len(report.dropouts)} detected")
    print(f"  Phase Discontinuities / Splices: {len(report.splices)} detected")
    if report.splices:
        print("\n  Suspicious Cut/Splice Candidates:")
        for s in report.splices:
            print(f"   • at {s['time']:.3f}s (conf: {s['confidence']:.2f}): {s['details']}")
    if report.dropouts:
        print("\n  Artificial Digital Silence / Dropouts:")
        for d in report.dropouts:
            print(f"   • {d['start']:.2f}s to {d['end']:.2f}s ({d['duration']:.2f}s)")
    print(f"{bar}\n")
    return 0


def cmd_vad(args: argparse.Namespace) -> int:
    """Handle the ``vad`` subcommand — voice activity detection."""
    from infudio.vad import vad_file
    try:
        res = vad_file(args.file)
    except Exception as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(res.to_dict(), indent=2))
        return 0

    bar = "=" * 70
    print(f"\n{bar}")
    print(f"  VOICE ACTIVITY DETECTION: {os.path.basename(args.file)}")
    print(f"{bar}")
    print(f"  Total Dialogue Time: {res.total_speech_seconds:.2f} s ({res.speech_ratio * 100:.1f}% of recording)")
    print(f"  Speech Segments:     {len(res.segments)} identified\n")
    if res.segments:
        print(f"  {'START':<9} {'END':<9} {'DURATION':<10} {'RMS':<9} {'CONFIDENCE'}")
        print(f"  {'-'*9} {'-'*9} {'-'*10} {'-'*9} {'-'*10}")
        for s in res.segments:
            print(f"  {s.start:<9.2f} {s.end:<9.2f} {s.duration:<10.2f} {s.mean_db:<8.1f}dB {s.confidence * 100:<5.0f}%")
    else:
        print("  No voice or dialogue detected.")
    print(f"{bar}\n")
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    """Handle the ``compare`` subcommand — forensic acoustic comparison."""
    from infudio.compare import compare_files
    try:
        res = compare_files(args.file1, args.file2)
    except Exception as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(res.to_dict(), indent=2))
        return 0

    bar = "=" * 70
    print(f"\n{bar}")
    print(f"  FORENSIC ACOUSTIC COMPARISON")
    print(f"{bar}")
    print(f"  File A:             {os.path.basename(res.file1)} ({res.duration1}s, {res.rms1_db} dB)")
    print(f"  File B:             {os.path.basename(res.file2)} ({res.duration2}s, {res.rms2_db} dB)")
    print(f"  RMS Delta:          {res.rms_delta_db:+.2f} dB")
    print(f"  Time Alignment:     {res.time_offset_seconds:+.3f}s (cross-corr: {res.cross_correlation:.3f})")
    print(f"  Similarity Score:   {res.similarity_index} / 100")
    print(f"  Verdict:            {res.verdict}")
    print("\n  [ENVIRONMENTAL TONE DIFFERENTIAL]")
    if res.shared_tones:
        print(f"   • Shared Tones:      {', '.join(f'{f:.1f}Hz' for f in res.shared_tones)}")
    if res.new_tones_in_file2:
        print(f"   • New in File B:     {', '.join(f'{f:.1f}Hz' for f in res.new_tones_in_file2)}")
    if res.missing_tones_in_file2:
        print(f"   • Missing in File B: {', '.join(f'{f:.1f}Hz' for f in res.missing_tones_in_file2)}")
    if not (res.shared_tones or res.new_tones_in_file2 or res.missing_tones_in_file2):
        print("   • No stationary tones detected in either recording.")

    print(f"\n  [ANOMALY COUNTS]")
    print(f"   • File A: {res.events_count1} event(s) | File B: {res.events_count2} event(s)")
    print(f"{bar}\n")
    return 0


def cmd_enhance(args: argparse.Namespace) -> int:
    """Handle the ``enhance`` subcommand — forensic filtering and audio enhancement."""
    from infudio.enhance import enhance_file
    try:
        res = enhance_file(
            args.input,
            args.output,
            preset=args.preset,
            denoise_db=args.denoise_db,
            normalize=not args.no_norm,
        )
    except Exception as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    bar = "=" * 70
    print(f"\n{bar}")
    print(f"  FORENSIC AUDIO ENHANCEMENT")
    print(f"{bar}")
    print(f"  Input:        {os.path.basename(res['input_path'])} ({res['duration']:.2f}s, {res['sample_rate']} Hz, {res['channels']} ch)")
    print(f"  Output:       {res['output_path']}")
    print(f"  Preset:       {res['preset']}")
    print(f"  Denoise DB:   {res['denoise_db']} dB")
    print(f"  Peak Level:   {res['peak_before']} -> {res['peak_after']}")
    print(f"  Status:       Audio successfully filtered and saved to {res['output_path']}")
    print(f"{bar}\n")
    return 0


def cmd_batch(args: argparse.Namespace) -> int:
    """Handle the ``batch`` subcommand — multi-file surveillance batch triage."""
    from infudio.batch import batch_triage_directory, export_batch_dossier_markdown
    try:
        report = batch_triage_directory(
            args.directory,
            threshold=args.threshold,
            recursive=args.recursive,
        )
    except Exception as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
        return 0

    bar = "=" * 76
    print(f"\n{bar}")
    print(f"  SURVEILLANCE BATCH TRIAGE REPORT: {report.directory}")
    print(f"{bar}")
    print(f"  Files Scanned:        {report.total_files_scanned}")
    print(f"  Total Duration:       {report.total_duration_s:.1f}s ({report.total_duration_s/60.0:.1f} min)")
    print(f"  Total Speech:         {report.total_speech_duration_s:.1f}s")
    print(f"  Total Anomalies:      {report.total_anomalies_detected}")
    print(f"  Priority Breakdown:   🔴 High: {report.high_priority_count} | 🟡 Med: {report.medium_priority_count} | 🟢 Low: {report.low_priority_count}\n")

    print(f"  {'PRIORITY':<10} {'FILE':<24} {'DUR':<8} {'SP%':<6} {'EVTS':<6} {'MAX-Z':<8} {'INTEG':<7} {'NOTES'}")
    print(f"  {'-'*10} {'-'*24} {'-'*8} {'-'*6} {'-'*6} {'-'*8} {'-'*7} {'-'*20}")
    for f in report.files:
        p_str = f"[{f.priority_level}]"
        notes_preview = f.notes[0] if f.notes else ""
        if len(notes_preview) > 28:
            notes_preview = notes_preview[:25] + "..."
        fname = f.file_name if len(f.file_name) <= 24 else f.file_name[:21] + "..."
        print(f"  {p_str:<10} {fname:<24} {f.duration_s:<7.1f}s {f.speech_ratio_pct:<5.0f}% {f.event_count:<6} {f.max_anomaly_score:<7.1f}σ {f.integrity_score:<5.0f}%  {notes_preview}")

    print(f"{bar}\n")

    if args.export:
        try:
            export_batch_dossier_markdown(report, args.export)
            print(f"saved batch dossier to {args.export}\n")
        except Exception as e:
            print(f"error exporting batch dossier: {e}", file=sys.stderr)
            return 1

    return 0


def cmd_classify(args: argparse.Namespace) -> int:
    """Handle the ``classify`` subcommand — sound identification & candidate probabilities."""
    from infudio.classify import classify_file_events
    try:
        events = classify_file_events(args.file, z_thresh=args.z_thresh)
    except Exception as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps([e.to_dict() for e in events], indent=2))
        return 0

    bar = "=" * 76
    print(f"\n{bar}")
    print(f"  ACOUSTIC SOUND IDENTIFICATION & PROBABILITIES: {os.path.basename(args.file)}")
    print(f"{bar}")
    if not events:
        print("  No anomalous moments detected in file.")
    else:
        print(f"  {'TIME':<14} {'PRIMARY SOUND INTERPRETATION':<34} {'CONF':<7} {'TOP ALTERNATIVE'}")
        print(f"  {'-'*14} {'-'*34} {'-'*7} {'-'*20}")
        for e in events:
            t_str = f"{e.start:.2f}s - {e.end:.2f}s"
            top = e.candidates[0] if e.candidates else None
            alt = e.candidates[1].label if len(e.candidates) > 1 else "—"
            lbl = top.label if top else "Unknown"
            conf_str = f"{top.confidence*100:.0f}%" if top else "—"
            print(f"  {t_str:<14} {lbl:<34} {conf_str:<7} {alt}")
    print(f"{bar}\n")
    return 0


def cmd_scenario(args: argparse.Namespace) -> int:
    """Handle the ``scenario`` subcommand — incident scenario reconstruction."""
    from infudio.scenario import build_scenario_from_file, export_scenario_markdown
    try:
        dossier = build_scenario_from_file(
            args.file,
            use_ollama=not args.deterministic,
            model=args.model,
            z_thresh=args.z_thresh,
        )
    except Exception as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(dossier.to_dict(), indent=2))
        return 0

    bar = "=" * 76
    print(f"\n{bar}")
    print(f"  FORENSIC SCENARIO RECONSTRUCTION: {dossier.file_name}")
    print(f"  Engine: {dossier.engine_used}")
    print(f"{bar}\n")
    print(f"  EXECUTIVE INCIDENT SUMMARY:")
    print(f"  {dossier.executive_summary}\n")
    print(f"  PRIMARY INVESTIGATIVE HYPOTHESIS:")
    print(f"  {dossier.primary_hypothesis}\n")
    if dossier.alternative_hypotheses:
        print("  COMPETING ALTERNATIVE HYPOTHESES:")
        for alt in dossier.alternative_hypotheses:
            print(f"   - {alt}")
        print()

    if dossier.chronological_ledger:
        print("  CHRONOLOGICAL ACTION LEDGER:")
        print(f"  {'TIMESTAMP':<12} {'SOUND':<28} {'CONF':<7} {'DEDUCED ACTION'}")
        print(f"  {'-'*12} {'-'*28} {'-'*7} {'-'*28}")
        for a in dossier.chronological_ledger:
            c_str = f"{a.confidence_pct:.0f}%"
            print(f"  {a.time_str:<12} {a.sound_label:<28} {c_str:<7} {a.deduced_action}")
        print()

    if dossier.investigative_leads:
        print("  RECOMMENDED INVESTIGATIVE INQUIRIES:")
        for lead in dossier.investigative_leads:
            print(f"   [ ] {lead}")
        print()

    print(f"{bar}\n")

    if args.export:
        try:
            export_scenario_markdown(dossier, args.export)
            print(f"saved scenario dossier to {args.export}\n")
        except Exception as e:
            print(f"error exporting scenario: {e}", file=sys.stderr)
            return 1

    return 0


def cmd_env(args: argparse.Namespace) -> int:
    """Handle the ``env`` subcommand."""
    from infudio.environment import EnvironmentAnalyzer
    sr, data = audio_io.read_wav(args.file)
    ea = EnvironmentAnalyzer(sr)
    tones, series = ea.analyze_with_harmonics(data, min_prominence_db=args.min_prominence, stable_tol=args.stable_tol)
    _print_tones(tones, series)
    return 0


def cmd_view(args: argparse.Namespace) -> int:
    """Handle the ``view`` subcommand."""
    from infudio.terminal_view import render_spectrogram
    try:
        out = render_spectrogram(args.file, width=args.width, height=args.height, use_ascii=args.ascii)
        print(out)
        return 0
    except Exception as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


def cmd_locate(args: argparse.Namespace) -> int:
    """Handle the ``locate`` subcommand."""
    if args.spacing <= 0.0:
        print(f"error: --spacing must be > 0, got {args.spacing}", file=sys.stderr)
        return 1
    loc = DirectionLocalizer(args.sr, mic_spacing_m=args.spacing, ref_angle_deg=args.ref)
    channels = []
    sr_values = []
    if args.file2:
        for path in (args.file1, args.file2):
            sr, data = audio_io.read_wav(path)
            sr_values.append(sr)
            channels.append(data)
        if sr_values[0] != sr_values[1]:
            print(f"warning: sample rates differ ({sr_values[0]} vs {sr_values[1]}), using --sr={args.sr}", file=sys.stderr)
    else:
        sr, chs = audio_io.read_wav_channels(args.file1)
        if len(chs) < 2:
            print("error: single file must have at least 2 channels (stereo) for localization", file=sys.stderr)
            return 1
        channels = chs[:2]
        sr_values = [sr, sr]

    min_len = min(len(c) for c in channels)
    if min_len < 2:
        print("error: inputs are too short to localize", file=sys.stderr)
        return 1
    channels = [c[:min_len] for c in channels]
    res = loc.locate(channels)
    print(f"delay_s={res['delay_s']}s azimuth={res['azimuth_deg']}deg")
    return 0


def cmd_synth(args: argparse.Namespace) -> int:
    """Handle the ``synth`` subcommand."""
    parts = {
        "tone": synth.sine(args.freq, args.sr, args.duration, amp=args.amp),
        "noise": synth.white_noise(args.sr, args.duration, amp=args.amp),
        "sweep": synth.sweep(args.f0, args.f1, args.sr, args.duration, amp=args.amp) if args.kind_size == "sweep" else None,
    }
    signal = parts.get(args.kind_size)
    if signal is None:
        signal = parts["tone"]
    synth.write_wav(args.output, args.sr, signal)
    print(f"wrote {args.output}")
    return 0


def cmd_features(args: argparse.Namespace) -> int:
    """Handle the ``features`` subcommand."""
    sr, data = audio_io.read_wav(args.file)
    fe = FeatureExtractor(sr)
    spec = fe.compute(data)
    if spec is None:
        print("no frames extracted", file=sys.stderr)
        return 1

    if args.json:
        sc = fe.summary(data)
        payload = {
            "meta": {
                "file": args.file,
                "sr": sr,
                "duration": round(data.size / sr, 3),
                "frame_rate": spec["frame_rate"],
                "rms_db": spec["rms_db"],
            },
            "feature": {
                "bands_db": spec["bands_db"].tolist(),
                "mfcc": spec["mfcc"].tolist(),
                "spectral_contrast": spec["spectral_contrast"].tolist(),
                "centroid": spec["centroid"].tolist(),
                "spread": spec["spread"].tolist(),
                "rolloff": spec["rolloff"].tolist(),
                "flatness": spec["flatness"].tolist(),
                "flux": spec["flux"].tolist(),
                "zcr": spec["zcr"].tolist(),
                "onset_strength": spec["onset_strength"].tolist(),
                "rms_frame_db": spec["rms_frame_db"].tolist(),
            },
            "summary": sc["frames"],
        }
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        print(f"wrote {args.json}")

    if args.summary or not args.json:
        sc = fe.summary(data)
        print(f"{args.file}: sr={sr}Hz duration={sc['duration']}s rms={sc['rms_db']}dB")
        print(f"per-frame aggregate over {len(spec['t'])} frames:")
        print(f"{'feature':<18}{'mean':>12}{'std':>10}{'min':>10}{'max':>10}")
        for name, s in sc["frames"].items():
            print(f"{name:<18}{s['mean']:>12.3f}{s['std']:>10.3f}{s['min']:>10.3f}{s['max']:>10.3f}")
    return 0


def cmd_describe(args: argparse.Namespace) -> int:
    """Handle the ``describe`` subcommand."""
    if args.live:
        if args.sr <= 0 or args.chunk <= 0 or args.report_every <= 0:
            print("error: --sr/--chunk/--report-every must be > 0 with --live", file=sys.stderr)
            return 1
        if args.seconds is not None and args.seconds <= 0:
            print("error: --seconds must be > 0 with --live", file=sys.stderr)
            return 1
        try:
            describe.describe_stream(
                seconds=args.seconds,
                model=args.model,
                endpoint=args.endpoint,
                sr=args.sr,
                chunk_seconds=args.chunk,
                report_every=args.report_every,
                device=args.device,
                z_thresh=args.z_thresh,
                min_gap=args.min_gap,
                min_boost_db=args.min_boost_db,
                min_prominence_db=args.min_prominence,
            )
        except RuntimeError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        return 0
    if not args.file:
        print("error: describe requires a FILE or --live", file=sys.stderr)
        return 1
    try:
        text = describe.describe(
            args.file,
            model=args.model,
            endpoint=args.endpoint,
            z_thresh=args.z_thresh,
            min_gap=args.min_gap,
            min_boost_db=args.min_boost_db,
            min_prominence_db=args.min_prominence,
        )
    except RuntimeError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(text)
    return 0


def cmd_plot(args: argparse.Namespace) -> int:
    """Handle the ``plot`` subcommand."""
    output = args.output
    if output is None:
        base = os.path.splitext(os.path.basename(args.file))[0]
        output = base + ".png"
    try:
        iplot.plot_file(args.file, output=output, show=args.show)
    except Exception as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


def cmd_listen(args: argparse.Namespace) -> int:
    """Handle the ``listen`` subcommand."""
    if args.sr <= 0:
        print(f"error: --sr must be > 0, got {args.sr}", file=sys.stderr)
        return 1
    if args.chunk <= 0:
        print(f"error: --chunk must be > 0, got {args.chunk}", file=sys.stderr)
        return 1
    if args.seconds is not None and args.seconds <= 0:
        print(f"error: --seconds must be > 0, got {args.seconds}", file=sys.stderr)
        return 1
    listener = LiveListener(
        sr=args.sr,
        chunk_seconds=args.chunk,
        z_thresh=args.z_thresh,
        min_gap=args.min_gap,
        min_boost_db=args.min_boost_db,
    )
    if args.devices:
        try:
            import sounddevice as sd
        except (ImportError, OSError):
            print("sounddevice / PortAudio is not available; cannot list devices", file=sys.stderr)
            return 1
        for i, d in enumerate(sd.query_devices()):
            mark = "->" if i == sd.default.device[0] else "  "
            print(f"{mark} {i}: {d['name']} ({d['max_input_channels']} in)")
        return 0
    if getattr(args, "load_baseline", None):
        from infudio.baseline import AdaptiveBaseline
        bl = AdaptiveBaseline.load(args.load_baseline)
        listener.det.scorer.baseline = bl

    try:
        if args.json:
            import json as _json
            listener.run(
                seconds=args.seconds, device=args.device, channels=args.channels,
                print_fn=lambda _m: None,
                emit_json=lambda obj: print(_json.dumps(obj, separators=(",", ":"))),
            )
        else:
            listener.run(seconds=args.seconds, device=args.device, channels=args.channels)
    except KeyboardInterrupt:
        print("stopped by user")
    except Exception as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    finally:
        if getattr(args, "save_baseline", None):
            listener.det.scorer.baseline.save(args.save_baseline)
            print(f"saved baseline to {args.save_baseline}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser with all subcommands."""
    parser = argparse.ArgumentParser(prog="infudio", description="Audio intelligence toolkit.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_triage = sub.add_parser("triage", help="unified audio evidence triage report for investigators")
    p_triage.add_argument("file", help="audio file to triage")
    p_triage.add_argument("--z-thresh", type=float, default=4.0)
    p_triage.add_argument("--min-gap", type=float, default=0.5)
    p_triage.add_argument("--min-boost-db", type=float, default=9.0, dest="min_boost_db")
    p_triage.add_argument("--json", action="store_true", help="output triage report as JSON")
    p_triage.add_argument("--export", metavar="FILE.md", help="export evidence dossier as a Markdown report")
    p_triage.set_defaults(func=cmd_triage)

    p_audit = sub.add_parser("audit", help="perform forensic integrity, splice, and tampering audit")
    p_audit.add_argument("file", help="audio file to audit")
    p_audit.add_argument("--json", action="store_true", help="output audit report as JSON")
    p_audit.set_defaults(func=cmd_audit)

    p_vad = sub.add_parser("vad", help="detect voice activity and dialogue intervals")
    p_vad.add_argument("file", help="audio file to analyze")
    p_vad.add_argument("--json", action="store_true", help="output VAD results as JSON")
    p_vad.set_defaults(func=cmd_vad)

    p_comp = sub.add_parser("compare", help="forensic acoustic comparison between two recordings")
    p_comp.add_argument("file1", help="reference/baseline audio file")
    p_comp.add_argument("file2", help="comparison/surveillance audio file")
    p_comp.add_argument("--json", action="store_true", help="output comparison as JSON")
    p_comp.set_defaults(func=cmd_compare)

    p_enhance = sub.add_parser("enhance", help="enhance, filter, and denoise surveillance recordings")
    p_enhance.add_argument("input", help="input audio file")
    p_enhance.add_argument("output", help="output enhanced WAV file")
    p_enhance.add_argument("--preset", choices=["speech", "clarity", "rumble_cut", "hiss_cut", "notch50", "notch60", "denoise_only"], default="speech",
                           help="enhancement preset (default: speech)")
    p_enhance.add_argument("--denoise-db", type=float, default=6.0, dest="denoise_db", help="spectral noise reduction in dB (default: 6.0)")
    p_enhance.add_argument("--no-norm", action="store_true", help="do not normalize output audio")
    p_enhance.set_defaults(func=cmd_enhance)

    p_batch = sub.add_parser("batch", help="triage an entire folder of surveillance audio files")
    p_batch.add_argument("directory", help="directory containing audio files")
    p_batch.add_argument("--threshold", type=float, default=5.0, help="anomaly detection threshold (default: 5.0)")
    p_batch.add_argument("--recursive", "-r", action="store_true", help="scan subdirectories recursively")
    p_batch.add_argument("--export", metavar="FILE.md", help="export master dossier markdown report")
    p_batch.add_argument("--json", action="store_true", help="output batch report as JSON")
    p_batch.set_defaults(func=cmd_batch)

    p_classify = sub.add_parser("classify", help="identify probable physical sounds and calculate confidence")
    p_classify.add_argument("file", help="audio file to classify")
    p_classify.add_argument("--z-thresh", type=float, default=3.0, help="anomaly detection threshold (default: 3.0)")
    p_classify.add_argument("--json", action="store_true", help="output sound classifications as JSON")
    p_classify.set_defaults(func=cmd_classify)

    p_scen = sub.add_parser("scenario", help="reconstruct physical timeline scenario and competing hypotheses")
    p_scen.add_argument("file", help="audio file to reconstruct")
    p_scen.add_argument("--model", default="gemma3:4b", help="local Ollama model (default: gemma3:4b)")
    p_scen.add_argument("--z-thresh", type=float, default=3.0, help="anomaly detection threshold (default: 3.0)")
    p_scen.add_argument("--deterministic", action="store_true", help="force deterministic rule engine without LLM")
    p_scen.add_argument("--export", metavar="FILE.md", help="export scenario report to Markdown")
    p_scen.add_argument("--json", action="store_true", help="output scenario dossier as JSON")
    p_scen.set_defaults(func=cmd_scenario)

    p_detect = sub.add_parser("detect", help="detect anomalous events in an audio file")
    p_detect.add_argument("file")
    p_detect.add_argument("--z-thresh", type=float, default=4.0)
    p_detect.add_argument("--min-gap", type=float, default=0.5)
    p_detect.add_argument("--min-boost-db", type=float, default=9.0, dest="min_boost_db")
    p_detect.add_argument("--scorer", choices=["z", "mad", "rolling", "mahalanobis", "forest", "lof"], default="z",
                          help="anomaly scorer: z = adaptive z-score, mad = median-absolute-deviation, "
                               "rolling = fixed-window z-score, mahalanobis = online covariance distance, "
                               "forest = IsolationForest, lof = Local Outlier Factor")
    p_detect.add_argument("--save-baseline", metavar="FILE", help="save the learned baseline state to a JSON file")
    p_detect.add_argument("--load-baseline", metavar="FILE", help="load a pre-trained baseline state from a JSON file")
    p_detect.add_argument("--window", type=int, default=128, help="window size for mad/rolling scorers (frames)")
    p_detect.add_argument("--history", type=int, default=400, help="training window for forest/lof (frames)")
    p_detect.add_argument("--refit", type=int, default=30, help="refit cadence for forest/lof (frames)")
    p_detect.add_argument("--seed", type=int, default=0, help="random seed for ML scorers")
    p_detect.add_argument("--n-estimators", type=int, default=100, dest="n_estimators",
                          help="number of trees for the IsolationForest scorer")
    p_detect.add_argument("--contamination", type=float, default=0.05,
                          help="expected outlier proportion for forest/lof scorers")
    p_detect.add_argument("--n-neighbors", type=int, default=20, dest="n_neighbors",
                          help="number of neighbours for the LOF scorer")
    p_detect.set_defaults(func=cmd_detect)

    p_view = sub.add_parser("view", help="render an ASCII/Unicode spectrogram in the terminal")
    p_view.add_argument("file", help="WAV file to visualize")
    p_view.add_argument("--width", type=int, default=70, help="width in terminal columns")
    p_view.add_argument("--height", type=int, default=16, help="height in terminal rows")
    p_view.add_argument("--ascii", action="store_true", help="use plain ASCII characters instead of Unicode blocks")
    p_view.set_defaults(func=cmd_view)

    p_env = sub.add_parser("env", help="identify stable environmental tones")
    p_env.add_argument("file")
    p_env.add_argument("--min-prominence", type=float, default=6.0, dest="min_prominence")
    p_env.add_argument("--stable-tol", type=float, default=0.05, dest="stable_tol")
    p_env.set_defaults(func=cmd_env)

    p_loc = sub.add_parser("locate", help="estimate direction of arrival from two mono files or one stereo file")
    p_loc.add_argument("file1", help="first mono WAV file, or a stereo WAV file")
    p_loc.add_argument("file2", nargs="?", default=None, help="second mono WAV file (optional if file1 is stereo)")
    p_loc.add_argument("--sr", type=int, default=48000)
    p_loc.add_argument("--spacing", type=float, default=0.15)
    p_loc.add_argument("--ref", type=float, default=0.0)
    p_loc.set_defaults(func=cmd_locate)

    p_syn = sub.add_parser("synth", help="synthesize a test signal to a wav file")
    p_syn.add_argument("output")
    p_syn.add_argument("--sr", type=int, default=44100)
    p_syn.add_argument("--duration", type=float, default=2.0)
    p_syn.add_argument("--amp", type=float, default=0.5)
    p_syn.add_argument("--kind", choices=["tone", "noise", "sweep"], default="tone", dest="kind_size")
    p_syn.add_argument("--freq", type=float, default=1000.0)
    p_syn.add_argument("--f0", type=float, default=200.0)
    p_syn.add_argument("--f1", type=float, default=4000.0)
    p_syn.set_defaults(func=cmd_synth)

    p_feat = sub.add_parser("features", help="dump per-frame audio features for a wav file")
    p_feat.add_argument("file")
    p_feat.add_argument("--summary", action="store_true", help="print per-frame aggregate stats")
    p_feat.add_argument("--json", metavar="OUT.json", help="write the full feature matrix to a JSON file")
    p_feat.set_defaults(func=cmd_features)

    p_desc = sub.add_parser("describe", help="get a natural-language description of an audio file via Ollama")
    p_desc.add_argument("file", nargs="?", help="audio file to describe (omit with --live to stream the mic)")
    p_desc.add_argument("--model", default=None, help="Ollama model to use (default: first local model)")
    p_desc.add_argument("--endpoint", default=describe.DEFAULT_ENDPOINT, help="Ollama server endpoint")
    p_desc.add_argument("--z-thresh", type=float, default=4.0)
    p_desc.add_argument("--min-gap", type=float, default=0.5)
    p_desc.add_argument("--min-boost-db", type=float, default=9.0, dest="min_boost_db")
    p_desc.add_argument("--min-prominence", type=float, default=6.0, dest="min_prominence")
    p_desc.add_argument("--live", action="store_true", help="stream microphone audio and describe it periodically")
    p_desc.add_argument("--seconds", type=float, default=None, help="capture duration when --live (default: until Ctrl+C)")
    p_desc.add_argument("--sr", type=int, default=48000, help="sample rate when --live")
    p_desc.add_argument("--chunk", type=float, default=4.0, help="capture buffer in seconds when --live")
    p_desc.add_argument("--report-every", type=float, default=20.0, help="seconds of audio between descriptions when --live")
    p_desc.add_argument("--device", type=int, default=None, help="sounddevice input device index when --live")
    p_desc.set_defaults(func=cmd_describe)

    p_plot = sub.add_parser("plot", help="render a feature visualization of an audio file to a PNG")
    p_plot.add_argument("file")
    p_plot.add_argument("--output", default=None, help="output PNG path (default: <file-basename>.png)")
    p_plot.add_argument("--show", action="store_true", help="show the plot in a window")
    p_plot.set_defaults(func=cmd_plot)

    p_listen = sub.add_parser("listen", help="live-stream microphone audio and detect anomalous events in real time")
    p_listen.add_argument("--seconds", type=float, default=None, help="stop after N seconds (default: run until Ctrl+C)")
    p_listen.add_argument("--sr", type=int, default=48000)
    p_listen.add_argument("--chunk", type=float, default=1.0, help="analysis chunk size in seconds")
    p_listen.add_argument("--channels", type=int, default=1)
    p_listen.add_argument("--device", type=int, default=None, help="sounddevice input device index")
    p_listen.add_argument("--devices", action="store_true", help="list available input devices and exit")
    p_listen.add_argument("--z-thresh", type=float, default=4.0)
    p_listen.add_argument("--min-gap", type=float, default=0.5)
    p_listen.add_argument("--min-boost-db", type=float, default=9.0, dest="min_boost_db")
    p_listen.add_argument("--save-baseline", metavar="FILE", help="save the learned baseline state to a JSON file")
    p_listen.add_argument("--load-baseline", metavar="FILE", help="load a pre-trained baseline state from a JSON file")
    p_listen.add_argument("--json", action="store_true",
                          help="emit one JSON object per line (events + level changes) instead of prose")
    p_listen.set_defaults(func=cmd_listen)

    p_serve = sub.add_parser("serve", help="launch the Evidence Triage web UI in your browser")
    p_serve.add_argument("--port", type=int, default=8765, help="port to listen on (default: 8765)")
    p_serve.add_argument("--no-browser", action="store_true", dest="no_browser",
                         help="do not open the browser automatically")
    p_serve.set_defaults(func=cmd_serve)

    return parser


def cmd_serve(args: argparse.Namespace) -> int:
    """Handle the ``serve`` subcommand — launch the web UI."""
    import threading
    import webbrowser
    from infudio.server import InfudioServer

    port = args.port
    url  = f"http://localhost:{port}"
    bar  = "-" * 45
    print(f"\n  +{bar}+")
    print(f"  |  INFUDIO  -  Audio Evidence Triage UI       |")
    print(f"  |                                             |")
    print(f"  |  Local:  {url:<35}|")
    print(f"  |                                             |")
    print(f"  |  Press Ctrl+C to stop.                      |")
    print(f"  +{bar}+\n")

    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    InfudioServer(port=port).serve_blocking()
    return 0


def main(argv: list[str] | None = None) -> int:
    """Entry point for the ``infudio`` CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        res = args.func(args)
        return int(res) if res is not None else 0
    except Exception as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
