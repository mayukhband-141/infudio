"""Zero-dependency local HTTP server for the Infudio Evidence Triage UI."""

from __future__ import annotations

import io
import json
import os
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np

_WEB_DIR = Path(__file__).parent / "web"


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Not JSON serializable: {type(obj)}")


def _encode_json(data: Any) -> bytes:
    return json.dumps(data, default=_json_default, separators=(",", ":")).encode()


def _parse_multipart_file(headers, rfile) -> tuple[bytes, str]:
    content_type = headers.get("Content-Type", "")
    boundary = ""
    for part in content_type.split(";"):
        part = part.strip()
        if part.startswith("boundary="):
            boundary = part[9:].strip('"')
            break

    if not boundary:
        length = int(headers.get("Content-Length", 0))
        filename = headers.get("X-Filename", "upload.wav")
        return rfile.read(length), filename

    length = int(headers.get("Content-Length", 0))
    body = rfile.read(length)
    delim = f"--{boundary}".encode()
    parts = body.split(delim)
    for part in parts[1:]:
        if b"\r\n\r\n" not in part:
            continue
        header_block, _, file_data = part.partition(b"\r\n\r\n")
        file_data = file_data.rstrip(b"\r\n--")
        header_text = header_block.decode("utf-8", errors="replace")
        filename = "upload.wav"
        for line in header_text.splitlines():
            if "filename=" in line:
                fname_part = line.split("filename=")[1]
                filename = fname_part.strip().strip('"').split(";")[0].strip()
                break
        if file_data:
            return file_data, filename

    return b"", "upload.wav"


def _parse_multipart_files(headers, rfile) -> dict[str, tuple[bytes, str]]:
    content_type = headers.get("Content-Type", "")
    if "boundary=" not in content_type:
        return {}
    boundary = content_type.split("boundary=")[1].strip().strip('"').encode()
    length = int(headers.get("Content-Length", 0))
    body = rfile.read(length)
    delim = b"--" + boundary
    parts = body.split(delim)
    result = {}
    for part in parts[1:]:
        if b"\r\n\r\n" not in part:
            continue
        header_block, _, file_data = part.partition(b"\r\n\r\n")
        file_data = file_data.rstrip(b"\r\n--")
        header_text = header_block.decode("utf-8", errors="replace")
        name = "file"
        filename = "upload.wav"
        for line in header_text.splitlines():
            if 'name="' in line:
                name = line.split('name="')[1].split('"')[0]
            if "filename=" in line:
                fname_part = line.split("filename=")[1]
                filename = fname_part.strip().strip('"').split(";")[0].strip()
        if file_data:
            result[name] = (file_data, filename)
    return result


def _build_payload(audio_bytes: bytes, filename: str) -> dict:
    from infudio.audio_io import read_wav_channels
    from infudio.analyze import analyze_signal
    from infudio.environment import find_harmonic_series
    from infudio.features import FeatureExtractor
    from infudio.localize import gcc_phat_delay, estimate_azimuth

    suffix = Path(filename).suffix.lower() or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        f.write(audio_bytes)
        tmp_path = f.name

    try:
        sr, channels = read_wav_channels(tmp_path)
        x = np.mean(channels, axis=0) if len(channels) > 1 else channels[0]
        result = analyze_signal(sr, x)

        azimuth_deg = None
        if len(channels) == 2:
            try:
                delay = gcc_phat_delay(channels[0], channels[1], sr)
                azimuth_deg = round(float(estimate_azimuth(delay)), 1)
            except Exception:
                pass

        N_WAVE = 1000
        chunk = max(1, len(x) // N_WAVE)
        envelope = [
            round(float(np.max(np.abs(x[i: i + chunk]))), 5)
            for i in range(0, len(x), chunk)
        ][:N_WAVE]

        fe = FeatureExtractor(sr)
        x_spec = x[: sr * 90] if len(x) > sr * 90 else x
        _, _, mag = fe.stft(x_spec)
        spec_db = 20.0 * np.log10(mag + 1e-12)
        NF, NT = 40, 160
        fr = max(1, spec_db.shape[0] // NF)
        ft = max(1, spec_db.shape[1] // NT)
        spec = spec_db[::fr, ::ft][:NF, :NT]
        s_min, s_max = float(spec.min()), float(spec.max())
        denom = max(s_max - s_min, 1e-6)
        spec_norm = [
            [round((float(v) - s_min) / denom, 4) for v in row]
            for row in spec.tolist()
        ]

        import hashlib
        sha256_hash = hashlib.sha256(audio_bytes).hexdigest()
        file_size_bytes = len(audio_bytes)

        harmonics = find_harmonic_series(result["tones"])

        from infudio.classify import classify_event_sound

        events_out = []
        for ev in result["events"]:
            s_idx = max(0, int(ev.start * sr))
            e_idx = min(len(x), int(ev.end * sr))
            seg = x[s_idx:e_idx] if e_idx > s_idx else np.array([], dtype=np.float64)
            cands = classify_event_sound(sr, seg, kind=ev.kind, boost_db=ev.loudness_boost_db)
            primary = cands[0].label if cands else "Unknown Sound"
            events_out.append({
                "start": ev.start,
                "end": ev.end,
                "duration": round(ev.end - ev.start, 3),
                "kind": ev.kind,
                "peak_loudness_db": ev.peak_loudness_db,
                "baseline_db": ev.baseline_db,
                "loudness_boost_db": ev.loudness_boost_db,
                "dominant_bands": [[b, round(z, 2)] for b, z in ev.dominant_bands],
                "novelty": round(ev.novelty, 4),
                "primary_interpretation": primary,
                "candidates": [c.to_dict() for c in cands],
            })

        tones_out = [
            {"freq_hz": t.freq_hz, "level_db": t.level_db, "stability": t.stability, "band": t.band}
            for t in result["tones"]
        ]

        harmonics_out = [
            {"f0_hz": h.f0_hz, "level_db": h.level_db, "harmonics": h.harmonics, "band": h.band}
            for h in harmonics
        ]

        from infudio.forensics import audit_signal, to_ledger_events as forensics_to_ledger
        from infudio.vad import detect_voice_activity, to_ledger_events as vad_to_ledger
        from infudio.environment import classify_scene, to_ledger_events as env_to_ledger
        from infudio.fusion import LocationFusionScorer, to_ledger_events as fusion_to_ledger
        from infudio.ledger import EventLedger
        from infudio.detect import to_ledger_events as detect_to_ledger
        from infudio.localize import to_ledger_events as localize_to_ledger

        audit = audit_signal(sr, x, filename=filename)
        vad = detect_voice_activity(sr, x)
        scene = classify_scene(sr, x)
        dur = float(result["duration"])

        # Grid frequency candidate from tones
        mains_tone = next(
            (t.freq_hz for t in result["tones"] if abs(t.freq_hz - 50.0) <= 2.0 or abs(t.freq_hz - 60.0) <= 2.0),
            None,
        )
        loc_est = LocationFusionScorer().estimate(
            grid_freq_hz=mains_tone, scene=scene, speech_detected=len(vad.segments) > 0
        )

        event_ledger = EventLedger()
        event_ledger.add_all(vad_to_ledger(vad))
        event_ledger.add_all(detect_to_ledger(result["events"]))
        event_ledger.add_all(env_to_ledger(tones=result["tones"], scene=scene, clip_duration=dur))
        event_ledger.add_all(forensics_to_ledger(audit))
        if azimuth_deg is not None:
            loc_dict = {"azimuth_deg": azimuth_deg, "delay_s": round(float(delay), 5) if "delay" in locals() else 0.0}
            event_ledger.add_all(localize_to_ledger(loc_dict, end_time=dur))
        event_ledger.add_all(fusion_to_ledger(loc_est, clip_duration=dur))

        return {
            "sr": sr,
            "duration": result["duration"],
            "rms_db": result["rms_db"],
            "filename": filename,
            "sha256": sha256_hash,
            "file_size": file_size_bytes,
            "audit": audit.to_dict(),
            "vad": vad.to_dict(),
            "scene": scene.supporting_metrics,
            "scene_type": scene.scene_type,
            "scene_confidence": scene.confidence,
            "location": loc_est.to_dict(),
            "ledger": event_ledger.to_list(),
            "events": events_out,
            "tones": tones_out,
            "harmonics": harmonics_out,
            "waveform": envelope,
            "spectrogram": spec_norm,
            "has_doa": azimuth_deg is not None,
            "azimuth_deg": azimuth_deg,
        }
    finally:
        os.unlink(tmp_path)


def _rule_based_summary(payload: dict) -> str:
    events = payload.get("events", [])
    tones = payload.get("tones", [])
    harmonics = payload.get("harmonics", [])
    duration = payload.get("duration", 0)
    n = len(events)

    def fmt_ts(s: float) -> str:
        h, r = divmod(int(s), 3600)
        m, sec = divmod(r, 60)
        ms = int((s % 1) * 1000)
        return f"{h:02d}:{m:02d}:{sec:02d}.{ms:03d}"

    def fmt_dur(s: float) -> str:
        h, r = divmod(int(s), 3600)
        m, sec = divmod(r, 60)
        if h:
            return f"{h}h {m:02d}m {sec:02d}s"
        if m:
            return f"{m}m {sec:02d}s"
        return f"{sec}s"

    parts = [f"Recording duration: {fmt_dur(duration)}."]
    if n == 0:
        parts.append("No unusual acoustic events detected above the adaptive baseline.")
    else:
        kinds: dict[str, int] = {}
        for ev in events:
            kinds[ev["kind"]] = kinds.get(ev["kind"], 0) + 1
        kind_str = ", ".join(
            f"{v} {k}{'s' if v > 1 else ''}"
            for k, v in sorted(kinds.items(), key=lambda x: -x[1])
        )
        parts.append(f"{n} acoustic event{'s' if n > 1 else ''} flagged: {kind_str}.")
        first, last = events[0], events[-1]
        parts.append(f"First event at {fmt_ts(first['start'])} ({first['kind']}, +{first['loudness_boost_db']} dB deviation).")
        if n > 1:
            parts.append(f"Last event at {fmt_ts(last['start'])} ({last['kind']}, +{last['loudness_boost_db']} dB deviation).")

    if harmonics:
        h = harmonics[0]
        ovs = [f"{f:.0f} Hz" for f in h["harmonics"]]
        parts.append(
            f"Persistent harmonic signature detected: fundamental at {h['f0_hz']:.0f} Hz"
            + (f" with overtones at {', '.join(ovs)}." if ovs else ".")
        )
    elif tones:
        parts.append("Stable environmental tones: " + ", ".join(f"{t['freq_hz']:.0f} Hz" for t in tones[:3]) + ".")

    if payload.get("has_doa") and payload.get("azimuth_deg") is not None:
        parts.append(f"Sound source estimated at approximately {payload['azimuth_deg']}° from reference axis.")

    return " ".join(parts)


PRESETS: dict[str, dict] = {
    "hum_click": {"desc": "60 Hz Motor Hum + Click"},
    "sweep":     {"desc": "200 Hz to 3 kHz Frequency Sweep"},
    "burst":     {"desc": "Ambient Silence + Impact Burst"},
    "tone":      {"desc": "440 Hz Reference Tone"},
}


def _make_sample_wav(preset_id: str) -> bytes:
    from infudio import synth
    from scipy.io import wavfile
    sr = 16000
    if preset_id == "hum_click":
        hum = synth.sine(60.0, sr, 3.0, amp=0.3) + synth.sine(120.0, sr, 3.0, amp=0.15)
        click = synth.burst(0.05, sr, freq_hz=2000.0, amp=0.8)
        pad = synth.silence(sr, 1.5)
        x = hum.copy()
        s = len(pad)
        e = min(s + len(click), len(x))
        x[s:e] += click[: e - s]
    elif preset_id == "sweep":
        x = synth.sweep(200.0, 3000.0, sr, 3.0)
    elif preset_id == "burst":
        x = synth.concatenate(
            synth.silence(sr, 1.2),
            synth.burst(0.4, sr, freq_hz=800.0, amp=0.9),
            synth.silence(sr, 1.0),
        )
    else:
        x = synth.sine(440.0, sr, 2.5)
    buf = io.BytesIO()
    peak = np.max(np.abs(x)) + 1e-12
    wavfile.write(buf, sr, (x / peak * 32000).astype(np.int16))
    return buf.getvalue()


_MIME = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8", ".js": "application/javascript; charset=utf-8"}


class InfudioHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send(self, status: int, content_type: str, body: bytes, extra: dict | None = None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        if extra:
            for k, v in extra.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, data: Any, status: int = 200):
        self._send(status, "application/json", _encode_json(data))

    def _static(self, name: str):
        p = _WEB_DIR / name
        if not p.exists():
            self._json({"error": "Not found"}, 404)
            return
        self._send(200, _MIME.get(p.suffix.lower(), "application/octet-stream"), p.read_bytes())

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, PATCH, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, X-Filename")
        self.end_headers()

    def do_PATCH(self):
        r = self.path.split("?")[0]
        if r == "/api/scenario/annotate" or r.startswith("/api/scenario/") and r.endswith("/annotate"):
            try:
                length = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(length).decode()) if length > 0 else {}
                event_id = body.get("event_id")
                if not event_id:
                    self._json({"error": "Missing event_id"}, 400)
                    return
                from infudio.scenario import UserAnnotation
                ann = UserAnnotation(
                    event_id=event_id,
                    status=body.get("status", "confirmed"),
                    analyst_label=body.get("analyst_label", ""),
                    analyst_notes=body.get("analyst_notes", ""),
                )
                self._json({"status": "ok", "annotation": ann.to_dict()})
            except Exception as exc:
                self._json({"error": str(exc)}, 500)
        else:
            self._json({"error": "Not found"}, 404)


    def do_GET(self):
        r = self.path.split("?")[0]
        if r in ("/", "/index.html"):
            self._static("index.html")
        elif r == "/style.css":
            self._static("style.css")
        elif r == "/app.js":
            self._static("app.js")
        elif r == "/api/health":
            from infudio import __version__
            self._json({"status": "ok", "version": __version__})
        elif r == "/api/presets":
            self._json([{"id": k, "desc": v["desc"]} for k, v in PRESETS.items()])
        elif r.startswith("/api/sample/"):
            pid = r[len("/api/sample/"):]
            if pid not in PRESETS:
                self._json({"error": "Unknown preset"}, 404)
                return
            try:
                self._send(200, "audio/wav", _make_sample_wav(pid))
            except Exception as exc:
                self._json({"error": str(exc)}, 500)
        else:
            self._json({"error": "Not found"}, 404)

    def do_POST(self):
        r = self.path.split("?")[0]
        if r == "/api/analyze":
            try:
                audio_bytes, filename = _parse_multipart_file(self.headers, self.rfile)
                if not audio_bytes:
                    self._json({"error": "No audio data received"}, 400)
                    return
                self._json(_build_payload(audio_bytes, filename))
            except Exception as exc:
                import traceback
                self._json({"error": str(exc), "trace": traceback.format_exc()}, 500)
        elif r == "/api/analyze-stream":
            try:
                audio_bytes, filename = _parse_multipart_file(self.headers, self.rfile)
                if not audio_bytes:
                    self._json({"error": "No audio data received"}, 400)
                    return

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.close_connection = True

                def send_sse(data: dict, event_name: str = "message"):
                    try:
                        msg = f"event: {event_name}\ndata: {json.dumps(data, default=_json_default)}\n\n"
                        self.wfile.write(msg.encode("utf-8"))
                        self.wfile.flush()
                        return True
                    except (BrokenPipeError, ConnectionResetError):
                        return False

                send_sse({"status": "starting", "filename": filename, "file_size": len(audio_bytes)}, event_name="start")

                from infudio.audio_io import read_wav_channels
                suffix = Path(filename).suffix.lower() or ".wav"
                with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f_tmp:
                    f_tmp.write(audio_bytes)
                    tmp_path = f_tmp.name

                try:
                    sr, channels = read_wav_channels(tmp_path)
                    x = np.mean(channels, axis=0) if len(channels) > 1 else channels[0]
                    total_dur = float(len(x) / sr) if sr > 0 else 0.0

                    if total_dur >= 6.0:
                        num_chunks = min(8, max(2, int(total_dur / 15.0)))
                    else:
                        num_chunks = 1
                    chunk_samples = max(1, len(x) // num_chunks)
                    chunk_dur = total_dur / num_chunks

                    import concurrent.futures
                    def _analyze_chunk_slice(c_idx):
                        start_samp = c_idx * chunk_samples
                        end_samp = (c_idx + 1) * chunk_samples if c_idx < num_chunks - 1 else len(x)
                        x_c = x[start_samp:end_samp]
                        t_start = c_idx * chunk_dur
                        t_end = (c_idx + 1) * chunk_dur if c_idx < num_chunks - 1 else total_dur

                        c_rms = float(np.sqrt(np.mean(x_c ** 2) + 1e-12))
                        c_rms_db = round(float(20.0 * np.log10(c_rms + 1e-12)), 1)
                        c_peak = float(np.max(np.abs(x_c))) if len(x_c) > 0 else 0.0
                        c_peak_db = round(float(20.0 * np.log10(c_peak + 1e-12)), 1)

                        m_start, s_start = int(t_start // 60), int(t_start % 60)
                        m_end, s_end = int(t_end // 60), int(t_end % 60)
                        time_label = f"{m_start:02d}:{s_start:02d} - {m_end:02d}:{s_end:02d}"

                        from infudio.analyze import analyze_signal
                        c_res = analyze_signal(sr, x_c) if len(x_c) >= 512 else {"events": [], "tones": []}
                        c_events = c_res.get("events", [])
                        return {
                            "index": c_idx + 1,
                            "total": num_chunks,
                            "time_range": time_label,
                            "start_time": round(t_start, 2),
                            "end_time": round(t_end, 2),
                            "rms_db": c_rms_db,
                            "peak_db": c_peak_db,
                            "events_count": len(c_events),
                            "tones_count": len(c_res.get("tones", [])),
                        }

                    with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, num_chunks)) as executor:
                        future_to_idx = {executor.submit(_analyze_chunk_slice, i): i for i in range(num_chunks)}
                        for future in concurrent.futures.as_completed(future_to_idx):
                            c_data = future.result()
                            send_sse(c_data, event_name="chunk")

                    send_sse({"status": "Synthesizing master case dossier..."}, event_name="synthesizing")
                    full_payload = _build_payload(audio_bytes, filename)
                    send_sse(full_payload, event_name="complete")
                finally:
                    if os.path.exists(tmp_path):
                        try:
                            os.remove(tmp_path)
                        except Exception:
                            pass

            except Exception as exc:
                import traceback
                try:
                    self.wfile.write(f"event: error\ndata: {json.dumps({'error': str(exc), 'trace': traceback.format_exc()})}\n\n".encode())
                    self.wfile.flush()
                except Exception:
                    pass
        elif r == "/api/describe":
            try:
                length = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(length).decode())
                summary = None
                try:
                    from infudio.describe import _ollama_available, _ollama_generate, _build_prompt, DEFAULT_MODEL, DEFAULT_ENDPOINT
                    if _ollama_available(DEFAULT_ENDPOINT):
                        prompt_payload = {
                            "meta": {
                                "file": body.get("filename", "recording.wav"),
                                "sr": body.get("sr", 16000),
                                "duration": body.get("duration", 0),
                                "rms_db": body.get("rms_db", -30.0),
                            },
                            "summary": {},
                            "events": body.get("events", []),
                            "tones": body.get("tones", []),
                        }
                        prompt = _build_prompt(prompt_payload)
                        summary = _ollama_generate(prompt, DEFAULT_MODEL, DEFAULT_ENDPOINT)
                except Exception:
                    summary = None
                if not summary:
                    summary = _rule_based_summary(body)
                self._json({"summary": summary})
            except Exception as exc:
                self._json({"error": str(exc)}, 500)
        elif r == "/api/scenario":
            try:
                length = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(length).decode()) if length > 0 else {}
                from infudio.scenario import (
                    build_timeline_ledger,
                    build_scenario_ollama,
                    build_scenario_deterministic,
                    DEFAULT_MODEL,
                    DEFAULT_OLLAMA_ENDPOINT,
                )
                from infudio.classify import SoundCandidate, ClassifiedEvent
                from infudio.vad import VADResult, SpeechSegment
                from infudio.forensics import AuditReport

                raw_events = body.get("events", [])
                classified_events = []
                for ev in raw_events:
                    cands = [
                        SoundCandidate(
                            label=c.get("label", "Unknown"),
                            category=c.get("category", "ambient"),
                            confidence=c.get("confidence", 0.5),
                            description=c.get("description", ""),
                        )
                        for c in ev.get("candidates", [])
                    ]
                    classified_events.append(ClassifiedEvent(
                        start=ev.get("start", 0.0),
                        end=ev.get("end", 0.0),
                        duration_s=ev.get("duration", 0.0),
                        peak_loudness_db=ev.get("peak_loudness_db", 0.0),
                        loudness_boost_db=ev.get("loudness_boost_db", 0.0),
                        kind=ev.get("kind", "burst"),
                        candidates=cands,
                        primary_interpretation=ev.get("primary_interpretation", "Unknown Sound"),
                    ))

                raw_vad = body.get("vad", {})
                vad_segs = [
                    SpeechSegment(
                        start=s.get("start", 0.0),
                        end=s.get("end", 0.0),
                        duration=s.get("duration", 0.0),
                        confidence=s.get("confidence", 0.0),
                        mean_db=s.get("mean_db", -30.0),
                    )
                    for s in raw_vad.get("segments", [])
                ]
                vad_obj = VADResult(
                    total_speech_seconds=raw_vad.get("total_speech_seconds", 0.0),
                    speech_ratio=raw_vad.get("speech_ratio", 0.0),
                    segments=vad_segs,
                )

                raw_audit = body.get("audit", {})
                audit_obj = AuditReport(
                    file=body.get("filename", "recording.wav"),
                    duration=body.get("duration", 0.0),
                    samplerate=body.get("sr", 16000),
                    dc_offset=raw_audit.get("dc_offset", 0.0),
                    clipping_count=raw_audit.get("clipping_count", 0),
                    clipping_ratio=raw_audit.get("clipping_ratio", 0.0),
                    dropouts=raw_audit.get("dropouts", []),
                    splices=raw_audit.get("splices", []),
                    integrity_score=int(raw_audit.get("integrity_score", 100)),
                    verdict=raw_audit.get("verdict", "VERIFIED"),
                )

                raw_ledger = body.get("ledger", [])
                user_annotations = body.get("user_annotations", {})

                # If raw ledger is provided, build ledger from EventLedger
                if raw_ledger:
                    from infudio.ledger import LedgerEvent, EventLedger
                    ledger_events_objs = [LedgerEvent.from_dict(item) for item in raw_ledger]
                    el = EventLedger(ledger_events_objs)
                    ledger = build_timeline_ledger(el)
                else:
                    ledger = build_timeline_ledger(classified_events, vad_obj)

                model = body.get("model", DEFAULT_MODEL)
                use_ollama = body.get("use_ollama", True)

                if use_ollama:
                    dossier = build_scenario_ollama(
                        file_name=body.get("filename", "recording.wav"),
                        duration_s=body.get("duration", 0.0),
                        ledger=ledger,
                        tones=[],
                        harmonics=[],
                        audit=audit_obj,
                        raw_ledger_events=raw_ledger,
                        model=model,
                        endpoint=DEFAULT_OLLAMA_ENDPOINT,
                    )
                else:
                    dossier = build_scenario_deterministic(
                        file_name=body.get("filename", "recording.wav"),
                        duration_s=body.get("duration", 0.0),
                        ledger=ledger,
                        tones=[],
                        harmonics=[],
                        audit=audit_obj,
                        raw_ledger_events=raw_ledger,
                    )

                dossier.user_annotations = user_annotations
                if user_annotations:
                    for a in dossier.chronological_ledger:
                        if a.event_id in user_annotations:
                            ann = user_annotations[a.event_id]
                            a.status = ann.get("status", a.status)
                            if ann.get("analyst_label"):
                                a.sound_label = ann["analyst_label"]
                            if ann.get("analyst_notes"):
                                a.analyst_notes = ann["analyst_notes"]

                self._json(dossier.to_dict())
            except Exception as exc:
                self._json({"error": str(exc)}, 500)
        elif r == "/api/scenario/annotate":
            try:
                length = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(length).decode()) if length > 0 else {}
                event_id = body.get("event_id")
                if not event_id:
                    self._json({"error": "Missing event_id"}, 400)
                    return
                from infudio.scenario import UserAnnotation
                ann = UserAnnotation(
                    event_id=event_id,
                    status=body.get("status", "confirmed"),
                    analyst_label=body.get("analyst_label", ""),
                    analyst_notes=body.get("analyst_notes", ""),
                )
                self._json({"status": "ok", "annotation": ann.to_dict()})
            except Exception as exc:
                self._json({"error": str(exc)}, 500)
        elif r == "/api/scenario/export":
            try:
                length = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(length).decode()) if length > 0 else {}
                from infudio.scenario import ScenarioDossier, ScenarioAction, export_scenario_markdown
                actions = [
                    ScenarioAction(
                        time_str=a.get("time_str", "00:00"),
                        timestamp_s=a.get("timestamp_s", 0.0),
                        sound_label=a.get("sound_label", "Sound"),
                        confidence_pct=a.get("confidence_pct", 50.0),
                        category=a.get("category", "ambient"),
                        deduced_action=a.get("deduced_action", ""),
                        event_id=a.get("event_id", ""),
                        status=a.get("status", "unreviewed"),
                        analyst_notes=a.get("analyst_notes", ""),
                    )
                    for a in body.get("chronological_ledger", [])
                ]
                dossier = ScenarioDossier(
                    file_name=body.get("file_name", "recording.wav"),
                    duration_s=body.get("duration_s", 0.0),
                    engine_used=body.get("engine_used", "infudio_engine"),
                    executive_summary=body.get("executive_summary", ""),
                    chronological_ledger=actions,
                    primary_hypothesis=body.get("primary_hypothesis", ""),
                    alternative_hypotheses=body.get("alternative_hypotheses", []),
                    investigative_leads=body.get("investigative_leads", []),
                    environmental_context=body.get("environmental_context", ""),
                    tamper_status=body.get("tamper_status", ""),
                    raw_ledger_events=body.get("raw_ledger_events", []),
                    ai_hypothesis=body.get("ai_hypothesis"),
                    user_annotations=body.get("user_annotations", {}),
                )
                with tempfile.NamedTemporaryFile(suffix=".md", delete=False, mode="w", encoding="utf-8") as f:
                    export_scenario_markdown(dossier, f.name)
                    tmp_md_path = f.name
                try:
                    with open(tmp_md_path, "r", encoding="utf-8") as f:
                        md_content = f.read()
                    self._json({"status": "ok", "markdown": md_content})
                finally:
                    if os.path.exists(tmp_md_path):
                        os.unlink(tmp_md_path)
            except Exception as exc:
                self._json({"error": str(exc)}, 500)
        elif r == "/api/compare":
            try:
                files = _parse_multipart_files(self.headers, self.rfile)
                if len(files) < 2:
                    self._json({"error": "Two audio files (audio1 and audio2) required for comparison"}, 400)
                    return
                keys = list(files.keys())
                k1 = "audio1" if "audio1" in files else keys[0]
                k2 = "audio2" if "audio2" in files else keys[1]
                f1_data, f1_name = files[k1]
                f2_data, f2_name = files[k2]
                from infudio.compare import compare_signals
                from infudio.audio_io import read_wav
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf1:
                    tf1.write(f1_data)
                    p1 = tf1.name
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf2:
                    tf2.write(f2_data)
                    p2 = tf2.name
                try:
                    sr1, x1 = read_wav(p1)
                    sr2, x2 = read_wav(p2)
                    cmp_res = compare_signals(sr1, x1, sr2, x2, name1=f1_name, name2=f2_name)
                    self._json(cmp_res.to_dict())
                finally:
                    os.unlink(p1)
                    os.unlink(p2)
            except Exception as exc:
                self._json({"error": str(exc)}, 500)
        else:
            self._json({"error": "Not found"}, 404)


class InfudioServer:
    """Threaded local HTTP server for the Infudio web UI."""

    def __init__(self, port: int = 8765):
        self.port = port
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def start(self, daemon: bool = True) -> "InfudioServer":
        self._server = ThreadingHTTPServer(("127.0.0.1", self.port), InfudioHandler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=daemon)
        self._thread.start()
        return self

    def stop(self):
        if self._server:
            self._server.shutdown()
            self._server = None

    def serve_blocking(self):
        self._server = ThreadingHTTPServer(("127.0.0.1", self.port), InfudioHandler)
        try:
            self._server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            self._server.server_close()
