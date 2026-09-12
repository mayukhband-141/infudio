import os
import numpy as np
import pytest

from infudio import (
    AdaptiveBaseline,
    EventDetector,
    FeatureExtractor,
    gcc_phat_delay,
    estimate_azimuth,
    estimate_distance_ratio,
    analyze,
    cli,
    synth,
)
from infudio.scorers import ZScoreScorer, ForestScorer, MADScorer, RollingZScorer, LOFScorer, build_scorer
from infudio.audio_io import read_wav, iter_wav_chunks
from infudio.features import BAND_NAMES
from infudio.environment import steady_tones, EnvironmentAnalyzer
from infudio.localize import DirectionLocalizer

SR = 44100


def test_adaptive_baseline_tracks_steady_signal():
    bl = AdaptiveBaseline(3)
    for _ in range(40):
        bl.update(np.array([10.0, 20.0, 30.0]))
    assert bl.is_warm()
    s = bl.score(np.array([10.0, 20.0, 30.0]))
    assert np.all(np.abs(s) < 1e-6)


def test_adaptive_baseline_anomaly_scores_high():
    bl = AdaptiveBaseline(1)
    for _ in range(40):
        bl.update(np.array([0.0]))
    s = bl.score(np.array([50.0]))
    assert s[0] > 4.0


def test_feature_extractor_band_power():
    fe = FeatureExtractor(SR)
    x = synth.sine(1000.0, SR, 1.0)
    spec = fe.compute(x)
    assert spec["bands_db"].shape[0] == len(BAND_NAMES)
    assert spec["frame_rate"] == pytest.approx(SR / fe.hop)
    assert spec["rms_db"] == pytest.approx(-9.03, abs=1.0)


def test_detector_emits_event_on_loud_burst():
    sr = SR
    det = EventDetector(BAND_NAMES, sr / 512.0)
    silence_vec = np.full(len(BAND_NAMES), -90.0)
    for _ in range(60):
        det.feed(silence_vec, 0.0, dt=1.0)
    burst_vec = silence_vec.copy()
    burst_vec[3] = 0.0
    events = []
    for _ in range(10):
        events.extend(det.feed(burst_vec, 0.9, dt=1.0))
    events.extend(det.feed(silence_vec, 0.0, dt=2.0))
    events.extend(det.close())
    assert any(e.kind in ("burst", "snap", "thump", "tail") for e in events)


def test_steady_tones_finds_sine(tmp_path):
    sr = 16000
    x = synth.sine(440.0, sr, 2.0, amp=0.5)
    tones = steady_tones(sr, x)
    assert tones, "expected at least one stable tone"
    assert abs(tones[0].freq_hz - 440.0) < 30.0
    assert tones[0].band == "mid"


def test_analyze_file_roundtrip(tmp_path):
    sr = 16000
    x = synth.concatenate(
        synth.silence(sr, 3.0),
        synth.burst(0.4, sr, freq_hz=300.0, amp=0.9),
        synth.silence(sr, 2.0),
    )
    path = tmp_path / "sample.wav"
    synth.write_wav(path, sr, x)
    result = analyze.analyze_file(str(path))
    assert result["sr"] == sr
    assert result["duration"] == pytest.approx(5.4, abs=0.2)
    assert result["events"], "expected at least one detected event"


def test_gcc_phat_delay_and_azimuth():
    sr = 48000
    x = synth.white_noise(sr, 0.2, amp=0.5, seed=7)
    y = np.concatenate([np.zeros(48), x[:-48]])
    delay = gcc_phat_delay(x, y, sr)
    assert delay == pytest.approx(48 / sr, abs=2 / sr)

    az = estimate_azimuth(delay, 0.15, sr)
    assert -90.0 <= az <= 90.0
    dist = estimate_distance_ratio(-10.0, -20.0)
    assert dist == pytest.approx(10.0 ** (0.5))


def test_clip_bounds_azimuth():
    assert estimate_azimuth(0.5, 0.15, 48000) == pytest.approx(90.0)
    assert estimate_azimuth(-0.5, 0.15, 48000) == pytest.approx(-90.0)


def test_cli_detect(tmp_path):
    sr = 16000
    x = synth.concatenate(synth.silence(sr, 2.0), synth.burst(0.5, sr, amp=1.0), synth.silence(sr, 1.0))
    path = tmp_path / "cli.wav"
    synth.write_wav(path, sr, x)
    code = cli.main(["detect", str(path), "--z-thresh", "3.0"])
    assert code == 0


def test_zscore_scorer_preserves_legacy_behavior():
    bl = AdaptiveBaseline(2)
    sc = ZScoreScorer(bl)
    for _ in range(40):
        sc.update(np.array([10.0, 20.0]))
    assert sc.is_warm()
    assert sc.score(np.array([10.0, 20.0])) == pytest.approx(0.0, abs=1e-3)
    assert sc.score(np.array([60.0, 20.0])) > 4.0


def test_forest_scorer_flags_anomaly():
    pytest.importorskip("sklearn")
    sc = ForestScorer(2, history=60, refit_every=10, seed=3)
    normal = np.array([10.0, 20.0]) + np.random.default_rng(0).normal(0, 0.1, (200, 2))
    for v in normal:
        sc.update(v)
    assert sc.is_warm()
    s_in = sc.score(np.array([10.0, 20.0]))
    s_out = sc.score(np.array([80.0, 20.0]))
    assert s_in < 0.1
    assert s_out > s_in


def test_detector_with_forest_scorer_detects_burst(tmp_path):
    pytest.importorskip("sklearn")
    sr = 16000
    x = synth.concatenate(
        synth.silence(sr, 4.0),
        synth.burst(0.4, sr, freq_hz=300.0, amp=0.9),
        synth.silence(sr, 2.0),
    )
    path = tmp_path / "forest.wav"
    synth.write_wav(path, sr, x)
    scorer = ForestScorer(len(BAND_NAMES), history=100, refit_every=20, seed=5)
    result = analyze.analyze_file(str(path), z_thresh=0.15, scorer=scorer)
    assert result["events"], "forest scorer should catch the loud burst"


def test_cli_forest_detect(tmp_path):
    pytest.importorskip("sklearn")
    sr = 16000
    x = synth.concatenate(synth.silence(sr, 3.0), synth.burst(0.5, sr, amp=1.0), synth.silence(sr, 1.0))
    path = tmp_path / "cli_forest.wav"
    synth.write_wav(path, sr, x)
    code = cli.main(["detect", str(path), "--scorer", "forest", "--history", "100", "--refit", "20"])
    assert code == 0


def test_read_write_wav_roundtrip(tmp_path):
    sr = 8000
    x = synth.sine(440.0, sr, 0.5)
    path = tmp_path / "rt.wav"
    synth.write_wav(path, sr, x)
    sr2, data = read_wav(str(path))
    assert sr2 == sr
    assert data.size == x.size
    chunks = list(iter_wav_chunks(str(path), 0.1))
    assert len(chunks) > 1
    assert sum(c.size for _, c in chunks) == x.size


def test_feature_extractor_returns_full_feature_set():
    fe = FeatureExtractor(16000)
    x = synth.concatenate(synth.sine(440.0, 16000, 1.0), synth.white_noise(16000, 1.0, amp=0.3))
    spec = fe.compute(x)
    assert spec is not None
    assert spec["mfcc"].shape[0] == 13
    assert spec["mfcc"].shape[1] == spec["bands_db"].shape[1]
    assert spec["spectral_contrast"].shape[0] == 7
    assert spec["spectral_contrast"].shape[1] == spec["bands_db"].shape[1]
    assert spec["zcr"].ndim == 1
    assert spec["zcr"].shape[0] == spec["bands_db"].shape[1]
    assert spec["onset_strength"].ndim == 1
    assert spec["rms_frame_db"].ndim == 1
    assert spec["rms_frame_db"].shape[0] == spec["bands_db"].shape[1]
    assert np.all(np.isfinite(spec["mfcc"]))
    assert np.all(np.isfinite(spec["spectral_contrast"]))


def test_feature_summary_shape():
    fe = FeatureExtractor(16000)
    x = synth.sine(440.0, 16000, 1.0)
    summary = fe.summary(x)
    assert summary["duration"] == pytest.approx(1.0, abs=0.1)
    assert summary["frame_rate"] == pytest.approx(16000 / fe.hop)
    for name, s in summary["frames"].items():
        assert s["min"] <= s["mean"] <= s["max"]


def test_cli_features_summary(tmp_path):
    sr = 16000
    x = synth.concatenate(synth.sine(440.0, sr, 1.0), synth.white_noise(sr, 1.0, amp=0.3))
    path = tmp_path / "feat.wav"
    synth.write_wav(path, sr, x)
    code = cli.main(["features", str(path), "--summary"])
    assert code == 0


def test_cli_features_json(tmp_path):
    sr = 16000
    x = synth.sine(440.0, sr, 0.5)
    path = tmp_path / "feat2.wav"
    synth.write_wav(path, sr, x)
    out = tmp_path / "feat.json"
    code = cli.main(["features", str(path), "--json", str(out)])
    assert code == 0
    import json
    data = json.loads(out.read_text())
    assert data["meta"]["sr"] == sr
    assert len(data["feature"]["mfcc"]) == 13
    assert "summary" in data


def test_describe_build_payload(tmp_path):
    from infudio.describe import build_payload, _build_prompt
    sr = 16000
    x = synth.concatenate(
        synth.silence(sr, 1.0),
        synth.burst(0.4, sr, freq_hz=300.0, amp=1.0),
        synth.sine(440.0, sr, 1.0, amp=0.6),
    )
    path = tmp_path / "d.wav"
    synth.write_wav(path, sr, x)
    payload = build_payload(str(path), z_thresh=2.0)
    assert payload["meta"]["sr"] == sr
    assert "summary" in payload and len(payload["summary"]) >= 8
    assert payload["events"], "expected the burst to be captured as an event"
    prompt = _build_prompt(payload)
    assert "Detected events:" in prompt
    assert "Stable tones:" in prompt


def test_describe_requires_model_and_endpoint():
    from infudio.describe import _resolve_model
    with pytest.raises(RuntimeError):
        _resolve_model("nonexistent-model-xyz")


def test_cli_plot_renders_png(tmp_path):
    from PIL import Image
    sr = 16000
    x = synth.concatenate(synth.sine(440.0, sr, 1.0), synth.white_noise(sr, 1.0, amp=0.2))
    path = tmp_path / "plot.wav"
    synth.write_wav(path, sr, x)
    out = tmp_path / "plot.png"
    code = cli.main(["plot", str(path), "--output", str(out)])
    assert code == 0
    assert out.exists()
    im = Image.open(str(out))
    assert im.size[0] > 100 and im.size[1] > 100


def test_live_listener_process_chunk_detects_burst():
    from infudio.listen import LiveListener
    sr = 16000
    lst = LiveListener(sr=sr, chunk_seconds=1.0, z_thresh=2.0, min_boost_db=4.0)
    lines = []
    lst.process_chunk(sr, synth.silence(sr, 1.0), print_fn=lambda *a: lines.append(" ".join(map(str, a))))
    lines.clear()
    x = synth.concatenate(
        synth.silence(sr, 1.0),
        synth.burst(0.5, sr, freq_hz=300.0, amp=1.0),
        synth.silence(sr, 1.5),
    )
    lst.process_chunk(sr, x, print_fn=lambda *a: lines.append(" ".join(map(str, a))))
    assert any("EVENT" in l for l in lines), "expected a detected event from the streaming listener"


def test_cli_listen_parses():
    from infudio import cli as cli_mod
    p = cli_mod.build_parser()
    a = p.parse_args(["listen", "--seconds", "5", "--sr", "48000"])
    assert a.seconds == 5
    assert a.sr == 48000


def test_cli_env(tmp_path):
    sr = 16000
    x = synth.sine(440.0, sr, 2.0, amp=0.5)
    path = tmp_path / "env.wav"
    synth.write_wav(path, sr, x)
    code = cli.main(["env", str(path)])
    assert code == 0


def test_cli_locate(tmp_path):
    sr = 16000
    x = synth.white_noise(sr, 0.5, amp=0.5, seed=42)
    y = np.concatenate([np.zeros(10), x[:-10]])
    p1 = tmp_path / "loc1.wav"
    p2 = tmp_path / "loc2.wav"
    synth.write_wav(p1, sr, x)
    synth.write_wav(p2, sr, y)
    code = cli.main(["locate", str(p1), str(p2), "--sr", str(sr)])
    assert code == 0


def test_cli_synth_tone(tmp_path):
    out = tmp_path / "tone.wav"
    code = cli.main(["synth", str(out), "--kind", "tone", "--freq", "440", "--sr", "16000", "--duration", "1.0"])
    assert code == 0
    assert out.exists()
    sr2, data = read_wav(str(out))
    assert sr2 == 16000
    assert data.size == 16000


def test_cli_synth_noise(tmp_path):
    out = tmp_path / "noise.wav"
    code = cli.main(["synth", str(out), "--kind", "noise", "--sr", "16000", "--duration", "0.5"])
    assert code == 0
    assert out.exists()


def test_cli_synth_sweep(tmp_path):
    out = tmp_path / "sweep.wav"
    code = cli.main(["synth", str(out), "--kind", "sweep", "--f0", "200", "--f1", "4000", "--sr", "16000", "--duration", "1.0"])
    assert code == 0
    assert out.exists()


def test_direction_localizer():
    sr = 48000
    x = synth.white_noise(sr, 0.2, amp=0.5, seed=7)
    y = np.concatenate([np.zeros(24), x[:-24]])
    loc = DirectionLocalizer(sr, mic_spacing_m=0.15)
    result = loc.locate([x, y])
    assert result is not None
    assert "delay_s" in result
    assert "azimuth_deg" in result
    assert -90.0 <= result["azimuth_deg"] <= 90.0


def test_direction_localizer_with_ref_db():
    sr = 48000
    x = synth.white_noise(sr, 0.2, amp=0.5, seed=7)
    y = synth.white_noise(sr, 0.2, amp=0.5, seed=8)
    loc = DirectionLocalizer(sr)
    result = loc.locate([x, y], ref_db=-20.0)
    assert result is not None
    assert "distance_ratio_to_ref" in result


def test_direction_localizer_too_few_channels():
    sr = 48000
    x = synth.white_noise(sr, 0.1, amp=0.5, seed=0)
    loc = DirectionLocalizer(sr)
    result = loc.locate([x])
    assert result is None


def test_synth_sweep_log():
    sr = 16000
    x = synth.sweep(200.0, 4000.0, sr, 1.0, kind="log")
    assert x.size == sr
    assert np.all(np.isfinite(x))


def test_synth_sweep_linear():
    sr = 16000
    x = synth.sweep(200.0, 4000.0, sr, 1.0, kind="linear")
    assert x.size == sr
    assert np.all(np.isfinite(x))


def test_synth_sweep_same_freq():
    sr = 16000
    x = synth.sweep(440.0, 440.0, sr, 1.0, kind="log")
    assert x.size == sr
    assert np.all(np.isfinite(x))


def test_synth_sweep_negative_freq():
    with pytest.raises(ValueError, match="positive"):
        synth.sweep(-100.0, 4000.0, 16000, 1.0)


def test_synth_stereo_pair():
    sr = 16000
    left = synth.sine(440.0, sr, 1.0)
    right = synth.sine(880.0, sr, 1.0)
    stereo = synth.stereo_pair(left, right)
    assert stereo.shape == (sr, 2)
    assert np.all(np.isfinite(stereo))


def test_synth_stereo_pair_different_lengths():
    sr = 16000
    left = synth.sine(440.0, sr, 1.0)
    right = synth.sine(880.0, sr, 0.5)
    stereo = synth.stereo_pair(left, right)
    assert stereo.shape == (int(sr * 0.5), 2)


def test_anomaly_event_duration():
    from infudio.detect import AnomalyEvent
    e = AnomalyEvent(start=1.0, end=3.5, peak_loudness_db=0.0, baseline_db=0.0, loudness_boost_db=0.0)
    assert e.duration() == 2.5


def test_gcc_phat_delay_with_max_tau():
    sr = 48000
    x = synth.white_noise(sr, 0.2, amp=0.5, seed=7)
    y = np.concatenate([np.zeros(48), x[:-48]])
    delay = gcc_phat_delay(x, y, sr, max_tau=0.005)
    assert delay == pytest.approx(48 / sr, abs=2 / sr)


def test_gcc_phat_delay_short_signal():
    sr = 48000
    x = np.array([1.0, 0.5])
    y = np.array([0.5, 1.0])
    delay = gcc_phat_delay(x, y, sr)
    assert isinstance(delay, float)


def test_feature_extractor_empty_signal():
    fe = FeatureExtractor(16000)
    x = np.array([], dtype=np.float64)
    spec = fe.compute(x)
    assert spec is None


def test_feature_summary_empty_signal():
    fe = FeatureExtractor(16000)
    x = np.array([], dtype=np.float64)
    summary = fe.summary(x)
    assert summary is None


def test_analyze_signal_empty():
    from infudio.analyze import analyze_signal
    sr = 16000
    x = np.array([], dtype=np.float64)
    result = analyze_signal(sr, x)
    assert result["events"] == []
    assert result["tones"] == []
    assert result["sr"] == sr


def test_analyze_file_empty(tmp_path):
    sr = 16000
    x = synth.silence(sr, 0.0)
    path = tmp_path / "empty.wav"
    synth.write_wav(path, sr, x)
    result = analyze.analyze_file(str(path))
    assert result["sr"] == sr


def test_read_wav_unsupported_dtype(tmp_path):
    path = tmp_path / "bad.wav"
    with open(path, "wb") as f:
        f.write(b"RIFF\x00\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00"
                b"\x00\x00\x00\x00\x80>\x00\x00\x00\x00\x00\x00data\x00\x00\x00\x00")
    with pytest.raises((ValueError, Exception)):
        read_wav(str(path))


def test_steady_tones_no_peaks():
    sr = 16000
    x = synth.white_noise(sr, 1.0, amp=0.001, seed=0)
    tones = steady_tones(sr, x, min_prominence_db=60.0)
    assert tones == []


def test_iter_live_chunks_invalid_device_raises_friendly_error():
    pytest.importorskip("sounddevice")
    from infudio.audio_io import iter_live_chunks
    with pytest.raises(RuntimeError, match="could not open audio input device"):
        list(iter_live_chunks(seconds=0.1, chunk_seconds=0.1, sr=48000, device=999999))


def test_mad_scorer_flags_anomaly():
    sc = MADScorer(2, window=60)
    rng = np.random.default_rng(0)
    normal = 10.0 + rng.normal(0, 0.1, (100, 2))
    for v in normal:
        sc.update(v)
    assert sc.is_warm()
    s_in = sc.score(np.array([10.0, 10.0]))
    s_out = sc.score(np.array([80.0, 10.0]))
    assert s_in < 5.0
    assert s_out > s_in
    assert s_out > 10.0


def test_rolling_z_scorer_flags_anomaly():
    sc = RollingZScorer(2, window=60)
    rng = np.random.default_rng(0)
    normal = 10.0 + rng.normal(0, 0.1, (100, 2))
    for v in normal:
        sc.update(v)
    assert sc.is_warm()
    s_in = sc.score(np.array([10.0, 10.0]))
    s_out = sc.score(np.array([80.0, 10.0]))
    assert s_in < 5.0
    assert s_out > s_in
    assert s_out > 10.0


def test_lof_scorer_flags_anomaly():
    pytest.importorskip("sklearn")
    sc = LOFScorer(2, history=60, refit_every=10, seed=3)
    rng = np.random.default_rng(0)
    normal = 10.0 + rng.normal(0, 0.1, (200, 2))
    for v in normal:
        sc.update(v)
    assert sc.is_warm()
    s_in = sc.score(np.array([10.0, 10.0]))
    s_out = sc.score(np.array([80.0, 10.0]))
    assert s_out > s_in


def test_build_scorer_unknown_name():
    with pytest.raises(ValueError, match="unknown scorer"):
        build_scorer("bogus", 2, None)


def test_build_scorer_all_names():
    class Args:
        window = 64
        history = 60
        refit = 10
        seed = 0
    for name in ("z", "mad", "rolling"):
        sc = build_scorer(name, 2, Args())
        assert sc is not None
        assert sc.baseline is not None
    if pytest.importorskip("sklearn"):
        for name in ("forest", "lof"):
            sc = build_scorer(name, 2, Args())
            assert sc is not None


def test_cli_detect_mad_scorer(tmp_path):
    sr = 16000
    x = synth.concatenate(synth.silence(sr, 2.0), synth.burst(0.5, sr, amp=1.0), synth.silence(sr, 1.0))
    path = tmp_path / "mad_cli.wav"
    synth.write_wav(path, sr, x)
    code = cli.main(["detect", str(path), "--scorer", "mad", "--window", "60", "--z-thresh", "8.0"])
    assert code == 0


def test_cli_detect_rolling_scorer(tmp_path):
    sr = 16000
    x = synth.concatenate(synth.silence(sr, 2.0), synth.burst(0.5, sr, amp=1.0), synth.silence(sr, 1.0))
    path = tmp_path / "rolling_cli.wav"
    synth.write_wav(path, sr, x)
    code = cli.main(["detect", str(path), "--scorer", "rolling", "--window", "60", "--z-thresh", "8.0"])
    assert code == 0


def test_cli_detect_lof_scorer(tmp_path):
    pytest.importorskip("sklearn")
    sr = 16000
    x = synth.concatenate(synth.silence(sr, 4.0), synth.burst(0.4, sr, amp=1.0), synth.silence(sr, 2.0))
    path = tmp_path / "lof_cli.wav"
    synth.write_wav(path, sr, x)
    code = cli.main(["detect", str(path), "--scorer", "lof", "--history", "100", "--refit", "20"])
    assert code == 0


def test_describe_live_builds_prompt_and_generates(monkeypatch):
    import infudio.describe as d
    calls = {}
    def fake(prompt, model, endpoint, stream=False):
        calls["prompt"] = prompt
        return "described"
    monkeypatch.setattr(d, "_ollama_generate", fake)
    monkeypatch.setattr(d, "_resolve_model", lambda m, endpoint=d.DEFAULT_ENDPOINT: ("gemma3:4b", {"gemma3:4b"}))
    sr = 16000
    x = synth.concatenate(synth.silence(sr, 1.0), synth.burst(0.4, sr, amp=1.0), synth.silence(sr, 0.6))
    out = d.describe_live(x, sr, model="gemma3:4b", source="live stream")
    assert out == "described"
    assert "live stream" in calls["prompt"]
    assert "EVENT" in calls["prompt"] or "Detected events" in calls["prompt"]


def test_listen_process_chunk_emit_json():
    from infudio.listen import LiveListener
    listener = LiveListener(sr=16000, chunk_seconds=1.0, z_thresh=6.0, min_gap=0.05, min_boost_db=6.0)
    msgs = []
    sr = 16000
    x = synth.concatenate(
        synth.silence(sr, 0.5),
        synth.burst(0.3, sr, amp=1.0),
        synth.silence(sr, 0.4),
    )
    listener.process_chunk(sr, x, emit_json=msgs.append)
    assert isinstance(msgs, list)
    if msgs:
        for m in msgs:
            assert "type" in m
            assert m["type"] in ("event", "level")


def test_listen_json_emit_has_event_dict_fields():
    from infudio.listen import LiveListener, _event_to_dict
    from infudio.detect import AnomalyEvent
    e = AnomalyEvent(kind="clap", start=0.2, end=0.6,
                     dominant_bands=[("high", 5.0)], peak_loudness_db=-6.0,
                     baseline_db=-15.0, loudness_boost_db=9.0)
    d = _event_to_dict(e, 1.0)
    assert d["type"] == "event"
    assert d["kind"] == "clap"
    assert d["dominant_bands"][0]["name"] == "high"


def test_uint8_wav_read(tmp_path):
    from scipy.io import wavfile
    from infudio.audio_io import read_wav, read_wav_channels
    sr = 8000
    # Values around 128 (center) with min 0 and max 255
    raw = np.array([128, 0, 255, 64, 192], dtype=np.uint8)
    p = tmp_path / "uint8_test.wav"
    wavfile.write(str(p), sr, raw)
    read_sr, data = read_wav(str(p))
    assert read_sr == sr
    assert data.dtype == np.float64
    assert np.isclose(data[0], 0.0)
    assert data.min() >= -1.0
    assert data.max() <= 1.0

    read_sr_ch, chs = read_wav_channels(str(p))
    assert len(chs) == 1
    assert np.allclose(chs[0], data)


def test_cli_locate_single_stereo_file(tmp_path):
    from scipy.io import wavfile
    sr = 16000
    t = np.linspace(0, 1.0, sr, endpoint=False)
    ch1 = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    ch2 = np.roll(ch1, 2)
    stereo = np.column_stack([ch1, ch2])
    p = tmp_path / "stereo.wav"
    wavfile.write(str(p), sr, stereo)
    code = cli.main(["locate", str(p)])
    assert code == 0


def test_cli_exit_code_on_error():
    # Negative spacing should return exit code 1
    code = cli.main(["locate", "file1.wav", "file2.wav", "--spacing", "-0.1"])
    assert code == 1


def test_all_spectrum_stats_matches_spectrum_stats():
    from infudio.features import FeatureExtractor
    fe = FeatureExtractor(16000)
    # 2048 samples sine wave
    t = np.linspace(0, 1.0, 16000, endpoint=False)
    x = 0.5 * np.sin(2 * np.pi * 440 * t) + 0.2 * np.sin(2 * np.pi * 1200 * t)
    _, _, mag = fe.stft(x)
    vectorized = fe.all_spectrum_stats(mag)
    for i in range(min(5, mag.shape[1])):
        single = fe.spectrum_stats(mag, i)
        assert np.isclose(vectorized["centroid"][i], single["centroid"], atol=1e-5)
        assert np.isclose(vectorized["spread"][i], single["spread"], atol=1e-5)
        assert np.isclose(vectorized["rolloff"][i], single["rolloff"], atol=1e-5)
        assert np.isclose(vectorized["flatness"][i], single["flatness"], atol=1e-5)
        assert np.isclose(vectorized["flux"][i], single["flux"], atol=1e-5)


def test_live_listener_carry_over_continuous():
    from infudio.listen import LiveListener
    listener = LiveListener(sr=16000, chunk_seconds=0.1)
    x1 = np.ones(1500, dtype=np.float64) * 0.1
    x2 = np.ones(1500, dtype=np.float64) * 0.1
    # First chunk is < n_fft (2048), so it gets buffered in carry
    cnt1 = listener.process_chunk(16000, x1)
    assert cnt1 == 0
    assert listener._carry.size == 1500
    # Second chunk completes the window (3000 >= 2048) and processes frames
    cnt2 = listener.process_chunk(16000, x2)
    assert listener._carry.size < 3000


def test_mahalanobis_scorer():
    from infudio.scorers import MahalanobisScorer
    sc = MahalanobisScorer(ndim=4, warmup=10)
    assert not sc.is_warm()
    # Feed regular points
    for _ in range(20):
        sc.update(np.array([1.0, 2.0, 3.0, 4.0]))
    assert sc.is_warm()
    normal_score = sc.score(np.array([1.0, 2.0, 3.0, 4.0]))
    anomaly_score = sc.score(np.array([10.0, 20.0, 30.0, 40.0]))
    assert anomaly_score > normal_score * 2.0


def test_baseline_save_and_load(tmp_path):
    from infudio.baseline import AdaptiveBaseline
    bl = AdaptiveBaseline(ndim=3, alpha=0.05, warmup=10)
    for i in range(15):
        bl.update(np.array([float(i), float(i * 2), float(i * 3)]))
    p = tmp_path / "baseline.json"
    bl.save(str(p))
    loaded = AdaptiveBaseline.load(str(p))
    assert loaded.ndim == bl.ndim
    assert loaded.count == bl.count
    assert np.allclose(loaded.mean, bl.mean)
    assert np.allclose(loaded.m2, bl.m2)


def test_find_harmonic_series():
    from infudio.environment import Tone, find_harmonic_series
    tones = [
        Tone(freq_hz=60.0, level_db=-10.0, stability=0.99, band="bass"),
        Tone(freq_hz=120.2, level_db=-15.0, stability=0.98, band="low_mid"),
        Tone(freq_hz=179.8, level_db=-20.0, stability=0.95, band="mid"),
        Tone(freq_hz=440.0, level_db=-12.0, stability=0.99, band="mid"),
    ]
    series = find_harmonic_series(tones)
    assert len(series) == 1
    assert series[0].f0_hz == 60.0
    assert len(series[0].harmonics) == 2
    assert np.isclose(series[0].harmonics[0], 120.2)
    assert np.isclose(series[0].harmonics[1], 179.8)


def test_rich_event_kind_classification():
    from infudio.detect import EventDetector
    det = EventDetector(band_names=("sub", "bass", "mid", "presence", "air"), frame_rate=10.0)
    # click: short duration (<0.06s) in presence/air
    assert det._kind([("presence", 5.0)], duration=0.03, novelty=0.8) == "click"
    # snap: regular duration in presence/air
    assert det._kind([("presence", 5.0)], duration=0.15, novelty=0.8) == "snap"
    # rumble: long duration in sub
    assert det._kind([("sub", 5.0)], duration=1.2, novelty=0.1) == "rumble"
    # thump: short duration in sub
    assert det._kind([("sub", 5.0)], duration=0.2, novelty=0.5) == "thump"
    # whistle: tonal in mid with low flux
    assert det._kind([("mid", 5.0)], duration=0.5, novelty=0.05) == "whistle"


def test_terminal_spectrogram_view(tmp_path):
    from infudio.terminal_view import render_spectrogram
    sr = 16000
    t = np.linspace(0, 0.5, int(0.5 * sr), endpoint=False)
    x = 0.5 * np.sin(2 * np.pi * 440 * t)
    p = tmp_path / "test_spec.wav"
    synth.write_wav(p, sr, x)
    view_str = render_spectrogram(str(p), width=40, height=10)
    assert "=== Spectrogram:" in view_str
    assert "=== Frequency Band Energy ===" in view_str


def test_cli_detect_mahalanobis_and_baseline_save_load(tmp_path):
    sr = 16000
    x = synth.concatenate(synth.silence(sr, 2.0), synth.burst(0.5, sr, amp=1.0), synth.silence(sr, 1.0))
    audio_p = tmp_path / "signal.wav"
    base_p = tmp_path / "learned_baseline.json"
    synth.write_wav(audio_p, sr, x)

    # Detect with mahalanobis and save baseline
    code1 = cli.main(["detect", str(audio_p), "--scorer", "mahalanobis", "--save-baseline", str(base_p)])
    assert code1 == 0
    assert base_p.exists()

    # Detect loading baseline
    code2 = cli.main(["detect", str(audio_p), "--load-baseline", str(base_p)])
    assert code2 == 0


def test_cli_view_command(tmp_path):
    sr = 16000
    x = synth.sine(440, sr, 0.5)
    p = tmp_path / "test_view.wav"
    synth.write_wav(p, sr, x)
    code = cli.main(["view", str(p), "--width", "40", "--height", "8"])
    assert code == 0


def test_read_audio_wav_and_missing_format(tmp_path):
    from infudio.audio_io import read_audio, read_audio_channels
    sr = 16000
    x = synth.sine(440, sr, 0.5)
    p = tmp_path / "test_audio.wav"
    synth.write_wav(p, sr, x)

    read_sr, data = read_audio(str(p))
    assert read_sr == sr
    assert len(data) == len(x)

    read_sr_ch, chs = read_audio_channels(str(p))
    assert read_sr_ch == sr
    assert len(chs) == 1

    # Non-existent soundfile format without soundfile installed
    fake_mp3 = tmp_path / "test.mp3"
    fake_mp3.write_bytes(b"dummy")
    with pytest.raises(RuntimeError, match="requires soundfile"):
        read_audio(str(fake_mp3))


def test_compute_delta_and_delta2():
    from infudio.features import compute_delta, FeatureExtractor
    mat = np.array([
        [1.0, 2.0, 3.0, 4.0, 5.0],
        [5.0, 4.0, 3.0, 2.0, 1.0],
    ])
    d = compute_delta(mat, width=3)
    assert d.shape == mat.shape
    # mat[0] is increasing (+1), mat[1] is decreasing (-1)
    assert np.all(d[0, 1:-1] > 0)
    assert np.all(d[1, 1:-1] < 0)

    fe = FeatureExtractor(16000)
    d2 = fe.delta2(mat, width=3)
    assert d2.shape == mat.shape


def test_audio_analyzer_facade(tmp_path):
    from infudio import AudioAnalyzer
    sr = 16000
    x = synth.concatenate(synth.silence(sr, 1.0), synth.burst(0.4, sr, amp=1.0), synth.silence(sr, 0.5))
    p = tmp_path / "facade_test.wav"
    synth.write_wav(p, sr, x)

    # File path analysis
    analyzer = AudioAnalyzer(scorer="mahalanobis")
    res1 = analyzer.analyze(str(p))
    assert "events" in res1
    assert "tones" in res1
    assert "scorer" in res1

    # In-memory array analysis
    res2 = analyzer.analyze(x, sr=sr)
    assert "events" in res2
    assert res2["sr"] == sr


# ---------------------------------------------------------------------------
# Server tests
# ---------------------------------------------------------------------------

import io as _io
import json as _json
import socket as _socket
import time as _time
import urllib.request as _urllib


def _free_port() -> int:
    """Find a free TCP port on localhost."""
    with _socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_server_health():
    """GET /api/health should return {status: ok}."""
    from infudio.server import InfudioServer
    port = _free_port()
    srv = InfudioServer(port=port).start(daemon=True)
    _time.sleep(0.15)
    try:
        with _urllib.urlopen(f"http://127.0.0.1:{port}/api/health") as r:
            data = _json.loads(r.read())
        assert data["status"] == "ok"
        assert "version" in data
    finally:
        srv.stop()


def test_server_presets():
    """GET /api/presets should return a list of preset objects."""
    from infudio.server import InfudioServer
    port = _free_port()
    srv = InfudioServer(port=port).start(daemon=True)
    _time.sleep(0.15)
    try:
        with _urllib.urlopen(f"http://127.0.0.1:{port}/api/presets") as r:
            data = _json.loads(r.read())
        assert isinstance(data, list)
        assert len(data) >= 1
        assert "id" in data[0] and "desc" in data[0]
    finally:
        srv.stop()


def test_server_sample_tone():
    """GET /api/sample/tone should return audio/wav bytes."""
    from infudio.server import InfudioServer
    port = _free_port()
    srv = InfudioServer(port=port).start(daemon=True)
    _time.sleep(0.15)
    try:
        with _urllib.urlopen(f"http://127.0.0.1:{port}/api/sample/tone") as r:
            ct = r.headers.get("Content-Type", "")
            body = r.read()
        assert "audio" in ct
        assert len(body) > 100  # non-empty WAV
    finally:
        srv.stop()


def test_server_analyze():
    """POST /api/analyze with a small WAV should return events, tones, waveform."""
    from infudio.server import InfudioServer
    from scipy.io import wavfile
    port = _free_port()
    srv = InfudioServer(port=port).start(daemon=True)
    _time.sleep(0.15)
    try:
        # Build a small test WAV in memory
        sr = 16000
        x = synth.concatenate(
            synth.silence(sr, 0.5),
            synth.burst(0.1, sr, amp=0.9),
            synth.silence(sr, 0.5),
        )
        buf = _io.BytesIO()
        wavfile.write(buf, sr, (x * 32000).astype(np.int16))
        wav_bytes = buf.getvalue()

        # Build minimal multipart body manually
        boundary = "testboundary1234"
        body = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="audio"; filename="test.wav"\r\n'
            f"Content-Type: audio/wav\r\n\r\n"
        ).encode() + wav_bytes + f"\r\n--{boundary}--\r\n".encode()

        req = _urllib.Request(
            f"http://127.0.0.1:{port}/api/analyze",
            data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            method="POST",
        )
        with _urllib.urlopen(req) as r:
            payload = _json.loads(r.read())

        assert "events" in payload
        assert "tones" in payload
        assert "waveform" in payload
        assert "sha256" in payload
        assert len(payload["sha256"]) == 64
        assert "file_size" in payload
        assert payload["file_size"] > 0
        assert payload["sr"] == sr
        assert len(payload["waveform"]) > 0
    finally:
        srv.stop()


def test_server_describe():
    """POST /api/describe should return a non-empty summary string."""
    from infudio.server import InfudioServer
    port = _free_port()
    srv = InfudioServer(port=port).start(daemon=True)
    _time.sleep(0.15)
    try:
        payload = {
            "duration": 3.0,
            "events": [{"start": 0.5, "end": 0.6, "kind": "click", "loudness_boost_db": 14.0}],
            "tones": [],
            "harmonics": [],
            "has_doa": False,
            "azimuth_deg": None,
        }
        data = _json.dumps(payload).encode()
        req = _urllib.Request(
            f"http://127.0.0.1:{port}/api/describe",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with _urllib.urlopen(req) as r:
            result = _json.loads(r.read())
        assert "summary" in result
        assert len(result["summary"]) > 10
    finally:
        srv.stop()


def test_cli_serve_help():
    """``infudio serve --help`` should exit cleanly without launching the server."""
    with pytest.raises(SystemExit) as exc:
        cli.main(["serve", "--help"])
    assert exc.value.code == 0


def test_cli_triage(tmp_path):
    """``infudio triage`` should run end-to-end and support --json and --export."""
    from scipy.io import wavfile
    wav_path = tmp_path / "evidence.wav"
    sr = 16000
    x = np.sin(2 * np.pi * 440.0 * np.linspace(0, 1.0, sr, endpoint=False))
    # Add a burst
    x[sr // 2: sr // 2 + 500] += 2.0
    wavfile.write(str(wav_path), sr, (x / 3.0 * 32000).astype(np.int16))

    # Standard triage
    ret = cli.main(["triage", str(wav_path)])
    assert ret == 0

    # JSON output
    ret_json = cli.main(["triage", str(wav_path), "--json"])
    assert ret_json == 0

    # Export markdown dossier
    export_path = tmp_path / "dossier.md"
    ret_exp = cli.main(["triage", str(wav_path), "--export", str(export_path)])
    assert ret_exp == 0
    assert export_path.exists()
    content = export_path.read_text(encoding="utf-8")
    assert "INFUDIO EVIDENCE REPORT" in content
    assert "SHA-256" in content


def test_forensics_audit_clean_and_clipped():
    """audit_signal should detect clipping and return a valid report."""
    from infudio.forensics import audit_signal
    sr = 16000
    # Clean sine wave
    clean = np.sin(2 * np.pi * 440.0 * np.linspace(0, 1.0, sr, endpoint=False)) * 0.5
    rep_clean = audit_signal(sr, clean)
    assert rep_clean.integrity_score >= 85
    assert rep_clean.clipping_count == 0

    # Intentionally clipped signal
    clipped = clean.copy()
    clipped[sr // 4: sr // 4 + 200] = 1.0
    rep_clipped = audit_signal(sr, clipped)
    assert rep_clipped.clipping_count >= 200
    assert rep_clipped.clipping_ratio > 0.0


def test_vad_detection():
    """detect_voice_activity should detect harmonic formant presence."""
    from infudio.vad import detect_voice_activity
    sr = 16000
    # Synthesize speech-like harmonic formants (e.g. 500 Hz fundamental + harmonics)
    t = np.linspace(0, 1.0, sr, endpoint=False)
    speech = (
        0.5 * np.sin(2 * np.pi * 500 * t)
        + 0.3 * np.sin(2 * np.pi * 1000 * t)
        + 0.2 * np.sin(2 * np.pi * 1500 * t)
    )
    # Add quiet noise baseline
    silence = np.random.randn(sr) * 0.001
    x = np.concatenate([silence, speech, silence])
    res = detect_voice_activity(sr, x)
    assert res.total_speech_seconds > 0.2
    assert len(res.segments) >= 1


def test_compare_signals():
    """compare_signals should calculate RMS delta and correlation."""
    from infudio.compare import compare_signals
    sr = 16000
    t = np.linspace(0, 2.0, 2 * sr, endpoint=False)
    x1 = np.sin(2 * np.pi * 440 * t) * 0.4
    x2 = np.sin(2 * np.pi * 440 * t) * 0.8  # +6 dB louder
    res = compare_signals(sr, x1, sr, x2)
    assert res.similarity_index >= 60
    assert res.rms_delta_db > 4.0  # Louder by ~6 dB
    assert len(res.shared_tones) >= 1


def test_cli_audit_vad_compare(tmp_path):
    """CLI commands audit, vad, compare should exit cleanly with --json."""
    from scipy.io import wavfile
    p1 = tmp_path / "audio1.wav"
    p2 = tmp_path / "audio2.wav"
    sr = 16000
    t = np.linspace(0, 1.0, sr, endpoint=False)
    x1 = (np.sin(2 * np.pi * 440 * t) * 0.5 * 32000).astype(np.int16)
    x2 = (np.sin(2 * np.pi * 880 * t) * 0.5 * 32000).astype(np.int16)
    wavfile.write(str(p1), sr, x1)
    wavfile.write(str(p2), sr, x2)

    assert cli.main(["audit", str(p1), "--json"]) == 0
    assert cli.main(["vad", str(p1), "--json"]) == 0
    assert cli.main(["compare", str(p1), str(p2), "--json"]) == 0


def test_enhance_filters():
    """Enhancement filters should properly attenuate unwanted frequencies."""
    from infudio.enhance import (
        bandpass_filter,
        highpass_filter,
        lowpass_filter,
        notch_hum_filter,
        enhance_audio,
    )
    sr = 16000
    t = np.linspace(0, 1.0, sr, endpoint=False)

    # Low rumble (40 Hz) + voice tone (1000 Hz) + hiss (7000 Hz)
    sig = (
        0.5 * np.sin(2 * np.pi * 40 * t)
        + 0.5 * np.sin(2 * np.pi * 1000 * t)
        + 0.5 * np.sin(2 * np.pi * 7000 * t)
    )

    hp = highpass_filter(sig, sr, cutoff_hz=80.0)
    assert hp.shape == sig.shape
    # Low frequency 40Hz energy should be attenuated significantly
    assert np.std(hp) < np.std(sig)

    lp = lowpass_filter(sig, sr, cutoff_hz=4000.0)
    assert lp.shape == sig.shape
    assert np.std(lp) < np.std(sig)

    bp = bandpass_filter(sig, sr, low_hz=300.0, high_hz=3400.0)
    assert bp.shape == sig.shape

    # 50 Hz notch filter
    hum = np.sin(2 * np.pi * 50 * t) * 0.8
    notched = notch_hum_filter(hum, sr, base_freq_hz=50.0)
    assert np.max(np.abs(notched[sr // 4 : 3 * sr // 4])) < 0.2

    # Presets
    enhanced_speech = enhance_audio(sig, sr, preset="speech", denoise_db=6.0)
    assert enhanced_speech.shape == sig.shape
    assert np.max(np.abs(enhanced_speech)) <= 1.0


def test_enhance_file(tmp_path):
    """enhance_file should process an audio file and save filtered WAV."""
    from infudio.enhance import enhance_file
    from scipy.io import wavfile
    p_in = tmp_path / "noisy.wav"
    p_out = tmp_path / "enhanced.wav"
    sr = 16000
    t = np.linspace(0, 1.0, sr, endpoint=False)
    x = (np.sin(2 * np.pi * 500 * t) * 0.5 * 32000).astype(np.int16)
    wavfile.write(str(p_in), sr, x)

    res = enhance_file(str(p_in), str(p_out), preset="speech")
    assert os.path.exists(str(p_out))
    assert res["sample_rate"] == 16000
    assert res["peak_after"] > 0.0


def test_batch_triage(tmp_path):
    """batch_triage_directory should analyze folder and export master dossier."""
    from infudio.batch import batch_triage_directory, export_batch_dossier_markdown
    from scipy.io import wavfile
    sr = 16000
    t = np.linspace(0, 1.0, sr, endpoint=False)
    # File 1: clean tone
    f1 = (np.sin(2 * np.pi * 440 * t) * 0.3 * 32000).astype(np.int16)
    wavfile.write(str(tmp_path / "f1.wav"), sr, f1)
    # File 2: louder with anomaly burst
    f2 = np.zeros(sr, dtype=np.int16)
    f2[sr // 2 : sr // 2 + 500] = 30000
    wavfile.write(str(tmp_path / "f2.wav"), sr, f2)

    report = batch_triage_directory(str(tmp_path))
    assert report.total_files_scanned == 2
    assert report.total_duration_s >= 2.0

    dossier_path = tmp_path / "master_dossier.md"
    export_batch_dossier_markdown(report, str(dossier_path))
    assert os.path.exists(str(dossier_path))
    with open(str(dossier_path), "r", encoding="utf-8") as f:
        content = f.read()
    assert "Master Surveillance Batch Triage Dossier" in content


def test_cli_enhance_and_batch(tmp_path):
    """CLI enhance and batch should execute cleanly."""
    from scipy.io import wavfile
    sr = 16000
    t = np.linspace(0, 1.0, sr, endpoint=False)
    x = (np.sin(2 * np.pi * 440 * t) * 0.5 * 32000).astype(np.int16)
    in_wav = tmp_path / "sample.wav"
    out_wav = tmp_path / "out.wav"
    wavfile.write(str(in_wav), sr, x)

    assert cli.main(["enhance", str(in_wav), str(out_wav), "--preset", "speech"]) == 0
    assert os.path.exists(str(out_wav))

    dossier_md = tmp_path / "batch_dossier.md"
    assert cli.main(["batch", str(tmp_path), "--export", str(dossier_md)]) == 0
    assert os.path.exists(str(dossier_md))
    assert cli.main(["batch", str(tmp_path), "--json"]) == 0


def test_sound_classifier_features():
    """Acoustic feature extraction should discern metallic latch from low thump."""
    from infudio.classify import extract_event_acoustics, classify_event_sound
    sr = 16000
    t = np.linspace(0, 0.2, int(sr * 0.2), endpoint=False)

    # Metallic latch click: 2000 Hz fast decay
    latch_sig = 0.8 * np.sin(2 * np.pi * 2000 * t) * np.exp(-t * 30.0)
    f_latch = extract_event_acoustics(sr, latch_sig)
    assert f_latch["centroid_hz"] > 1000.0
    cands_latch = classify_event_sound(sr, latch_sig)
    assert len(cands_latch) >= 1
    assert any("Door Latch" in c.label or "Metallic" in c.label for c in cands_latch)

    # Low thump: 80 Hz impact
    thump_sig = 0.8 * np.sin(2 * np.pi * 80 * t) * np.exp(-t * 15.0)
    f_thump = extract_event_acoustics(sr, thump_sig)
    assert f_thump["low_ratio"] > 0.40
    cands_thump = classify_event_sound(sr, thump_sig)
    assert any("Door Slam" in c.label or "Thump" in c.label or "Movement" in c.label for c in cands_thump)


def test_classify_file_events(tmp_path):
    """classify_file_events should annotate detected anomalies with sound candidates."""
    from infudio.classify import classify_file_events
    from scipy.io import wavfile
    sr = 16000
    t = np.linspace(0, 2.0, 2 * sr, endpoint=False)
    # Background tone + sudden 2kHz burst
    x = np.sin(2 * np.pi * 440 * t) * 0.05
    x[sr : sr + int(sr * 0.3)] += 0.8 * np.sin(2 * np.pi * 2000 * np.linspace(0, 0.3, int(sr * 0.3)))
    x_16 = (x * 32000).astype(np.int16)
    p = tmp_path / "test_classify.wav"
    wavfile.write(str(p), sr, x_16)

    classified = classify_file_events(str(p), z_thresh=2.5, min_boost_db=3.0)
    assert len(classified) >= 1
    ev = classified[0]
    assert ev.duration_s > 0
    assert len(ev.candidates) >= 1
    assert ev.primary_interpretation != ""


def test_scenario_builder_deterministic(tmp_path):
    """Scenario builder should reconstruct actions and hypotheses deterministically."""
    from infudio.scenario import build_scenario_from_file, export_scenario_markdown
    from scipy.io import wavfile
    sr = 16000
    t = np.linspace(0, 3.0, 3 * sr, endpoint=False)
    # Background 50Hz hum + dialogue formant + door snap
    x = 0.03 * np.sin(2 * np.pi * 50 * t)
    # Speech formant at 0.5s to 1.5s
    x[int(0.5 * sr) : int(1.5 * sr)] += 0.2 * np.sin(2 * np.pi * 500 * np.linspace(0, 1.0, sr))
    # Snap at 2.0s
    x[int(2.0 * sr) : int(2.1 * sr)] += 0.7 * np.sin(2 * np.pi * 1800 * np.linspace(0, 0.1, int(0.1 * sr)))

    x_16 = (x * 32000).astype(np.int16)
    p = tmp_path / "test_scenario.wav"
    wavfile.write(str(p), sr, x_16)

    dossier = build_scenario_from_file(str(p), use_ollama=False)
    assert dossier.file_name == "test_scenario.wav"
    assert dossier.engine_used == "deterministic_rule_engine"
    assert len(dossier.chronological_ledger) >= 1
    assert dossier.primary_hypothesis != ""
    assert len(dossier.investigative_leads) >= 1

    out_md = tmp_path / "scenario_report.md"
    export_scenario_markdown(dossier, str(out_md))
    assert os.path.exists(str(out_md))
    with open(str(out_md), "r", encoding="utf-8") as f:
        content = f.read()
    assert "FORENSIC INCIDENT SCENARIO DOSSIER" in content


def test_cli_classify_and_scenario(tmp_path):
    """CLI classify and scenario subcommands should execute and output valid JSON."""
    from scipy.io import wavfile
    sr = 16000
    t = np.linspace(0, 1.5, int(sr * 1.5), endpoint=False)
    x = (np.sin(2 * np.pi * 440 * t) * 0.3 * 32000).astype(np.int16)
    p = tmp_path / "sample_scen.wav"
    wavfile.write(str(p), sr, x)

    assert cli.main(["classify", str(p), "--json"]) == 0
    scen_md = tmp_path / "scen.md"
    assert cli.main(["scenario", str(p), "--deterministic", "--export", str(scen_md)]) == 0
    assert os.path.exists(str(scen_md))
    assert cli.main(["scenario", str(p), "--deterministic", "--json"]) == 0


def test_server_endpoints_and_compare(tmp_path):
    """Test InfudioServer HTTP endpoints including /api/health, /api/presets, and /api/scenario."""
    import urllib.request
    import json
    from infudio.server import InfudioServer

    server = InfudioServer(port=8799).start(daemon=True)
    try:
        # Test health
        with urllib.request.urlopen("http://127.0.0.1:8799/api/health") as resp:
            data = json.loads(resp.read().decode())
            assert data["status"] == "ok"

        # Test presets
        with urllib.request.urlopen("http://127.0.0.1:8799/api/presets") as resp:
            data = json.loads(resp.read().decode())
            assert isinstance(data, list)
            assert len(data) >= 1

        # Test scenario POST endpoint
        scenario_payload = {
            "filename": "test_evidence.wav",
            "duration": 5.0,
            "sr": 16000,
            "events": [],
            "vad": {"total_speech_seconds": 0.0, "speech_ratio": 0.0, "segments": []},
            "audit": {"integrity_score": 100.0, "verdict": "VERIFIED"},
            "use_ollama": False,
        }
        req = urllib.request.Request(
            "http://127.0.0.1:8799/api/scenario",
            data=json.dumps(scenario_payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            scen_res = json.loads(resp.read().decode())
            assert scen_res["file_name"] == "test_evidence.wav"
        assert "primary_hypothesis" in scen_res
        assert scen_res["engine_used"] == "deterministic_rule_engine"
    finally:
        server.stop()


def test_video_audio_extraction_ffmpeg(tmp_path):
    """Test extracting audio from an MP4 video container using FFmpeg."""
    import shutil
    import subprocess
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not found on PATH")
    from infudio.audio_io import read_audio, read_wav
    from infudio import synth

    sr = 16000
    x = synth.sine(440, sr, 1.0)
    wav_path = tmp_path / "tone.wav"
    synth.write_wav(wav_path, sr, x)

    mp4_path = tmp_path / "video_sample.mp4"
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "lavfi", "-i", "color=c=black:s=160x120:d=1",
        "-i", str(wav_path),
        "-c:v", "libx264", "-c:a", "aac",
        "-shortest", str(mp4_path)
    ]
    res = subprocess.run(cmd)
    if res.returncode != 0:
        pytest.skip("ffmpeg could not generate test MP4")

    read_sr, data = read_audio(str(mp4_path))
    assert read_sr > 0
    assert len(data) > 0

    read_sr2, data2 = read_wav(str(mp4_path))
    assert read_sr2 > 0
    assert len(data2) > 0


def test_server_analyze_stream():
    """POST /api/analyze-stream should stream SSE events including chunk and complete."""
    from infudio.server import InfudioServer
    from scipy.io import wavfile
    port = _free_port()
    srv = InfudioServer(port=port).start(daemon=True)
    _time.sleep(0.15)
    try:
        sr = 16000
        x = synth.concatenate(
            synth.silence(sr, 1.0),
            synth.burst(0.2, sr, amp=0.9),
            synth.silence(sr, 1.0),
        )
        buf = _io.BytesIO()
        wavfile.write(buf, sr, (x * 32000).astype(np.int16))
        wav_bytes = buf.getvalue()

        boundary = "testboundarystream1234"
        body = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="audio"; filename="stream_test.wav"\r\n'
            f"Content-Type: audio/wav\r\n\r\n"
        ).encode() + wav_bytes + f"\r\n--{boundary}--\r\n".encode()

        req = _urllib.Request(
            f"http://127.0.0.1:{port}/api/analyze-stream",
            data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            method="POST",
        )
        lines = []
        with _urllib.urlopen(req, timeout=10) as r:
            for line in r:
                decoded = line.decode("utf-8", errors="replace")
                lines.append(decoded)
                if "event: complete" in decoded:
                    break
        raw_sse = "".join(lines)

        assert "event: start" in raw_sse or "event: chunk" in raw_sse or "event: complete" in raw_sse
        assert "stream_test.wav" in raw_sse
        assert "complete" in raw_sse
    finally:
        srv.stop()


def test_extract_dense_event_features():
    """extract_dense_event_features should produce a 59-dimensional finite vector."""
    from infudio.classify import extract_dense_event_features
    sr = 16000

    # 1. Empty / zero array
    zero_vec = extract_dense_event_features(sr, np.zeros(0))
    assert zero_vec.shape == (59,)
    assert np.all(zero_vec == 0.0)

    # 2. Audio transient
    t = np.linspace(0, 0.25, int(sr * 0.25), endpoint=False)
    sig = 0.8 * np.sin(2 * np.pi * 1000 * t) * np.exp(-t * 20.0)
    feat_vec = extract_dense_event_features(sr, sig)
    assert feat_vec.shape == (59,)
    assert np.all(np.isfinite(feat_vec))
    # Duration ms should be approx 250ms
    assert 240.0 <= feat_vec[0] <= 260.0
    # Attack ms should be >= 0
    assert feat_vec[1] >= 0.0


def test_sound_classifier_ml_fallback_and_mock():
    """SoundClassifierML should fallback gracefully and support in-memory model injection."""
    from infudio.classify import (
        SoundClassifierML,
        classify_event_sound,
        classify_file_events,
        SoundCandidate,
    )
    sr = 16000
    t = np.linspace(0, 0.2, int(sr * 0.2), endpoint=False)
    sig = 0.8 * np.sin(2 * np.pi * 1500 * t)

    # Ensure reset state
    SoundClassifierML.reset()
    if not SoundClassifierML.is_available():
        assert SoundClassifierML.get_engine_name() == "heuristic_rules"
        cands = classify_event_sound(sr, sig)
        assert len(cands) >= 1
        assert isinstance(cands[0], SoundCandidate)

    # Mock classifier implementing scikit-learn API
    class MockClf:
        classes_ = np.array(["dog", "door_wood_knock", "glass_breaking"])

        def predict_proba(self, X):
            # Return fixed probabilities
            return np.array([[0.75, 0.20, 0.05]])

    try:
        SoundClassifierML.set_model(MockClf())
        assert SoundClassifierML.is_available() is True
        assert SoundClassifierML.get_engine_name() == "ml_ensemble"

        ml_cands = classify_event_sound(sr, sig)
        assert len(ml_cands) >= 1
        assert ml_cands[0].label == "Dog"
        assert ml_cands[0].category == "animal"
        assert ml_cands[0].confidence == 0.75
        assert "ML-inferred" in ml_cands[0].description
        assert ml_cands[1].label == "Door Wood Knock"
        assert ml_cands[1].category == "impact"
    finally:
        SoundClassifierML.reset()
        assert SoundClassifierML.get_engine_name() == "heuristic_rules"


def test_gitignore_enforces_model_and_key_exclusion():
    """Verify that gitignore properly excludes model weight files (.pt, .joblib, .onnx, etc.)."""
    import subprocess
    check_paths = [
        "model.pt",
        "checkpoint.pth",
        "weights.safetensors",
        "infudio/models/sound_classifier.joblib",
        "infudio/models/model.pt",
        "checkpoints/best_model.pt",
        "private.key",
    ]
    res = subprocess.run(
        ["git", "check-ignore", *check_paths],
        capture_output=True,
        text=True
    )
    ignored_files = [line.strip().split("\t")[-1] for line in res.stdout.strip().splitlines() if line.strip()]
    for p in check_paths:
        # Normalize slashes for cross-platform comparison
        norm_p = p.replace("\\", "/")
        matched = any(norm_p in line.replace("\\", "/") for line in ignored_files)
        assert matched, f"Expected {p} to be ignored by .gitignore, but it was not!"