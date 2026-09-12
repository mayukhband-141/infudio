"""infudio — Audio intelligence toolkit."""

from infudio.features import FeatureExtractor, BAND_EDGES, BAND_NAMES, compute_delta
from infudio.baseline import AdaptiveBaseline
from infudio.scorers import (
    ZScoreScorer,
    MADScorer,
    RollingZScorer,
    MahalanobisScorer,
    ForestScorer,
    LOFScorer,
    build_scorer,
)
from infudio.detect import EventDetector, AnomalyEvent
from infudio.environment import Tone, HarmonicSeries, steady_tones, find_harmonic_series
from infudio.localize import gcc_phat_delay, estimate_azimuth, estimate_distance_ratio
from infudio.terminal_view import render_spectrogram
from infudio.audio_io import read_wav, read_wav_channels, read_audio, read_audio_channels
from infudio.analyze import analyze_file, analyze_signal, AudioAnalyzer
from infudio.forensics import audit_file, audit_signal, AuditReport
from infudio.vad import detect_voice_activity, vad_file, VADResult
from infudio.compare import compare_files, compare_signals, ComparisonResult
from infudio.enhance import enhance_audio, enhance_file, bandpass_filter, highpass_filter, lowpass_filter, notch_hum_filter
from infudio.batch import batch_triage_directory, triage_file_summary, export_batch_dossier_markdown, BatchTriageReport, FileTriageSummary
from infudio.classify import (
    classify_file_events,
    classify_event_sound,
    extract_dense_event_features,
    SoundClassifierML,
    SoundCandidate,
    ClassifiedEvent,
)
from infudio.scenario import build_scenario_from_file, build_scenario_deterministic, build_scenario_ollama, export_scenario_markdown, ScenarioDossier
from infudio import analyze, cli, audio_io, synth, forensics, vad, compare, enhance, batch, classify, scenario
from infudio import describe, plot, listen

__all__ = [
    "AudioAnalyzer",
    "FeatureExtractor",
    "compute_delta",
    "BAND_EDGES",
    "BAND_NAMES",
    "AdaptiveBaseline",
    "ZScoreScorer",
    "MADScorer",
    "RollingZScorer",
    "MahalanobisScorer",
    "ForestScorer",
    "LOFScorer",
    "build_scorer",
    "EventDetector",
    "AnomalyEvent",
    "Tone",
    "HarmonicSeries",
    "steady_tones",
    "find_harmonic_series",
    "gcc_phat_delay",
    "estimate_azimuth",
    "estimate_distance_ratio",
    "render_spectrogram",
    "read_audio",
    "read_audio_channels",
    "read_wav",
    "read_wav_channels",
    "audit_file",
    "audit_signal",
    "AuditReport",
    "detect_voice_activity",
    "vad_file",
    "VADResult",
    "compare_files",
    "compare_signals",
    "ComparisonResult",
    "enhance_audio",
    "enhance_file",
    "bandpass_filter",
    "highpass_filter",
    "lowpass_filter",
    "notch_hum_filter",
    "batch_triage_directory",
    "triage_file_summary",
    "export_batch_dossier_markdown",
    "BatchTriageReport",
    "FileTriageSummary",
    "classify_file_events",
    "classify_event_sound",
    "extract_dense_event_features",
    "SoundClassifierML",
    "SoundCandidate",
    "ClassifiedEvent",
    "build_scenario_from_file",
    "build_scenario_deterministic",
    "build_scenario_ollama",
    "export_scenario_markdown",
    "ScenarioDossier",
    "analyze_file",
    "analyze_signal",
    "analyze",
    "cli",
    "audio_io",
    "synth",
    "forensics",
    "vad",
    "compare",
    "enhance",
    "batch",
    "classify",
    "scenario",
]

__version__ = "0.2.0"
