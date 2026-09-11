// ============================================================
// INFUDIO — PRO FORENSIC AUDIO WORKSTATION APPLICATION
// ============================================================

// ── API Gateway ───────────────────────────────────────────────
const API = {
  async health() {
    return (await fetch('/api/health')).json();
  },
  async presets() {
    return (await fetch('/api/presets')).json();
  },
  async sampleWav(id) {
    const r = await fetch(`/api/sample/${id}`);
    if (!r.ok) throw new Error(`Sample ${id} failed (${r.status})`);
    return r.blob();
  },
  async analyze(file) {
    const fd = new FormData();
    fd.append('audio', file, file.name);
    const r = await fetch('/api/analyze', { method: 'POST', body: fd });
    if (!r.ok) {
      const err = await r.json().catch(() => ({ error: r.statusText }));
      throw new Error(err.error || r.statusText);
    }
    return r.json();
  },
  async analyzeStream(file, onChunk, onStatus) {
    const fd = new FormData();
    fd.append('audio', file, file.name);
    const r = await fetch('/api/analyze-stream', { method: 'POST', body: fd });
    if (!r.ok) {
      const err = await r.json().catch(() => ({ error: r.statusText }));
      throw new Error(err.error || r.statusText);
    }

    const reader = r.body.getReader();
    const decoder = new TextDecoder('utf-8');
    let buffer = '';
    let finalPayload = null;

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const parts = buffer.split('\n\n');
      buffer = parts.pop();

      for (const part of parts) {
        if (!part.trim()) continue;
        const lines = part.split('\n');
        let eventType = 'message';
        let dataStr = '';

        for (const line of lines) {
          if (line.startsWith('event:')) {
            eventType = line.replace('event:', '').trim();
          } else if (line.startsWith('data:')) {
            dataStr = line.replace('data:', '').trim();
          }
        }

        if (dataStr) {
          try {
            const data = JSON.parse(dataStr);
            if (eventType === 'start') {
              if (onStatus) onStatus(`Ingesting ${file.name} (${(file.size / 1024 / 1024).toFixed(2)} MB)…`);
            } else if (eventType === 'chunk') {
              if (onChunk) onChunk(data);
            } else if (eventType === 'synthesizing') {
              if (onStatus) onStatus(data.status || 'Synthesizing master case dossier…');
            } else if (eventType === 'complete') {
              finalPayload = data;
            } else if (eventType === 'error') {
              throw new Error(data.error || 'Stream processing error');
            }
          } catch (pe) {
            if (eventType === 'error') throw pe;
            console.warn('SSE parse warning:', pe);
          }
        }
      }
    }

    if (!finalPayload) {
      throw new Error('Analysis stream closed without payload');
    }
    return finalPayload;
  },
  async scenario(payload) {
    const r = await fetch('/api/scenario', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    if (!r.ok) {
      const err = await r.json().catch(() => ({ error: r.statusText }));
      throw new Error(err.error || r.statusText);
    }
    return r.json();
  },
  async compare(file1, file2) {
    const fd = new FormData();
    fd.append('audio1', file1, file1.name || 'file1.wav');
    fd.append('audio2', file2, file2.name || 'file2.wav');
    const r = await fetch('/api/compare', { method: 'POST', body: fd });
    if (!r.ok) {
      const err = await r.json().catch(() => ({ error: r.statusText }));
      throw new Error(err.error || r.statusText);
    }
    return r.json();
  },
  async describe(payload) {
    const r = await fetch('/api/describe', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    return r.json();
  },
};

// ── Application State ─────────────────────────────────────────
const state = {
  recordings: [],        // [{ filename, payload, audioBlob, audioBuffer, flagged: Set, notes: '', bookmarks: [], scenarioDossier }]
  activeRecIdx: -1,
  activeEventIdx: -1,
  activeFilter: 'ALL',
  loopingEvent: false,
  visMode: 'dual',       // 'dual' | 'wave' | 'spec'
  colormap: 'cyan',      // 'cyan' | 'inferno' | 'magma' | 'thermal'
  activeView: 'spectrum',// 'spectrum' | 'scenario' | 'compare'
  live: {
    active: false,
    stream: null,
    audioCtx: null,
    analyser: null,
    recorder: null,
    chunks: [],
    startTime: 0,
    timerId: null,
  },
};

// ── DOM Elements ──────────────────────────────────────────────
const g = id => document.getElementById(id);
const dom = {
  statusDot:             g('statusDot'),
  statusText:            g('statusText'),
  recordingList:         g('recordingList'),
  caseFileCount:         g('caseFileCount'),
  presetList:            g('presetList'),
  dropZone:              g('dropZone'),
  fileInput:             g('fileInput'),
  btnQuickWiretap:       g('btnQuickWiretap'),

  placeholder:           g('placeholder'),
  evidenceContent:       g('evidenceContent'),
  evidenceFilename:      g('evidenceFilename'),
  integrityBadge:        g('integrityBadge'),
  integrityScore:        g('integrityScore'),
  evidenceHashBadge:     g('evidenceHashBadge'),
  evidenceHash:          g('evidenceHash'),

  metaDuration:          g('metaDuration'),
  metaSampleRate:        g('metaSampleRate'),
  metaNoiseFloor:        g('metaNoiseFloor'),
  metaSpeechRatio:       g('metaSpeechRatio'),
  metaAnomalyCount:      g('metaAnomalyCount'),

  btnNavSpectrum:        g('btnNavSpectrum'),
  btnNavScenario:        g('btnNavScenario'),
  btnNavCompare:         g('btnNavCompare'),
  spectrumView:          g('spectrumView'),
  scenarioView:          g('scenarioView'),
  comparisonView:        g('comparisonView'),

  btnVisDual:            g('btnVisDual'),
  btnVisWave:            g('btnVisWave'),
  btnVisSpec:            g('btnVisSpec'),
  colormapSelector:      g('colormapSelector'),
  visCursorReadout:      g('visCursorReadout'),

  waveformWrap:          g('waveformWrap'),
  waveformCanvas:        g('waveformCanvas'),
  timeRuler:             g('timeRuler'),
  spectrogramWrap:       g('spectrogramWrap'),
  spectrogramCanvas:     g('spectrogramCanvas'),

  eventCount:            g('eventCount'),
  filterBar:             g('filterBar'),
  eventsStrip:           g('eventsStrip'),
  eventsTrack:           g('eventsTrack'),
  timelineLegend:        g('timelineLegend'),

  eventDetail:           g('eventDetail'),
  detailPrimarySound:    g('detailPrimarySound'),
  detailKindBadge:       g('detailKindBadge'),
  btnFlagEvent:          g('btnFlagEvent'),
  btnLoopEvent:          g('btnLoopEvent'),
  btnExportSnippet:      g('btnExportSnippet'),
  btnAddEventNote:       g('btnAddEventNote'),
  detailClose:           g('detailClose'),
  detailGrid:            g('detailGrid'),
  detailSoundCandidates: g('detailSoundCandidates'),
  detailBands:           g('detailBands'),

  scenarioEngineBadge:   g('scenarioEngineBadge'),
  chkUseOllama:          g('chkUseOllama'),
  btnBuildScenario:      g('btnBuildScenario'),
  scenarioPlaceholder:   g('scenarioPlaceholder'),
  scenarioResults:       g('scenarioResults'),
  scenarioExecSummary:   g('scenarioExecSummary'),
  scenarioPrimaryHyp:    g('scenarioPrimaryHyp'),
  scenarioAltList:       g('scenarioAltList'),
  scenarioLedger:        g('scenarioLedger'),
  scenarioLeadsList:     g('scenarioLeadsList'),

  statsGrid:             g('statsGrid'),
  signaturesCard:        g('signaturesCard'),
  sigCanvas:             g('sigCanvas'),
  sigList:               g('sigList'),
  doaCard:               g('doaCard'),
  compassNeedle:         g('compassNeedle'),
  doaValue:              g('doaValue'),
  summaryText:           g('summaryText'),
  intelPlaceholder:      g('intelPlaceholder'),
  intelContent:          g('intelContent'),

  tabBtnIntel:           g('tabBtnIntel'),
  tabBtnSignatures:      g('tabBtnSignatures'),
  tabBtnBookmarks:       g('tabBtnBookmarks'),
  tabBtnNotes:           g('tabBtnNotes'),
  paneIntel:             g('paneIntel'),
  paneSignatures:        g('paneSignatures'),
  paneBookmarks:         g('paneBookmarks'),
  paneNotes:             g('paneNotes'),

  bookmarkCount:         g('bookmarkCount'),
  bookmarksList:         g('bookmarksList'),
  caseNotesText:         g('caseNotesText'),
  btnNoteTimestamp:      g('btnNoteTimestamp'),
  notesSaved:            g('notesSaved'),
  btnClearNotes:         g('btnClearNotes'),

  audioPlayer:           g('audioPlayer'),
  btnPlayPause:          g('btnPlayPause'),
  playPauseIcon:         g('playPauseIcon'),
  btnSkipBack:           g('btnSkipBack'),
  btnSkipFwd:            g('btnSkipFwd'),
  timeDisplay:           g('timeDisplay'),
  scrubTrack:            g('scrubTrack'),
  scrubProgress:         g('scrubProgress'),
  scrubThumb:            g('scrubThumb'),
  scrubTooltip:          g('scrubTooltip'),
  speedSelector:         g('speedSelector'),
  dspFilterButtons:      g('dspFilterButtons'),
  btnAddBookmark:        g('btnAddBookmark'),
  volSlider:             g('volSlider'),
  volIcon:               g('volIcon'),

  btnLiveMonitor:        g('btnLiveMonitor'),
  liveMonitorOverlay:    g('liveMonitorOverlay'),
  btnCloseLive:          g('btnCloseLive'),
  btnLiveCancel:         g('btnLiveCancel'),
  btnLiveCapture:        g('btnLiveCapture'),
  liveTimer:             g('liveTimer'),
  liveDb:                g('liveDb'),
  liveCanvas:            g('liveCanvas'),

  cmpSelect1:            g('cmpSelect1'),
  cmpSelect2:            g('cmpSelect2'),
  cmpFile1:              g('cmpFile1'),
  cmpFile2:              g('cmpFile2'),
  btnRunCompare:         g('btnRunCompare'),
  compareResults:        g('compareResults'),
  cmpVerdictBanner:      g('cmpVerdictBanner'),
  cmpSimIndex:           g('cmpSimIndex'),
  cmpTimeOffset:         g('cmpTimeOffset'),
  cmpRmsDelta:           g('cmpRmsDelta'),
  cmpTonesAnalysis:      g('cmpTonesAnalysis'),

  btnExportDossier:      g('btnExportDossier'),
  analyzingOverlay:      g('analyzingOverlay'),
  analyzingSub:          g('analyzingSub'),
  analyzingProgressWrap: g('analyzingProgressWrap'),
  analyzingProgressBar:  g('analyzingProgressBar'),
  analyzingChunkLabel:   g('analyzingChunkLabel'),
  analyzingPercentLabel: g('analyzingPercentLabel'),
  analyzingTitle:        g('analyzingTitle'),

  leftRail:              g('leftRail'),
  rightRail:             g('rightRail'),
  btnToggleLeftRail:     g('btnToggleLeftRail'),
  btnToggleRightRail:    g('btnToggleRightRail'),
  vaultSearchInput:      g('vaultSearchInput'),
  vuMeterL:              g('vuMeterL'),
  vuMeterR:              g('vuMeterR'),
};

// ── Time & Formatting Utilities ───────────────────────────────
function pad(n, w = 2) { return String(n).padStart(w, '0'); }

function formatTS(s) {
  if (isNaN(s) || s < 0) s = 0;
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const sec = Math.floor(s % 60);
  const ms  = Math.round((s % 1) * 1000);
  return `${pad(h)}:${pad(m)}:${pad(sec)}.${pad(ms, 3)}`;
}

function formatDur(s) {
  if (isNaN(s) || s < 0) s = 0;
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const sec = Math.floor(s % 60);
  if (h) return `${h}h ${pad(m)}m ${pad(sec)}s`;
  if (m) return `${m}m ${pad(sec)}s`;
  return `${sec}s`;
}

function formatBytes(bytes) {
  if (!bytes) return '0 B';
  const k = 1024;
  const sizes = ['B', 'KB', 'MB', 'GB'];
  const i = Math.floor(Math.log(bytes) / Math.log(k));
  return `${(bytes / Math.pow(k, i)).toFixed(1)} ${sizes[i]}`;
}

function setStatus(st) {
  dom.statusDot.className = 'status-indicator' + (st ? ' ' + st : '');
  dom.statusText.textContent =
    st === 'ready'   ? 'READY' :
    st === 'busy'    ? 'ANALYSING'    :
    st === 'error'   ? 'ERROR' : 'CONNECTING';
}

const KIND_COLORS = {
  click:   '#b45309',
  snap:    '#c2410c',
  thump:   '#b91c1c',
  rumble:  '#be123c',
  whistle: '#7e22ce',
  hiss:    '#475569',
  burst:   '#0284c7',
  tail:    '#1e293b',
};

// ── Web Audio API DSP Filter Rack ─────────────────────────────
let _audioCtx = null;
let _sourceNode = null;
let _dspFilter1 = null;
let _dspFilter2 = null;

function ensureAudioGraph() {
  if (_audioCtx) return;
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  _audioCtx = new AudioCtx();
  _sourceNode = _audioCtx.createMediaElementSource(dom.audioPlayer);
  _dspFilter1 = _audioCtx.createBiquadFilter();
  _dspFilter2 = _audioCtx.createBiquadFilter();

  _dspFilter1.type = 'allpass';
  _dspFilter2.type = 'allpass';

  _sourceNode.connect(_dspFilter1);
  _dspFilter1.connect(_dspFilter2);
  _dspFilter2.connect(_audioCtx.destination);
}

function applyDspFilter(mode) {
  ensureAudioGraph();
  if (_audioCtx.state === 'suspended') _audioCtx.resume();

  if (mode === 'bypass') {
    _dspFilter1.type = 'allpass';
    _dspFilter2.type = 'allpass';
  } else if (mode === 'speech') {
    _dspFilter1.type = 'highpass';
    _dspFilter1.frequency.value = 300;
    _dspFilter1.Q.value = 0.707;

    _dspFilter2.type = 'lowpass';
    _dspFilter2.frequency.value = 3400;
    _dspFilter2.Q.value = 0.707;
  } else if (mode === 'rumble') {
    _dspFilter1.type = 'highpass';
    _dspFilter1.frequency.value = 120;
    _dspFilter1.Q.value = 1.0;
    _dspFilter2.type = 'allpass';
  } else if (mode === 'hiss') {
    _dspFilter1.type = 'lowpass';
    _dspFilter1.frequency.value = 4000;
    _dspFilter1.Q.value = 0.8;
    _dspFilter2.type = 'allpass';
  } else if (mode === 'hum') {
    _dspFilter1.type = 'notch';
    _dspFilter1.frequency.value = 60;
    _dspFilter1.Q.value = 30;

    _dspFilter2.type = 'notch';
    _dspFilter2.frequency.value = 50;
    _dspFilter2.Q.value = 30;
  }

  if (dom.dspFilterButtons) {
    dom.dspFilterButtons.querySelectorAll('.dsp-chip').forEach(b => {
      b.classList.toggle('active', b.dataset.filter === mode);
    });
  }
}

if (dom.dspFilterButtons) {
  dom.dspFilterButtons.addEventListener('click', e => {
    const btn = e.target.closest('.dsp-chip');
    if (!btn) return;
    applyDspFilter(btn.dataset.filter);
  });
}

// ── Master View Switcher ──────────────────────────────────────
function switchMasterView(viewName) {
  state.activeView = viewName;
  dom.btnNavSpectrum.classList.toggle('active', viewName === 'spectrum');
  dom.btnNavScenario.classList.toggle('active', viewName === 'scenario');
  dom.btnNavCompare.classList.toggle('active', viewName === 'compare');

  dom.spectrumView.style.display = viewName === 'spectrum' ? 'block' : 'none';
  dom.scenarioView.style.display = viewName === 'scenario' ? 'block' : 'none';
  dom.comparisonView.style.display = viewName === 'compare' ? 'block' : 'none';

  if (viewName === 'compare') {
    updateCompareDropdowns();
  }
}

dom.btnNavSpectrum.addEventListener('click', () => switchMasterView('spectrum'));
dom.btnNavScenario.addEventListener('click', () => switchMasterView('scenario'));
dom.btnNavCompare.addEventListener('click', () => switchMasterView('compare'));

// ── Right Drawer Tab Switcher ─────────────────────────────────
function switchRightDrawerTab(tabId) {
  const tabs = [
    { btn: dom.tabBtnIntel, pane: dom.paneIntel, id: 'intel' },
    { btn: dom.tabBtnSignatures, pane: dom.paneSignatures, id: 'signatures' },
    { btn: dom.tabBtnBookmarks, pane: dom.paneBookmarks, id: 'bookmarks' },
    { btn: dom.tabBtnNotes, pane: dom.paneNotes, id: 'notes' },
  ];

  tabs.forEach(t => {
    const match = t.id === tabId;
    if (t.btn) t.btn.classList.toggle('active', match);
    if (t.pane) t.pane.style.display = match ? 'block' : 'none';
  });
}

dom.tabBtnIntel.addEventListener('click', () => switchRightDrawerTab('intel'));
dom.tabBtnSignatures.addEventListener('click', () => switchRightDrawerTab('signatures'));
dom.tabBtnBookmarks.addEventListener('click', () => switchRightDrawerTab('bookmarks'));
dom.tabBtnNotes.addEventListener('click', () => switchRightDrawerTab('notes'));

// ── Audio Snippet WAV Encoder ─────────────────────────────────
async function getAudioBuffer(blob) {
  const ab = await blob.arrayBuffer();
  const ctx = new (window.AudioContext || window.webkitAudioContext)();
  const buf = await ctx.decodeAudioData(ab);
  ctx.close().catch(() => {});
  return buf;
}

function audioBufferToWav(buffer, startSec, endSec) {
  const sr = buffer.sampleRate;
  const sIdx = Math.max(0, Math.floor(startSec * sr));
  const eIdx = Math.min(buffer.length, Math.ceil(endSec * sr));
  const numSamples = Math.max(1, eIdx - sIdx);
  const nCh = buffer.numberOfChannels;
  const outBuf = new ArrayBuffer(44 + numSamples * nCh * 2);
  const view = new DataView(outBuf);

  function writeStr(offset, str) {
    for (let i = 0; i < str.length; i++) view.setUint8(offset + i, str.charCodeAt(i));
  }
  writeStr(0, 'RIFF');
  view.setUint32(4, 36 + numSamples * nCh * 2, true);
  writeStr(8, 'WAVE');
  writeStr(12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM format
  view.setUint16(22, nCh, true);
  view.setUint32(24, sr, true);
  view.setUint32(28, sr * nCh * 2, true);
  view.setUint16(32, nCh * 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, 'data');
  view.setUint32(40, numSamples * nCh * 2, true);

  let offset = 44;
  for (let i = sIdx; i < eIdx; i++) {
    for (let ch = 0; ch < nCh; ch++) {
      const sample = Math.max(-1, Math.min(1, buffer.getChannelData(ch)[i]));
      const int16 = sample < 0 ? sample * 32768 : sample * 32767;
      view.setInt16(offset, int16, true);
      offset += 2;
    }
  }
  return new Blob([outBuf], { type: 'audio/wav' });
}

// ── Waveform Canvas ───────────────────────────────────────────
let _waveformAbort = null;

function renderWaveform(envelope, player) {
  if (_waveformAbort) _waveformAbort.abort();
  _waveformAbort = new AbortController();
  const sig = _waveformAbort.signal;

  const canvas = dom.waveformCanvas;
  const dpr = window.devicePixelRatio || 1;
  canvas.width = canvas.offsetWidth * dpr;
  canvas.height = canvas.offsetHeight * dpr;
  const ctx = canvas.getContext('2d');
  ctx.scale(dpr, dpr);
  const W = canvas.offsetWidth, H = canvas.offsetHeight;
  const n = envelope.length;
  const maxAmp = Math.max(...envelope, 1e-6);
  const midY = H / 2;

  function draw(progress) {
    ctx.clearRect(0, 0, W, H);

    ctx.strokeStyle = 'rgba(255, 255, 255, 0.03)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, midY); ctx.lineTo(W, midY);
    ctx.stroke();

    const barW = Math.max(1, W / n);

    for (let i = 0; i < n; i++) {
      const x = (i / n) * W;
      const val = envelope[i] / maxAmp;
      const barH = Math.max(1.5, val * (midY - 4));
      const past = i / n <= progress;

      if (past) {
        ctx.fillStyle = val > 0.75 ? '#f59e0b' : '#00f0ff';
      } else {
        ctx.fillStyle = val > 0.75 ? 'rgba(245, 158, 11, 0.4)' : 'rgba(0, 240, 255, 0.2)';
      }

      ctx.fillRect(x, midY - barH, barW, barH * 2);
    }

    // Playhead line
    const px = progress * W;
    ctx.strokeStyle = '#fff';
    ctx.lineWidth = 1.5;
    ctx.shadowColor = '#00f0ff';
    ctx.shadowBlur = 6;
    ctx.beginPath();
    ctx.moveTo(px, 0); ctx.lineTo(px, H);
    ctx.stroke();
    ctx.shadowBlur = 0;

    // Draw bookmark pins
    const rec = state.recordings[state.activeRecIdx];
    if (rec && rec.bookmarks && rec.payload && rec.payload.duration > 0) {
      rec.bookmarks.forEach(bm => {
        const bx = (bm.time / rec.payload.duration) * W;
        ctx.strokeStyle = 'rgba(245, 158, 11, 0.85)';
        ctx.lineWidth = 1.5;
        ctx.setLineDash([2, 2]);
        ctx.beginPath();
        ctx.moveTo(bx, 0); ctx.lineTo(bx, H);
        ctx.stroke();
        ctx.setLineDash([]);

        ctx.fillStyle = '#f59e0b';
        ctx.beginPath();
        ctx.arc(bx, 4, 3, 0, Math.PI * 2);
        ctx.fill();
      });
    }
  }

  draw(0);

  player.addEventListener('timeupdate', () => {
    const p = player.duration ? player.currentTime / player.duration : 0;
    draw(p);

    if (state.loopingEvent && state.activeEventIdx >= 0) {
      const rec = state.recordings[state.activeRecIdx];
      if (rec && rec.payload.events[state.activeEventIdx]) {
        const ev = rec.payload.events[state.activeEventIdx];
        if (player.currentTime >= ev.end) {
          player.currentTime = ev.start;
          player.play().catch(() => {});
        }
      }
    }
  }, { signal: sig });

  canvas.addEventListener('click', e => {
    if (!player.duration) return;
    const r = canvas.getBoundingClientRect();
    player.currentTime = ((e.clientX - r.left) / r.width) * player.duration;
  }, { signal: sig });

  function updateRuler() {
    const dur = player.duration || 0;
    dom.timeRuler.innerHTML = '';
    for (let i = 0; i <= 5; i++) {
      const span = document.createElement('span');
      span.textContent = formatTS((i / 5) * dur);
      dom.timeRuler.appendChild(span);
    }
  }
  player.addEventListener('loadedmetadata', updateRuler, { signal: sig });
  updateRuler();
}

// ── Spectrogram Heatmap Canvas ────────────────────────────────
const COLORMAP_PRESETS = {
  cyan: [
    [0.0, [4, 7, 14]],
    [0.2, [6, 26, 48]],
    [0.5, [0, 150, 190]],
    [0.8, [0, 240, 255]],
    [1.0, [255, 255, 255]],
  ],
  inferno: [
    [0.0, [0, 0, 4]],
    [0.25, [87, 16, 110]],
    [0.5, [187, 55, 84]],
    [0.75, [249, 142, 9]],
    [1.0, [252, 255, 164]],
  ],
  magma: [
    [0.0, [0, 0, 4]],
    [0.25, [59, 15, 112]],
    [0.5, [140, 41, 129]],
    [0.75, [222, 73, 104]],
    [1.0, [251, 252, 191]],
  ],
  thermal: [
    [0.0, [3, 10, 5]],
    [0.3, [6, 45, 20]],
    [0.6, [16, 185, 129]],
    [0.85, [52, 211, 153]],
    [1.0, [236, 253, 245]],
  ],
};

function getCmapRgb(val, cmapName) {
  const stops = COLORMAP_PRESETS[cmapName] || COLORMAP_PRESETS.cyan;
  val = Math.max(0, Math.min(1, val));
  for (let i = 0; i < stops.length - 1; i++) {
    const [p0, c0] = stops[i];
    const [p1, c1] = stops[i + 1];
    if (val >= p0 && val <= p1) {
      const f = (val - p0) / (p1 - p0);
      return [
        Math.round(c0[0] + (c1[0] - c0[0]) * f),
        Math.round(c0[1] + (c1[1] - c0[1]) * f),
        Math.round(c0[2] + (c1[2] - c0[2]) * f),
      ];
    }
  }
  return stops[stops.length - 1][1];
}

function renderSpectrogram(specMatrix) {
  if (!specMatrix || !specMatrix.length) return;
  const canvas = dom.spectrogramCanvas;
  const dpr = window.devicePixelRatio || 1;
  canvas.width = canvas.offsetWidth * dpr;
  canvas.height = canvas.offsetHeight * dpr;
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;

  const nFreq = specMatrix.length;
  const nTime = specMatrix[0].length;
  const imgData = ctx.createImageData(W, H);
  const data = imgData.data;

  for (let y = 0; y < H; y++) {
    const fIdx = Math.floor((1 - y / H) * nFreq);
    const row = specMatrix[Math.min(nFreq - 1, Math.max(0, fIdx))];
    for (let x = 0; x < W; x++) {
      const tIdx = Math.floor((x / W) * nTime);
      const val = row[Math.min(nTime - 1, tIdx)];
      const [r, g, b] = getCmapRgb(val, state.colormap);
      const pIdx = (y * W + x) * 4;
      data[pIdx] = r;
      data[pIdx + 1] = g;
      data[pIdx + 2] = b;
      data[pIdx + 3] = 255;
    }
  }

  ctx.putImageData(imgData, 0, 0);
}

dom.spectrogramCanvas.addEventListener('mousemove', e => {
  const rec = state.recordings[state.activeRecIdx];
  if (!rec || !rec.payload) return;
  const r = dom.spectrogramCanvas.getBoundingClientRect();
  const px = (e.clientX - r.left) / r.width;
  const py = 1 - (e.clientY - r.top) / r.height;

  const timeS = px * rec.payload.duration;
  const nyquist = rec.payload.sr / 2;
  const freqHz = Math.round(py * Math.min(8000, nyquist));

  dom.visCursorReadout.textContent = `${formatTS(timeS)} | ${freqHz.toLocaleString()} Hz`;
});

dom.colormapSelector.addEventListener('click', e => {
  const btn = e.target.closest('.cmap-pill');
  if (!btn) return;
  state.colormap = btn.dataset.cmap;
  dom.colormapSelector.querySelectorAll('.cmap-pill').forEach(b => b.classList.toggle('active', b === btn));
  const rec = state.recordings[state.activeRecIdx];
  if (rec && rec.payload && rec.payload.spectrogram) {
    renderSpectrogram(rec.payload.spectrogram);
  }
});

dom.btnVisDual.addEventListener('click', () => setVisMode('dual'));
dom.btnVisWave.addEventListener('click', () => setVisMode('wave'));
dom.btnVisSpec.addEventListener('click', () => setVisMode('spec'));

function setVisMode(mode) {
  state.visMode = mode;
  dom.btnVisDual.classList.toggle('active', mode === 'dual');
  dom.btnVisWave.classList.toggle('active', mode === 'wave');
  dom.btnVisSpec.classList.toggle('active', mode === 'spec');

  dom.waveformWrap.style.display = (mode === 'dual' || mode === 'wave') ? 'block' : 'none';
  dom.spectrogramWrap.style.display = (mode === 'dual' || mode === 'spec') ? 'flex' : 'none';

  const rec = state.recordings[state.activeRecIdx];
  if (rec && rec.payload) {
    if (mode === 'dual' || mode === 'wave') renderWaveform(rec.payload.waveform, dom.audioPlayer);
    if (mode === 'dual' || mode === 'spec') renderSpectrogram(rec.payload.spectrogram);
  }
}

// ── Event Filters & Timeline Pills ────────────────────────────
function renderFilterBar(events) {
  const kinds = [...new Set(events.map(e => e.kind))];
  const rec = state.recordings[state.activeRecIdx];
  const flaggedCount = rec ? rec.flagged.size : 0;
  const highCount = events.filter(e => e.loudness_boost_db >= 12).length;

  const filters = [
    { id: 'ALL', label: `ALL (${events.length})` },
    { id: 'FLAGGED', label: `★ FLAGGED (${flaggedCount})` },
    { id: 'HIGH', label: `HIGH NOVELTY (${highCount})` },
    ...kinds.map(k => ({ id: k, label: `${k.toUpperCase()} (${events.filter(e => e.kind === k).length})` })),
  ];

  dom.filterBar.innerHTML = filters.map(f => `
    <button class="filter-btn${state.activeFilter === f.id ? ' active' : ''}" data-filter="${f.id}">${f.label}</button>
  `).join('');

  dom.filterBar.querySelectorAll('.filter-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      state.activeFilter = btn.dataset.filter;
      dom.filterBar.querySelectorAll('.filter-btn').forEach(b => b.classList.toggle('active', b === btn));
      applyFilter();
    });
  });
}

function applyFilter() {
  const rec = state.recordings[state.activeRecIdx];
  if (!rec) return;
  const events = rec.payload.events;

  dom.eventsTrack.querySelectorAll('.event-pill').forEach(pill => {
    const idx = +pill.dataset.idx;
    const ev = events[idx];
    let visible = true;
    if (state.activeFilter === 'ALL') visible = true;
    else if (state.activeFilter === 'FLAGGED') visible = rec.flagged.has(idx);
    else if (state.activeFilter === 'HIGH') visible = ev.loudness_boost_db >= 12;
    else visible = ev.kind === state.activeFilter;

    pill.style.display = visible ? 'inline-flex' : 'none';
  });
}

function renderEvents(events, duration) {
  dom.eventsTrack.innerHTML = '';
  dom.eventCount.textContent = events.length;
  renderFilterBar(events);

  const rec = state.recordings[state.activeRecIdx];
  const kinds = [...new Set(events.map(e => e.kind))];

  dom.timelineLegend.innerHTML = kinds.map(k => `
    <div class="legend-item">
      <span class="legend-color" style="background:${KIND_COLORS[k] || '#64748b'}"></span>
      ${k.toUpperCase()}
    </div>
  `).join('');

  events.forEach((ev, i) => {
    const pct = duration > 0 ? Math.min((ev.start / duration) * 100, 92) : 0;
    const pill = document.createElement('div');
    const isFlagged = rec ? rec.flagged.has(i) : false;
    pill.className = `event-pill kind-${ev.kind}${isFlagged ? ' flagged' : ''}`;
    pill.dataset.idx = i;
    pill.textContent = ev.kind;
    const soundDesc = ev.primary_interpretation ? `${ev.primary_interpretation} (${ev.kind.toUpperCase()})` : ev.kind.toUpperCase();
    pill.title = `${formatTS(ev.start)} | ${soundDesc} | +${ev.loudness_boost_db} dB`;
    pill.style.left = pct + '%';
    pill.addEventListener('click', e => { e.stopPropagation(); selectEvent(i, events); });
    dom.eventsTrack.appendChild(pill);
  });

  dom.eventsStrip.addEventListener('click', e => {
    if (e.target === dom.eventsStrip || e.target === dom.eventsTrack) {
      const r = dom.eventsStrip.getBoundingClientRect();
      const t = ((e.clientX - r.left) / r.width) * duration;
      if (dom.audioPlayer.duration) dom.audioPlayer.currentTime = Math.max(0, t);
    }
  });

  applyFilter();
}

function selectEvent(idx, events) {
  state.activeEventIdx = idx;
  dom.eventsTrack.querySelectorAll('.event-pill').forEach(p =>
    p.classList.toggle('active', +p.dataset.idx === idx));

  const ev = events[idx];
  if (dom.audioPlayer.duration) {
    dom.audioPlayer.currentTime = Math.max(0, ev.start - 0.2);
  }
  showEventDetail(ev, idx);
}

function showEventDetail(ev, idx) {
  dom.eventDetail.style.display = 'block';
  dom.detailPrimarySound.textContent = ev.primary_interpretation || 'Physical Sound Anomaly';
  dom.detailKindBadge.textContent = ev.kind.toUpperCase();
  const rec = state.recordings[state.activeRecIdx];
  const isFlagged = rec ? rec.flagged.has(idx) : false;
  dom.btnFlagEvent.classList.toggle('active', isFlagged);
  dom.btnFlagEvent.textContent = isFlagged ? '★ FLAGGED' : '★ FLAG';
  dom.btnLoopEvent.classList.toggle('active', state.loopingEvent);

  const rows = [
    ['TIMESTAMP', formatTS(ev.start)],
    ['DURATION', ev.duration.toFixed(3) + ' s'],
    ['DEVIATION', '+' + ev.loudness_boost_db + ' dB'],
    ['PEAK LEVEL', ev.peak_loudness_db + ' dB'],
    ['NOVELTY', ev.novelty.toFixed(4)],
    ['CLASS', ev.kind.toUpperCase()],
  ];
  dom.detailGrid.innerHTML = rows.map(([k, v], i) =>
    `<div class="detail-key">${k}</div><div class="detail-val${i === 2 ? ' hi' : ''}">${v}</div>`
  ).join('');

  if (dom.detailSoundCandidates) {
    if (ev.candidates && ev.candidates.length) {
      dom.detailSoundCandidates.innerHTML = `
        <div class="cand-header">PHYSICAL SOUND IDENTIFICATION:</div>
        <div class="cand-list">
          ${ev.candidates.map(c => `
            <div class="cand-item" title="${c.description}">
              <span class="cand-label">${c.label}</span>
              <div class="cand-bar-wrap">
                <div class="cand-bar"><div class="cand-bar-fill" style="width:${(c.confidence * 100).toFixed(0)}%"></div></div>
                <span class="cand-pct">${(c.confidence * 100).toFixed(0)}%</span>
              </div>
            </div>
          `).join('')}
        </div>
      `;
    } else {
      dom.detailSoundCandidates.innerHTML = '';
    }
  }

  if (ev.dominant_bands && ev.dominant_bands.length) {
    const maxZ = Math.max(...ev.dominant_bands.map(b => b[1]), 1);
    dom.detailBands.innerHTML = ev.dominant_bands.map(([name, z]) => `
      <div class="band-row">
        <div class="band-name">${name}</div>
        <div class="band-track"><div class="band-fill" style="width:${Math.min(100,(z/maxZ)*100).toFixed(1)}%"></div></div>
        <div class="band-z">${z.toFixed(1)}&sigma;</div>
      </div>
    `).join('');
  } else {
    dom.detailBands.innerHTML = '<div style="font-family:var(--font-mono);font-size:10px;color:var(--text-dim)">No isolated band deviation.</div>';
  }
}

// ── Detail Actions ────────────────────────────────────────────
dom.btnFlagEvent.addEventListener('click', () => {
  const rec = state.recordings[state.activeRecIdx];
  if (!rec || state.activeEventIdx < 0) return;
  const idx = state.activeEventIdx;

  if (rec.flagged.has(idx)) {
    rec.flagged.delete(idx);
    dom.btnFlagEvent.classList.remove('active');
    dom.btnFlagEvent.textContent = '★ FLAG';
  } else {
    rec.flagged.add(idx);
    dom.btnFlagEvent.classList.add('active');
    dom.btnFlagEvent.textContent = '★ FLAGGED';
  }

  const pill = dom.eventsTrack.querySelector(`.event-pill[data-idx="${idx}"]`);
  if (pill) pill.classList.toggle('flagged', rec.flagged.has(idx));
  renderFilterBar(rec.payload.events);
});

dom.btnLoopEvent.addEventListener('click', () => {
  state.loopingEvent = !state.loopingEvent;
  dom.btnLoopEvent.classList.toggle('active', state.loopingEvent);
  if (state.loopingEvent && state.activeEventIdx >= 0) {
    const rec = state.recordings[state.activeRecIdx];
    if (rec && rec.payload.events[state.activeEventIdx]) {
      const ev = rec.payload.events[state.activeEventIdx];
      dom.audioPlayer.currentTime = ev.start;
      dom.audioPlayer.play().catch(() => {});
    }
  }
});

dom.btnExportSnippet.addEventListener('click', async () => {
  const rec = state.recordings[state.activeRecIdx];
  if (!rec || state.activeEventIdx < 0) return;
  const ev = rec.payload.events[state.activeEventIdx];

  try {
    let buf = rec.audioBuffer;
    if (!buf) {
      buf = await getAudioBuffer(rec.audioBlob);
      rec.audioBuffer = buf;
    }
    const wavBlob = audioBufferToWav(buf, Math.max(0, ev.start - 0.1), Math.min(buf.duration, ev.end + 0.1));
    const a = document.createElement('a');
    a.href = URL.createObjectURL(wavBlob);
    const timeStr = formatTS(ev.start).replace(/[:.]/g, '_');
    a.download = `${rec.filename.replace(/\.[^/.]+$/, '')}-snippet-${ev.kind}-${timeStr}.wav`;
    a.click();
    URL.revokeObjectURL(a.href);
  } catch (err) {
    alert('Failed to export audio snippet: ' + err.message);
  }
});

dom.btnAddEventNote.addEventListener('click', () => {
  const rec = state.recordings[state.activeRecIdx];
  if (!rec || state.activeEventIdx < 0) return;
  const ev = rec.payload.events[state.activeEventIdx];
  const soundName = ev.primary_interpretation ? `[${ev.primary_interpretation}] ` : '';
  const tag = `[${formatTS(ev.start)}] ${soundName}${ev.kind.toUpperCase()} (+${ev.loudness_boost_db} dB deviation) - `;
  insertAtCursor(dom.caseNotesText, (dom.caseNotesText.value ? '\n' : '') + tag);
  saveNotes();
  switchRightDrawerTab('notes');
});

dom.detailClose.addEventListener('click', () => {
  dom.eventDetail.style.display = 'none';
  dom.eventsTrack.querySelectorAll('.event-pill').forEach(p => p.classList.remove('active'));
  state.activeEventIdx = -1;
  state.loopingEvent = false;
  dom.btnLoopEvent.classList.remove('active');
});

// ── Studio Transport Dock Controller ──────────────────────────
function togglePlayPause() {
  if (!dom.audioPlayer.src) return;
  ensureAudioGraph();
  if (_audioCtx && _audioCtx.state === 'suspended') _audioCtx.resume();

  if (dom.audioPlayer.paused) {
    dom.audioPlayer.play().catch(() => {});
  } else {
    dom.audioPlayer.pause();
  }
}

dom.btnPlayPause.addEventListener('click', togglePlayPause);

dom.audioPlayer.addEventListener('play', () => {
  dom.playPauseIcon.textContent = '⏸';
  dom.btnPlayPause.classList.add('playing');
});
dom.audioPlayer.addEventListener('pause', () => {
  dom.playPauseIcon.textContent = '▶';
  dom.btnPlayPause.classList.remove('playing');
});
dom.audioPlayer.addEventListener('timeupdate', () => {
  const cur = dom.audioPlayer.currentTime || 0;
  const dur = dom.audioPlayer.duration || 0;
  dom.timeDisplay.textContent = `${formatTS(cur)} / ${formatTS(dur)}`;

  const pct = dur > 0 ? (cur / dur) * 100 : 0;
  dom.scrubProgress.style.width = pct + '%';
  dom.scrubThumb.style.left = pct + '%';
});

dom.btnSkipBack.addEventListener('click', () => {
  if (dom.audioPlayer.duration) dom.audioPlayer.currentTime = Math.max(0, dom.audioPlayer.currentTime - 5);
});
dom.btnSkipFwd.addEventListener('click', () => {
  if (dom.audioPlayer.duration) dom.audioPlayer.currentTime = Math.min(dom.audioPlayer.duration, dom.audioPlayer.currentTime + 5);
});

// Custom Scrubber Drag / Click
dom.scrubTrack.addEventListener('click', e => {
  if (!dom.audioPlayer.duration) return;
  const r = dom.scrubTrack.getBoundingClientRect();
  const p = Math.max(0, Math.min(1, (e.clientX - r.left) / r.width));
  dom.audioPlayer.currentTime = p * dom.audioPlayer.duration;
});

dom.scrubTrack.addEventListener('mousemove', e => {
  if (!dom.audioPlayer.duration) return;
  const r = dom.scrubTrack.getBoundingClientRect();
  const p = Math.max(0, Math.min(1, (e.clientX - r.left) / r.width));
  const t = p * dom.audioPlayer.duration;
  dom.scrubTooltip.textContent = formatTS(t);
  dom.scrubTooltip.style.left = `${p * 100}%`;
  dom.scrubTooltip.style.display = 'block';
});
dom.scrubTrack.addEventListener('mouseleave', () => {
  dom.scrubTooltip.style.display = 'none';
});

// Speed selector
dom.speedSelector.querySelectorAll('.speed-chip').forEach(btn => {
  btn.addEventListener('click', () => {
    const rate = parseFloat(btn.dataset.speed);
    dom.audioPlayer.playbackRate = rate;
    dom.speedSelector.querySelectorAll('.speed-chip').forEach(b => b.classList.toggle('active', b === btn));
  });
});

// Volume control
dom.volSlider.addEventListener('input', () => {
  dom.audioPlayer.volume = parseFloat(dom.volSlider.value);
  dom.volIcon.textContent = dom.audioPlayer.volume === 0 ? '🔇' : dom.audioPlayer.volume < 0.5 ? '🔉' : '🔊';
});
dom.volIcon.addEventListener('click', () => {
  if (dom.audioPlayer.volume > 0) {
    dom.audioPlayer.dataset.prevVol = dom.audioPlayer.volume;
    dom.audioPlayer.volume = 0;
    dom.volSlider.value = 0;
    dom.volIcon.textContent = '🔇';
  } else {
    const prev = parseFloat(dom.audioPlayer.dataset.prevVol || '1.0');
    dom.audioPlayer.volume = prev;
    dom.volSlider.value = prev;
    dom.volIcon.textContent = prev < 0.5 ? '🔉' : '🔊';
  }
});

// Global Keyboard Shortcuts
window.addEventListener('keydown', e => {
  if (['TEXTAREA', 'INPUT', 'SELECT'].includes(document.activeElement?.tagName)) return;

  if (e.code === 'Space') {
    e.preventDefault();
    togglePlayPause();
  } else if (e.key === 'b' || e.key === 'B') {
    e.preventDefault();
    if (dom.audioPlayer && dom.audioPlayer.duration) {
      addBookmark(dom.audioPlayer.currentTime);
    }
  } else if (e.code === 'ArrowLeft') {
    e.preventDefault();
    if (dom.audioPlayer.duration) dom.audioPlayer.currentTime = Math.max(0, dom.audioPlayer.currentTime - 5);
  } else if (e.code === 'ArrowRight') {
    e.preventDefault();
    if (dom.audioPlayer.duration) dom.audioPlayer.currentTime = Math.min(dom.audioPlayer.duration, dom.audioPlayer.currentTime + 5);
  }
});

// ── Environmental Signatures ──────────────────────────────────
function renderSignatures(tones, harmonics) {
  const canvas = dom.sigCanvas;
  const dpr = window.devicePixelRatio || 1;
  canvas.width = canvas.offsetWidth * dpr;
  canvas.height = 56 * dpr;
  const ctx = canvas.getContext('2d');
  ctx.scale(dpr, dpr);
  const W = canvas.offsetWidth, H = 56;

  ctx.fillStyle = '#030406';
  ctx.fillRect(0, 0, W, H);

  if (!tones.length) {
    ctx.fillStyle = '#475569';
    ctx.font = '9.5px JetBrains Mono, monospace';
    ctx.textAlign = 'center';
    ctx.fillText('No stationary environmental tones', W / 2, H / 2 + 3);
    dom.sigList.innerHTML = '<div style="font-family:var(--font-mono);font-size:9.5px;color:var(--text-faint)">No persistent tones detected.</div>';
    return;
  }

  const n = Math.min(tones.length, 8);
  const maxLevel = Math.max(...tones.slice(0, n).map(t => Math.abs(t.level_db)), 1);
  const gap = 3, bw = Math.floor((W - gap - n * gap) / n);
  const harmonicFreqs = new Set(harmonics.flatMap(h => [h.f0_hz, ...h.harmonics]));

  for (let i = 0; i < n; i++) {
    const t = tones[i];
    const norm = Math.abs(t.level_db) / maxLevel;
    const barH = Math.max(3, norm * (H - 20));
    const x = gap + i * (bw + gap);
    const y = H - barH - 14;
    const isH = harmonicFreqs.has(t.freq_hz);
    ctx.fillStyle = isH ? 'rgba(245,158,11,0.85)' : 'rgba(0,240,255,0.4)';
    ctx.fillRect(x, y, bw, barH);
    ctx.fillStyle = '#64748b';
    ctx.font = '8px JetBrains Mono, monospace';
    ctx.textAlign = 'center';
    const label = t.freq_hz >= 1000 ? `${(t.freq_hz/1000).toFixed(1)}k` : `${Math.round(t.freq_hz)}`;
    ctx.fillText(label, x + bw / 2, H - 3);
  }

  dom.sigList.innerHTML = '';
  harmonics.forEach(h => {
    const norm = Math.min(1, Math.abs(h.level_db) / maxLevel);
    const row = document.createElement('div');
    row.className = 'sig-row';
    row.innerHTML = `
      <div class="sig-freq">${h.f0_hz.toFixed(1)} Hz</div>
      <div class="sig-track"><div class="sig-fill" style="width:${(norm*100).toFixed(1)}%"></div></div>
      <div class="sig-db">${h.level_db.toFixed(1)} dB</div>
      <div class="sig-badge">f₀</div>
    `;
    dom.sigList.appendChild(row);
  });
}

// ── DOA Compass ───────────────────────────────────────────────
function renderCompass(azimuth) {
  const cx = 60, cy = 60, r = 44;
  const rad = (azimuth - 90) * Math.PI / 180;
  const x2 = (cx + r * Math.cos(rad)).toFixed(2);
  const y2 = (cy + r * Math.sin(rad)).toFixed(2);
  dom.compassNeedle.setAttribute('x2', x2);
  dom.compassNeedle.setAttribute('y2', y2);
  dom.doaValue.textContent = `≈ ${azimuth}° from intercept axis`;
  dom.doaCard.style.display = 'block';
}

// ── Stats ─────────────────────────────────────────────────────
function renderStats(payload) {
  const high = payload.events.filter(e => e.loudness_boost_db >= 12).length;
  const speechSec = payload.vad && payload.vad.total_speech_seconds ? payload.vad.total_speech_seconds : 0;
  dom.statsGrid.innerHTML = `
    <div class="stat-item"><div class="stat-val">${payload.events.length}</div><div class="stat-key">ANOMALIES</div></div>
    <div class="stat-item"><div class="stat-val text-amber">${high}</div><div class="stat-key">HIGH NOVELTY</div></div>
    <div class="stat-item"><div class="stat-val">${payload.tones.length}</div><div class="stat-key">AMBIENT TONES</div></div>
    <div class="stat-item"><div class="stat-val">${speechSec.toFixed(1)}s</div><div class="stat-key">SPEECH DETECTED</div></div>
  `;
}

// ── Bookmarks ─────────────────────────────────────────────────
function addBookmark(time, label) {
  const rec = state.recordings[state.activeRecIdx];
  if (!rec) return;
  if (!rec.bookmarks) rec.bookmarks = [];
  const newBm = {
    id: Date.now(),
    time: Math.max(0, time),
    label: label || `Evidence Pin (${formatTS(time)})`
  };
  rec.bookmarks.push(newBm);
  rec.bookmarks.sort((a, b) => a.time - b.time);
  renderBookmarks();
  if (rec.payload && rec.payload.waveform) {
    renderWaveform(rec.payload.waveform, dom.audioPlayer);
  }
}

function renderBookmarks() {
  const rec = state.recordings[state.activeRecIdx];
  const list = rec && rec.bookmarks ? rec.bookmarks : [];
  if (dom.bookmarkCount) dom.bookmarkCount.textContent = list.length;
  if (!dom.bookmarksList) return;
  if (list.length === 0) {
    dom.bookmarksList.innerHTML = '<div class="empty-pins">No timestamps bookmarked. Click [PIN] or press B.</div>';
    return;
  }
  dom.bookmarksList.innerHTML = list.map(b => `
    <div class="bookmark-item" data-id="${b.id}" data-time="${b.time}">
      <div class="bookmark-meta">
        <span class="bookmark-time">${formatTS(b.time)}</span>
        <span class="bookmark-label" title="${b.label}">${b.label}</span>
      </div>
      <button class="bookmark-delete" title="Delete pin" data-del="${b.id}">✕</button>
    </div>
  `).join('');
}

dom.btnAddBookmark.addEventListener('click', () => {
  if (!dom.audioPlayer.duration) return;
  const label = prompt('Evidence description:', `Evidence Point (${formatTS(dom.audioPlayer.currentTime)})`);
  if (label !== null) {
    addBookmark(dom.audioPlayer.currentTime, label.trim());
  }
});

dom.bookmarksList.addEventListener('click', e => {
  const delBtn = e.target.closest('.bookmark-delete');
  if (delBtn) {
    e.stopPropagation();
    const id = Number(delBtn.dataset.del);
    const rec = state.recordings[state.activeRecIdx];
    if (rec && rec.bookmarks) {
      rec.bookmarks = rec.bookmarks.filter(b => b.id !== id);
      renderBookmarks();
      if (rec.payload && rec.payload.waveform) {
        renderWaveform(rec.payload.waveform, dom.audioPlayer);
      }
    }
    return;
  }
  const item = e.target.closest('.bookmark-item');
  if (item && dom.audioPlayer.duration) {
    dom.audioPlayer.currentTime = Number(item.dataset.time);
    dom.audioPlayer.play().catch(() => {});
  }
});

// ── Case Notes ────────────────────────────────────────────────
function loadNotes(sha256) {
  const saved = localStorage.getItem(`infudio_notes_${sha256}`) || '';
  dom.caseNotesText.value = saved;
  const rec = state.recordings[state.activeRecIdx];
  if (rec) rec.notes = saved;
}

function saveNotes() {
  const rec = state.recordings[state.activeRecIdx];
  if (!rec) return;
  const val = dom.caseNotesText.value;
  rec.notes = val;
  if (rec.payload && rec.payload.sha256) {
    localStorage.setItem(`infudio_notes_${rec.payload.sha256}`, val);
  }
  dom.notesSaved.textContent = 'Saved';
  setTimeout(() => { dom.notesSaved.textContent = 'Auto-saved'; }, 1500);
}

dom.caseNotesText.addEventListener('input', saveNotes);
dom.btnClearNotes.addEventListener('click', () => {
  if (confirm('Clear all notes for this recording?')) {
    dom.caseNotesText.value = '';
    saveNotes();
  }
});
dom.btnNoteTimestamp.addEventListener('click', () => {
  const t = formatTS(dom.audioPlayer.currentTime || 0);
  insertAtCursor(dom.caseNotesText, `[${t}] `);
  saveNotes();
});

function insertAtCursor(el, text) {
  const start = el.selectionStart || 0;
  const end = el.selectionEnd || 0;
  el.value = el.value.substring(0, start) + text + el.value.substring(end);
  el.selectionStart = el.selectionEnd = start + text.length;
  el.focus();
}

// ── Hash Copy ─────────────────────────────────────────────────
dom.evidenceHashBadge.addEventListener('click', () => {
  const rec = state.recordings[state.activeRecIdx];
  if (!rec || !rec.payload || !rec.payload.sha256) return;
  navigator.clipboard.writeText(rec.payload.sha256).then(() => {
    const orig = dom.evidenceHash.textContent;
    dom.evidenceHash.textContent = 'COPIED TO CLIPBOARD!';
    setTimeout(() => { dom.evidenceHash.textContent = orig; }, 1800);
  });
});

// ── Scenario Builder Controller ────────────────────────────────
function renderScenarioView(rec) {
  if (!dom.scenarioPlaceholder || !dom.scenarioResults) return;
  if (rec && rec.scenarioDossier) {
    const res = rec.scenarioDossier;
    dom.scenarioEngineBadge.textContent = res.engine_used || 'rule_engine';
    dom.scenarioExecSummary.textContent = res.executive_summary || '—';
    dom.scenarioPrimaryHyp.textContent = res.primary_hypothesis || '—';

    dom.scenarioAltList.innerHTML = (res.alternative_hypotheses || []).map(a => `<li>${a}</li>`).join('');

    dom.scenarioLeadsList.innerHTML = (res.investigative_leads || []).map(l => `
      <li>
        <input type="checkbox" class="lead-checkbox">
        <span>${l}</span>
      </li>
    `).join('');

    dom.scenarioLedger.innerHTML = (res.chronological_ledger || []).map(a => `
      <div class="ledger-row" data-time="${a.timestamp_s}">
        <span class="ledger-time">${a.time_str}</span>
        <span class="ledger-sound" title="${a.sound_label}">${a.sound_label}</span>
        <span class="ledger-desc" title="${a.deduced_action}">${a.deduced_action}</span>
        <span class="ledger-conf">${a.confidence_pct}%</span>
      </div>
    `).join('');

    dom.scenarioPlaceholder.style.display = 'none';
    dom.scenarioResults.style.display = 'grid';

    dom.scenarioLedger.querySelectorAll('.ledger-row').forEach(row => {
      row.addEventListener('click', () => {
        const t = parseFloat(row.dataset.time);
        if (!isNaN(t) && dom.audioPlayer.duration) {
          dom.audioPlayer.currentTime = t;
          dom.audioPlayer.play().catch(() => {});
        }
      });
    });
  } else {
    dom.scenarioPlaceholder.style.display = 'block';
    dom.scenarioResults.style.display = 'none';
  }
}

dom.btnBuildScenario.addEventListener('click', async () => {
  const rec = state.recordings[state.activeRecIdx];
  if (!rec) return;

  dom.btnBuildScenario.disabled = true;
  dom.btnBuildScenario.innerHTML = '<span>⏳</span> RECONSTRUCTING…';
  dom.scenarioPlaceholder.innerHTML = `
    <div class="empty-icon">⚙️</div>
    <h3 class="empty-title">Synthesizing Incident Hypotheses</h3>
    <p class="empty-text">Cross-referencing acoustic anomalies with local AI intelligence and physical sound taxonomy…</p>
  `;
  dom.scenarioPlaceholder.style.display = 'block';
  dom.scenarioResults.style.display = 'none';

  try {
    const useOllama = dom.chkUseOllama ? dom.chkUseOllama.checked : true;
    const res = await API.scenario({
      filename: rec.filename,
      duration: rec.payload.duration,
      sr: rec.payload.sr,
      events: rec.payload.events,
      vad: rec.payload.vad,
      audit: rec.payload.audit,
      use_ollama: useOllama,
      model: 'gemma3:4b',
    });

    rec.scenarioDossier = res;
    renderScenarioView(rec);
  } catch (err) {
    dom.scenarioPlaceholder.innerHTML = `
      <div class="empty-icon" style="color:var(--red)">⚠️</div>
      <h3 class="empty-title">Scenario Synthesis Failed</h3>
      <p class="empty-text">${err.message}</p>
    `;
  } finally {
    dom.btnBuildScenario.disabled = false;
    dom.btnBuildScenario.innerHTML = '<span>🧠</span> RECONSTRUCT SCENARIO';
  }
});

// ── Main Render Analysis ──────────────────────────────────────
async function renderAnalysis(payload, audioBlob, filename) {
  state.activeEventIdx = -1;
  state.loopingEvent = false;
  state.activeFilter = 'ALL';

  dom.placeholder.style.display = 'none';
  dom.evidenceContent.style.display = 'flex';
  dom.eventDetail.style.display = 'none';

  dom.evidenceFilename.textContent = filename;
  const shortHash = payload.sha256 ? `${payload.sha256.substring(0, 8)}...${payload.sha256.substring(58)}` : 'UNKNOWN';
  dom.evidenceHash.textContent = shortHash;
  dom.evidenceHashBadge.title = `Full SHA-256 Checksum: ${payload.sha256}\nClick to copy`;

  // Forensic Integrity Badge
  if (payload.audit) {
    const score = payload.audit.integrity_score;
    dom.integrityScore.textContent = `${score}% ${payload.audit.verdict}`;
    dom.integrityScore.className = 'integrity-score' +
      (score < 60 ? ' alert' : score < 85 ? ' warn' : '');
    dom.integrityBadge.title = `Forensic Tampering Audit: ${score}/100\nVerdict: ${payload.audit.verdict}\nClipping: ${payload.audit.clipping_count} samples\nMicro-Splices: ${payload.audit.splices.length}\nDropouts: ${payload.audit.dropouts.length}`;
    dom.integrityBadge.style.display = 'inline-flex';
  } else {
    dom.integrityBadge.style.display = 'none';
  }

  // Detailed Forensic Metrics Ribbon
  dom.metaDuration.textContent = `${formatDur(payload.duration)} (${payload.duration.toFixed(2)}s)`;
  dom.metaSampleRate.textContent = `${payload.sr.toLocaleString()} Hz`;
  dom.metaNoiseFloor.textContent = `${payload.rms_db} dB RMS`;
  const speechPct = payload.vad && payload.vad.speech_ratio !== undefined ? (payload.vad.speech_ratio * 100).toFixed(1) : '0.0';
  dom.metaSpeechRatio.textContent = `${speechPct}%`;
  dom.metaAnomalyCount.textContent = payload.events.length;

  // Audio Player
  const url = URL.createObjectURL(audioBlob);
  dom.audioPlayer.src = url;
  dom.audioPlayer.playbackRate = 1.0;
  dom.speedSelector.querySelectorAll('.speed-chip').forEach(b => b.classList.toggle('active', b.dataset.speed === '1.0'));

  await new Promise(r => requestAnimationFrame(r));
  await new Promise(r => requestAnimationFrame(r));

  renderWaveform(payload.waveform, dom.audioPlayer);
  if (payload.spectrogram) renderSpectrogram(payload.spectrogram);
  renderEvents(payload.events, payload.duration);
  renderBookmarks();
  renderScenarioView(state.recordings[state.activeRecIdx]);

  // Intelligence drawer
  dom.intelPlaceholder.style.display = 'none';
  dom.intelContent.style.display = 'block';
  renderStats(payload);
  renderSignatures(payload.tones, payload.harmonics);
  loadNotes(payload.sha256);

  if (payload.has_doa && payload.azimuth_deg !== null) {
    renderCompass(payload.azimuth_deg);
  } else {
    dom.doaCard.style.display = 'none';
  }

  // Briefing
  try {
    const res = await API.describe(payload);
    dom.summaryText.textContent = res.summary || '—';
  } catch {
    dom.summaryText.textContent = 'Acoustic debrief unavailable.';
  }

  setStatus('ready');
}

// ── File Management ───────────────────────────────────────────
function addRecording(filename, payload, audioBlob) {
  const idx = state.recordings.length;
  state.recordings.push({
    filename,
    payload,
    audioBlob,
    audioBuffer: null,
    flagged: new Set(),
    notes: '',
    bookmarks: [],
    scenarioDossier: null,
  });
  dom.caseFileCount.textContent = state.recordings.length;
  renderRecordingList();
  updateCompareDropdowns();
  return idx;
}

function renderRecordingList() {
  if (!state.recordings.length) {
    dom.recordingList.innerHTML = '<div class="empty-vault">No audio loaded</div>';
    return;
  }
  dom.recordingList.innerHTML = state.recordings.map((r, i) => `
    <div class="recording-item${state.activeRecIdx === i ? ' active' : ''}" data-idx="${i}">
      <div class="rec-name" title="${r.filename}">${r.filename}</div>
      <div class="rec-dur">${formatDur(r.payload.duration)}</div>
      <div class="rec-badge" title="${r.payload.events.length} anomalies detected">${r.payload.events.length}</div>
    </div>
  `).join('');

  dom.recordingList.querySelectorAll('.recording-item').forEach(el =>
    el.addEventListener('click', async () => {
      const idx = +el.dataset.idx;
      state.activeRecIdx = idx;
      renderRecordingList();
      const rec = state.recordings[idx];
      await renderAnalysis(rec.payload, rec.audioBlob, rec.filename);
    })
  );
}

async function processFile(file, customName) {
  const name = customName || file.name;
  setStatus('busy');
  dom.analyzingOverlay.style.display = 'flex';
  if (dom.analyzingProgressWrap) dom.analyzingProgressWrap.style.display = 'block';
  if (dom.analyzingProgressBar) dom.analyzingProgressBar.style.width = '0%';
  if (dom.analyzingChunkLabel) dom.analyzingChunkLabel.textContent = 'Extracting media…';
  if (dom.analyzingPercentLabel) dom.analyzingPercentLabel.textContent = '0%';
  dom.analyzingSub.textContent = `Extracting & triaging ${name}…`;

  try {
    let payload;
    try {
      payload = await API.analyzeStream(
        file,
        chunk => {
          const pct = Math.round((chunk.index / chunk.total) * 100);
          if (dom.analyzingProgressBar) dom.analyzingProgressBar.style.width = `${pct}%`;
          if (dom.analyzingChunkLabel) dom.analyzingChunkLabel.textContent = `Chunk ${chunk.index}/${chunk.total} (${chunk.time_range})`;
          if (dom.analyzingPercentLabel) dom.analyzingPercentLabel.textContent = `${pct}%`;
          dom.analyzingSub.textContent = `Analyzed chunk ${chunk.index}/${chunk.total} (${chunk.events_count} events, peak ${chunk.peak_db} dB)`;
        },
        statusMsg => {
          dom.analyzingSub.textContent = statusMsg;
        }
      );
    } catch (streamErr) {
      console.warn('Streaming triage fallback to standard analyze:', streamErr);
      dom.analyzingSub.textContent = 'Streaming completed, fallback processing…';
      payload = await API.analyze(file);
    }

    const recIdx = addRecording(name, payload, file);
    state.activeRecIdx = recIdx;
    await renderAnalysis(payload, file, name);
  } catch (err) {
    console.error(err);
    setStatus('error');
    dom.analyzingSub.textContent = 'Error: ' + err.message;
    await new Promise(r => setTimeout(r, 2500));
  }

  dom.analyzingOverlay.style.display = 'none';
  if (dom.analyzingProgressWrap) dom.analyzingProgressWrap.style.display = 'none';
}

async function loadPreset(id, desc) {
  setStatus('busy');
  dom.analyzingOverlay.style.display = 'flex';
  dom.analyzingSub.textContent = `Ingesting preset: ${desc}…`;

  try {
    const blob = await API.sampleWav(id);
    const file = new File([blob], `${desc}.wav`, { type: 'audio/wav' });
    dom.analyzingSub.textContent = 'Forensic acoustic analysis…';
    const payload = await API.analyze(file);

    const recIdx = addRecording(file.name, payload, file);
    state.activeRecIdx = recIdx;
    await renderAnalysis(payload, file, file.name);
  } catch (err) {
    console.error(err);
    setStatus('error');
    dom.analyzingSub.textContent = 'Error: ' + err.message;
    await new Promise(r => setTimeout(r, 2500));
  }

  dom.analyzingOverlay.style.display = 'none';
}

// Drag & Drop
dom.dropZone.addEventListener('dragover', e => {
  e.preventDefault();
  dom.dropZone.classList.add('dragover');
});
dom.dropZone.addEventListener('dragleave', () => dom.dropZone.classList.remove('dragover'));
dom.dropZone.addEventListener('drop', e => {
  e.preventDefault();
  dom.dropZone.classList.remove('dragover');
  const files = e.dataTransfer.files;
  if (files.length) processFile(files[0]);
});
dom.dropZone.addEventListener('click', () => dom.fileInput.click());
dom.fileInput.addEventListener('change', e => {
  if (e.target.files.length) processFile(e.target.files[0]);
});

if (dom.btnQuickWiretap) {
  dom.btnQuickWiretap.addEventListener('click', () => loadPreset('wiretap', 'Wiretap Room Surveillance'));
}

// ── Export Courtroom Dossier Report ───────────────────────────
dom.btnExportDossier.addEventListener('click', () => {
  const rec = state.recordings[state.activeRecIdx];
  if (!rec) {
    alert('Please ingest an audio recording before exporting a dossier.');
    return;
  }

  const p = rec.payload;
  const now = new Date().toISOString();
  const flaggedEvents = p.events.filter((_, i) => rec.flagged.has(i));

  let md = `# INFUDIO EVIDENCE DOSSIER — FORENSIC ACOUSTIC REPORT\n\n`;
  md += `**Triage Date / Time:** ${now}\n`;
  md += `**Audio Case File:** \`${rec.filename}\`\n`;
  md += `**File Size:** ${formatBytes(p.file_size)}\n`;
  md += `**Cryptographic SHA-256 Hash:** \`${p.sha256}\`\n`;
  md += `**Duration:** ${formatDur(p.duration)} (${p.duration.toFixed(3)}s)\n`;
  md += `**Sample Rate:** ${p.sr} Hz\n`;
  md += `**Noise Floor / RMS:** ${p.rms_db} dB\n`;
  if (p.has_doa && p.azimuth_deg !== null) {
    md += `**Direction of Arrival:** ~${p.azimuth_deg}° from intercept axis\n`;
  }
  md += `\n---\n\n`;

  if (p.audit) {
    md += `## 1. FORENSIC INTEGRITY & TAMPERING AUDIT\n\n`;
    md += `- **Integrity Authenticity Score:** **${p.audit.integrity_score}/100**\n`;
    md += `- **Audit Verdict:** ${p.audit.verdict}\n`;
    md += `- **Clipping:** ${p.audit.clipping_count} samples (${(p.audit.clipping_ratio * 100).toFixed(2)}%)\n`;
    md += `- **DC Baseline Offset:** ${p.audit.dc_offset}\n`;
    md += `- **Detected Micro-Splices/Cuts:** ${p.audit.splices.length}\n`;
    md += `- **Abrupt Ambiance Dropouts:** ${p.audit.dropouts.length}\n\n`;
  }

  if (p.vad) {
    md += `## 2. VOICE ACTIVITY & SPEECH DETECTION\n\n`;
    md += `- **Total Dialogue Time:** ${p.vad.total_speech_seconds.toFixed(2)} s (${(p.vad.speech_ratio * 100).toFixed(1)}% of recording)\n`;
    md += `- **Detected Speech Segments:** ${p.vad.segments.length}\n`;
    if (p.vad.segments.length) {
      md += `\n| Start | End | Duration | RMS Level | Confidence |\n| :--- | :--- | :--- | :--- | :--- |\n`;
      p.vad.segments.forEach(s => {
        md += `| ${formatTS(s.start)} | ${formatTS(s.end)} | ${s.duration.toFixed(2)}s | ${s.mean_db} dB | ${(s.confidence * 100).toFixed(0)}% |\n`;
      });
    }
    md += `\n`;
  }

  // Evidence Bookmarks
  const bookmarks = rec.bookmarks || [];
  if (bookmarks.length) {
    md += `## 3. INVESTIGATOR TIMELINE BOOKMARKS (${bookmarks.length})\n\n`;
    md += `| Timestamp | Description |\n`;
    md += `| :--- | :--- |\n`;
    bookmarks.forEach(b => {
      md += `| **${formatTS(b.time)}** | ${b.label} |\n`;
    });
    md += `\n`;
  }

  // Scenario Reconstruction
  if (rec.scenarioDossier) {
    const sc = rec.scenarioDossier;
    md += `## 4. INVESTIGATIVE SCENARIO RECONSTRUCTION\n\n`;
    md += `*Synthesis Engine: \`${sc.engine_used || 'rule_engine'}\`*\n\n`;
    md += `### Executive Incident Summary\n`;
    md += `${sc.executive_summary}\n\n`;
    md += `### Primary Investigative Hypothesis\n`;
    md += `> **${sc.primary_hypothesis}**\n\n`;
    if (sc.alternative_hypotheses && sc.alternative_hypotheses.length) {
      md += `### Alternative Hypotheses & Explanations\n`;
      sc.alternative_hypotheses.forEach(a => { md += `- ${a}\n`; });
      md += `\n`;
    }
    if (sc.chronological_ledger && sc.chronological_ledger.length) {
      md += `### Chronological Physical Action Ledger\n`;
      md += `| Time | Sound Profile | Probable Physical Action | Confidence |\n`;
      md += `| :--- | :--- | :--- | :--- |\n`;
      sc.chronological_ledger.forEach(row => {
        md += `| ${row.time_str} | **${row.sound_label}** | ${row.deduced_action} | ${row.confidence_pct}% |\n`;
      });
      md += `\n`;
    }
    if (sc.investigative_leads && sc.investigative_leads.length) {
      md += `### Recommended Actionable Inquiries\n`;
      sc.investigative_leads.forEach(l => { md += `- [ ] ${l}\n`; });
      md += `\n`;
    }
  }

  md += `## 5. INVESTIGATOR CASE NOTES\n\n`;
  md += (rec.notes ? rec.notes : `*No case notes recorded.*`) + `\n\n`;

  md += `## 6. FORENSIC ACOUSTIC DEBRIEF\n\n`;
  md += `> ${dom.summaryText.textContent || 'No debrief generated.'}\n\n`;

  md += `## 7. KEY FLAGGED EVIDENCE (${flaggedEvents.length})\n\n`;
  if (!flaggedEvents.length) {
    md += `*No critical moments flagged by the investigator.*\n\n`;
  } else {
    md += `| Timestamp | Physical Identification | Category | Duration | Deviation (Boost) | Peak Level | Statistical Novelty |\n`;
    md += `| :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n`;
    flaggedEvents.forEach(ev => {
      const soundId = ev.primary_interpretation || 'Unknown Sound';
      md += `| **${formatTS(ev.start)}** | **${soundId}** | ${ev.kind.toUpperCase()} | ${ev.duration.toFixed(3)}s | **+${ev.loudness_boost_db} dB** | ${ev.peak_loudness_db} dB | ${ev.novelty.toFixed(4)} |\n`;
    });
    md += `\n`;
  }

  md += `## 8. ENVIRONMENTAL ACOUSTIC FINGERPRINTS\n\n`;
  if (p.harmonics && p.harmonics.length) {
    md += `**Detected Harmonic Motor/Mains Signatures:**\n`;
    p.harmonics.forEach(h => {
      const ovs = h.harmonics.map(f => `${f.toFixed(1)} Hz`).join(', ');
      md += `- Fundamental $f_0$: **${h.f0_hz.toFixed(1)} Hz** (${h.level_db.toFixed(1)} dB) with overtones at [${ovs}]\n`;
    });
    md += `\n`;
  }
  if (p.tones && p.tones.length) {
    md += `**Persistent Ambient Tones:**\n`;
    p.tones.forEach(t => {
      md += `- ${t.freq_hz.toFixed(1)} Hz at ${t.level_db.toFixed(1)} dB (stability ${t.stability.toFixed(3)}, band: ${t.band})\n`;
    });
    md += `\n`;
  }
  if (!p.tones.length && !p.harmonics.length) {
    md += `*No persistent stationary tones detected.*\n\n`;
  }

  md += `## 9. COMPLETE CHRONOLOGICAL EVENT LEDGER (${p.events.length} Anomalies)\n\n`;
  md += `| # | Timestamp | Sound Identification | Type | Peak (dB) | Boost (dB) | Novelty | Dominant Bands | Flagged |\n`;
  md += `| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n`;
  p.events.forEach((ev, i) => {
    const isFl = rec.flagged.has(i) ? '★ YES' : '—';
    const bands = ev.dominant_bands.map(([b, z]) => `${b}(${z}σ)`).join(' ');
    const soundId = ev.primary_interpretation || ev.kind;
    md += `| ${i + 1} | ${formatTS(ev.start)} | **${soundId}** | ${ev.kind} | ${ev.peak_loudness_db} | +${ev.loudness_boost_db} | ${ev.novelty.toFixed(4)} | ${bands || '—'} | ${isFl} |\n`;
  });

  md += `\n---\n*Generated by Infudio Audio Intelligence Toolkit — Forensic Evidence Report*`;

  const blob = new Blob([md], { type: 'text/markdown;charset=utf-8' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `Infudio-Case-Dossier-${rec.filename.replace(/\.[^/.]+$/, '')}.md`;
  a.click();
  URL.revokeObjectURL(a.href);
});

// ── Comparison Lab Controller ─────────────────────────────────
function updateCompareDropdowns() {
  const options = state.recordings.map((r, i) => `<option value="${i}">${r.filename}</option>`).join('');
  dom.cmpSelect1.innerHTML = options || '<option value="">(Ingest a recording first)</option>';
  dom.cmpSelect2.innerHTML = options || '<option value="">(Ingest a recording first)</option>';
  if (state.recordings.length > 1) {
    dom.cmpSelect2.selectedIndex = 1;
  }
}

dom.btnRunCompare.addEventListener('click', async () => {
  let file1 = null, file2 = null;

  if (dom.cmpFile1.files.length) {
    file1 = dom.cmpFile1.files[0];
  } else if (dom.cmpSelect1.value !== '') {
    const r1 = state.recordings[parseInt(dom.cmpSelect1.value)];
    if (r1) file1 = new File([r1.audioBlob], r1.filename, { type: 'audio/wav' });
  }

  if (dom.cmpFile2.files.length) {
    file2 = dom.cmpFile2.files[0];
  } else if (dom.cmpSelect2.value !== '') {
    const r2 = state.recordings[parseInt(dom.cmpSelect2.value)];
    if (r2) file2 = new File([r2.audioBlob], r2.filename, { type: 'audio/wav' });
  }

  if (!file1 || !file2) {
    alert('Please select or upload two audio recordings to compare.');
    return;
  }

  dom.btnRunCompare.disabled = true;
  dom.btnRunCompare.textContent = 'RUNNING CROSS-CORRELATION…';

  try {
    const res = await API.compare(file1, file2);
    dom.cmpVerdictBanner.textContent = `VERDICT: ${res.verdict}`;
    dom.cmpSimIndex.textContent = `${res.similarity_index}%`;
    dom.cmpTimeOffset.textContent = `${(res.time_offset_seconds * 1000).toFixed(1)} ms`;
    dom.cmpRmsDelta.textContent = `${res.rms_delta_db > 0 ? '+' : ''}${res.rms_delta_db} dB`;

    let tonesHtml = '';
    if (res.shared_tones && res.shared_tones.length) {
      tonesHtml += `<div style="font-family:var(--font-mono);font-size:10px;color:var(--cyan);margin-top:6px;">Shared Tones: ${res.shared_tones.map(t => Math.round(t) + 'Hz').join(', ')}</div>`;
    }
    if (res.new_tones_in_file2 && res.new_tones_in_file2.length) {
      tonesHtml += `<div style="font-family:var(--font-mono);font-size:10px;color:var(--amber);margin-top:4px;">New Tones in Recording 2: ${res.new_tones_in_file2.map(t => Math.round(t) + 'Hz').join(', ')}</div>`;
    }
    dom.cmpTonesAnalysis.innerHTML = tonesHtml;
    dom.compareResults.style.display = 'flex';
  } catch (err) {
    alert('Comparison failed: ' + err.message);
  } finally {
    dom.btnRunCompare.disabled = false;
    dom.btnRunCompare.textContent = '⚡ RUN FORENSIC COMPARISON';
  }
});

// ── Live Intercept Surveillance ───────────────────────────────
dom.btnLiveMonitor.addEventListener('click', startLiveSurveillance);
dom.btnCloseLive.addEventListener('click', stopLiveSurveillance);
dom.btnLiveCancel.addEventListener('click', stopLiveSurveillance);

async function startLiveSurveillance() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    state.live.stream = stream;
    state.live.active = true;
    state.live.chunks = [];
    state.live.startTime = Date.now();

    dom.liveMonitorOverlay.style.display = 'flex';

    const audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    const source = audioCtx.createMediaStreamSource(stream);
    const analyser = audioCtx.createAnalyser();
    analyser.fftSize = 512;
    source.connect(analyser);

    state.live.audioCtx = audioCtx;
    state.live.analyser = analyser;

    let mimeType = 'audio/webm';
    if (!MediaRecorder.isTypeSupported('audio/webm')) {
      mimeType = MediaRecorder.isTypeSupported('audio/ogg') ? 'audio/ogg' : '';
    }
    const recOptions = mimeType ? { mimeType } : {};
    const recorder = new MediaRecorder(stream, recOptions);
    recorder.ondataavailable = e => { if (e.data.size > 0) state.live.chunks.push(e.data); };
    recorder.start(500);
    state.live.recorder = recorder;

    state.live.timerId = setInterval(() => {
      const elapsed = (Date.now() - state.live.startTime) / 1000;
      const m = Math.floor(elapsed / 60);
      const s = Math.floor(elapsed % 60);
      const ms = Math.floor((elapsed % 1) * 10);
      dom.liveTimer.textContent = `${pad(m)}:${pad(s)}.${ms}`;
    }, 100);

    drawLiveMeter();
  } catch (err) {
    alert('Microphone access denied: ' + err.message);
  }
}

function drawLiveMeter() {
  if (!state.live.active || !state.live.analyser) return;
  const canvas = dom.liveCanvas;
  const dpr = window.devicePixelRatio || 1;
  canvas.width = canvas.offsetWidth * dpr;
  canvas.height = canvas.offsetHeight * dpr;
  const ctx = canvas.getContext('2d');
  ctx.scale(dpr, dpr);
  const W = canvas.offsetWidth, H = canvas.offsetHeight;

  const buffer = new Float32Array(state.live.analyser.fftSize);
  state.live.analyser.getFloatTimeDomainData(buffer);

  let sum = 0;
  for (let i = 0; i < buffer.length; i++) sum += buffer[i] * buffer[i];
  const rms = Math.sqrt(sum / buffer.length);
  const db = 20 * Math.log10(rms + 1e-6);
  dom.liveDb.textContent = `${db.toFixed(1)} dB RMS`;

  ctx.fillStyle = '#05070c';
  ctx.fillRect(0, 0, W, H);

  ctx.strokeStyle = db > -18 ? '#f59e0b' : '#00f0ff';
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  const sliceW = W / buffer.length;
  let x = 0;
  for (let i = 0; i < buffer.length; i++) {
    const v = buffer[i];
    const y = (v + 1) / 2 * H;
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
    x += sliceW;
  }
  ctx.stroke();

  requestAnimationFrame(drawLiveMeter);
}

function stopLiveSurveillance() {
  state.live.active = false;
  if (state.live.timerId) clearInterval(state.live.timerId);
  if (state.live.stream) {
    state.live.stream.getTracks().forEach(t => t.stop());
    state.live.stream = null;
  }
  if (state.live.audioCtx) {
    state.live.audioCtx.close().catch(() => {});
    state.live.audioCtx = null;
  }
  if (state.live.recorder && state.live.recorder.state !== 'inactive') {
    state.live.recorder.stop();
  }
  dom.liveMonitorOverlay.style.display = 'none';
}

dom.btnLiveCapture.addEventListener('click', async () => {
  if (!state.live.recorder) return;
  state.live.recorder.onstop = async () => {
    const blob = new Blob(state.live.chunks, { type: state.live.recorder.mimeType || 'audio/webm' });
    stopLiveSurveillance();
    const timestamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
    const file = new File([blob], `live_take_${timestamp}.webm`, { type: blob.type });
    await processFile(file);
  };
  state.live.recorder.stop();
});

// ── Sidebar Rail Toggles ──────────────────────────────────────
if (dom.btnToggleLeftRail && dom.leftRail) {
  dom.btnToggleLeftRail.addEventListener('click', () => {
    const isCollapsed = dom.leftRail.classList.toggle('collapsed');
    dom.btnToggleLeftRail.classList.toggle('collapsed', isCollapsed);
  });
}
if (dom.btnToggleRightRail && dom.rightRail) {
  dom.btnToggleRightRail.addEventListener('click', () => {
    const isCollapsed = dom.rightRail.classList.toggle('collapsed');
    dom.btnToggleRightRail.classList.toggle('collapsed', isCollapsed);
  });
}

// ── Evidence Vault Search Filter ──────────────────────────────
if (dom.vaultSearchInput && dom.recordingList) {
  dom.vaultSearchInput.addEventListener('input', () => {
    const q = dom.vaultSearchInput.value.toLowerCase().trim();
    dom.recordingList.querySelectorAll('.recording-item').forEach(item => {
      const txt = item.textContent.toLowerCase();
      item.style.display = txt.includes(q) ? 'flex' : 'none';
    });
  });
}

// ── Reactive Studio VU Level Meter ───────────────────────────
function updateVuMeters() {
  if (dom.audioPlayer && !dom.audioPlayer.paused && dom.vuMeterL && dom.vuMeterR) {
    const vol = dom.audioPlayer.volume || 1;
    const t = Date.now();
    const lVal = Math.min(98, Math.max(6, (Math.sin(t / 90) * 0.4 + 0.6) * vol * 92));
    const rVal = Math.min(98, Math.max(6, (Math.cos(t / 120) * 0.4 + 0.6) * vol * 88));
    dom.vuMeterL.style.width = `${lVal.toFixed(0)}%`;
    dom.vuMeterR.style.width = `${rVal.toFixed(0)}%`;
    requestAnimationFrame(updateVuMeters);
  } else if (dom.vuMeterL && dom.vuMeterR) {
    dom.vuMeterL.style.width = '4%';
    dom.vuMeterR.style.width = '4%';
  }
}
dom.audioPlayer.addEventListener('play', () => requestAnimationFrame(updateVuMeters));
dom.audioPlayer.addEventListener('pause', () => {
  if (dom.vuMeterL) dom.vuMeterL.style.width = '4%';
  if (dom.vuMeterR) dom.vuMeterR.style.width = '4%';
});

// ── Initialization ───────────────────────────────────────────
async function initApp() {
  setStatus('');
  try {
    await API.health();
    setStatus('ready');
  } catch {
    setStatus('error');
  }

  try {
    const list = await API.presets();
    if (list && list.length) {
      dom.presetList.innerHTML = list.map(p => `
        <button class="preset-btn" data-id="${p.id}" title="${p.desc}">
          ⚡ ${p.desc}
        </button>
      `).join('');

      dom.presetList.querySelectorAll('.preset-btn').forEach(btn => {
        btn.addEventListener('click', () => {
          loadPreset(btn.dataset.id, btn.getAttribute('title'));
        });
      });
    }
  } catch (err) {
    dom.presetList.innerHTML = '<div class="preset-loading">Presets offline</div>';
  }
}

document.addEventListener('DOMContentLoaded', initApp);
