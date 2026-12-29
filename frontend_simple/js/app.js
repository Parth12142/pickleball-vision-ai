import { bindScoreSetup } from './score-setup.js';
import { frameAtPlayhead, jumpToCall, setBoardInert, showRallyCalls } from './rally-calls.js';
import { clearShotView, setupShotView } from '/js/shot-view.js';

const $ = (id) => document.getElementById(id);

const input = $('clip-file');
const drop = $('clip-drop');
const canvas = $('clip-court-canvas');
const ctx = canvas.getContext('2d');
const pinInputs = [...document.querySelectorAll('#clip-pin-controls input')];
const stepPills = [...document.querySelectorAll('.step-pill')];

const PIN_COLORS = ['#3b82f6', '#93c5fd', '#f0f1f3', '#60a5fa'];
const PIN_CODES = ['P1', 'P2', 'P3', 'P4'];
const FEATURE_COLORS = {
  ball: '#3b82f6',
  players: '#60a5fa',
  bounce_3d: '#93c5fd',
  scoring: '#cbd5e1',
  render: '#94a3b8',
  court: '#64748b',
  init: '#475569',
  other: '#52525b',
};

let selected = null;
let selectedDuration = null;
let clip = null;
let points = [];
let suggestedPoints = [];
let frame = null;
let saved = false;
let dragIndex = null;
let hoverIndex = null;
let busy = false;
let scoreReview = null;
let padLeftPx = 0;
let totalViewportWidth = 1280;
let lastPreflight = null;
let ingestInfo = null;
let ingestWarning = null;

// Elapsed timer (includes queue time, updates once per second, freezes when result is ready)
let elapsedTimer = null;
let elapsedStartMs = null;
let lastElapsedSeconds = null;

const opening = bindScoreSetup($('clip-opening-options'), [
  $('clip-analyze'),
  $('clip-run-unsaved'),
]);

function formatDuration(seconds) {
  if (seconds == null || !Number.isFinite(Number(seconds))) return '—';
  const s = Math.max(0, Number(seconds));
  if (s >= 60) {
    const m = Math.floor(s / 60);
    const rem = s - m * 60;
    return `${m}m ${rem.toFixed(1).padStart(4, '0')}s`;
  }
  return s >= 10 ? `${s.toFixed(1)}s` : `${s.toFixed(2)}s`;
}

function formatClock(seconds) {
  const total = Math.max(0, Math.floor(Number(seconds) || 0));
  const m = Math.floor(total / 60);
  const s = String(total % 60).padStart(2, '0');
  return `${m}:${s}`;
}

function formatCompletedStamp(stamp) {
  if (!stamp || typeof stamp !== 'string') return '';
  const match = stamp.match(/^(\d{4})-(\d{2})-(\d{2})[ T](\d{2}:\d{2}:\d{2})/);
  if (!match) return `Completed ${stamp}`;
  const [, , month, day, clock] = match;
  const months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
  return `Completed ${months[Number(month) - 1] || month} ${Number(day)} · ${clock}`;
}

function showError(message = '') {
  const el = $('clip-error');
  el.textContent = message;
  el.hidden = !message;
}

function showStep(id) {
  if (id !== 'step-result') clearShotView();
  for (const sectionId of ['step-upload', 'step-setup', 'step-progress', 'step-result']) {
    $(sectionId).hidden = sectionId !== id;
  }
  for (const pill of stepPills) {
    pill.classList.toggle('active', pill.dataset.step === id);
  }
  if (id === 'step-setup') {
    requestAnimationFrame(draw);
  }
}

function startElapsedTimer() {
  clearElapsedTimer();
  elapsedStartMs = Date.now();
  lastElapsedSeconds = 0;
  $('clip-elapsed-timer').textContent = '0:00';
  elapsedTimer = setInterval(() => {
    const secs = Math.floor((Date.now() - elapsedStartMs) / 1000);
    lastElapsedSeconds = secs;
    $('clip-elapsed-timer').textContent = formatClock(secs);
  }, 1000);
}

function freezeElapsedTimer() {
  if (elapsedStartMs !== null) {
    lastElapsedSeconds = Math.max(0, (Date.now() - elapsedStartMs) / 1000);
    $('clip-elapsed-timer').textContent = formatClock(lastElapsedSeconds);
  }
  if (elapsedTimer !== null) {
    clearInterval(elapsedTimer);
    elapsedTimer = null;
  }
}

function clearElapsedTimer() {
  if (elapsedTimer !== null) {
    clearInterval(elapsedTimer);
    elapsedTimer = null;
  }
  elapsedStartMs = null;
  lastElapsedSeconds = null;
}

function deriveStageLabel(statusText = '', queued = false) {
  const text = String(statusText || '').toLowerCase();
  if (queued || text.includes('queued')) return 'Queued';
  if (text.includes('stage 4') || text.includes('render')) return 'Rendering';
  if (text.includes('stage 3') || text.includes('scoring') || text.includes('checking rallies')) return 'Scoring';
  if (text.includes('stage 2') || text.includes('tracking')) return 'Tracking';
  if (text.includes('stage 1') || text.includes('initializing') || text.includes('saving') || text.includes('starting')) return 'Initializing';
  if (text.includes('upload') || text.includes('converting')) return 'Uploading';
  if (text.includes('completed')) return 'Complete';
  return 'Processing';
}

function setProgress(statusText, percent, extra = {}) {
  const pct = Math.max(0, Math.min(100, Number(percent) || 0));
  const stage = extra.stage || deriveStageLabel(statusText, Boolean(extra.queued));
  $('progress-title').textContent = stage;
  $('clip-status-detail').textContent = statusText || `${stage}…`;
  $('clip-progress-bar').setAttribute('aria-valuenow', String(Math.round(pct)));
  $('clip-progress-fill').style.width = `${pct}%`;
  $('clip-progress-pct').textContent = `${Math.round(pct)}%`;

  const framesEl = $('clip-progress-frames');
  if (extra.current_frame > 0 && extra.total_frames > 0) {
    framesEl.textContent = `Frame ${extra.current_frame} / ${extra.total_frames}`;
  } else {
    framesEl.textContent = '';
  }
}

function readLocalVideoDuration(file) {
  return new Promise((resolve) => {
    const temp = document.createElement('video');
    temp.preload = 'metadata';
    const url = URL.createObjectURL(file);
    let settled = false;
    const done = (val) => {
      if (settled) return;
      settled = true;
      URL.revokeObjectURL(url);
      temp.removeAttribute('src');
      temp.load();
      resolve(val);
    };
    temp.onloadedmetadata = () => done(Number.isFinite(temp.duration) ? temp.duration : null);
    temp.onerror = () => done(null);
    temp.src = url;
  });
}

function renderSelectedMeta() {
  if (!selected) return;
  $('clip-filename').textContent = selected.name;
  const parts = [`${(selected.size / 1_000_000).toFixed(1)} MB`];
  if (selectedDuration != null) {
    parts.unshift(formatDuration(selectedDuration));
  }
  $('clip-file-details').textContent = parts.join(' · ');
}

async function choose(file) {
  showError();
  if (!file) return;
  if (!/\.(mp4|mov|webm)$/i.test(file.name) || !file.size || file.size > 100_000_000) {
    selected = null;
    selectedDuration = null;
    input.value = '';
    $('clip-submit').disabled = true;
    $('clip-selected').hidden = true;
    showError('Choose an MP4, MOV, or WebM video up to 100 MB.');
    return;
  }
  selected = file;
  selectedDuration = null;
  renderSelectedMeta();
  $('clip-selected').hidden = false;
  $('clip-submit').disabled = false;

  const duration = await readLocalVideoDuration(file);
  if (selected === file && duration != null) {
    selectedDuration = duration;
    renderSelectedMeta();
  }
}

function renderTimingDetails(timing) {
  const details = $('timing-details');
  const serverStat = $('clip-result-server-time');
  const elapsedStat = $('clip-result-elapsed');

  elapsedStat.textContent = lastElapsedSeconds != null
    ? formatDuration(lastElapsedSeconds)
    : '—';

  if (!timing || (timing.total_s == null && !timing.features?.length && timing.last_rerender_s == null)) {
    serverStat.textContent = '—';
    details.hidden = true;
    return;
  }

  serverStat.textContent = timing.total_s != null
    ? timing.total_s.toFixed(2) + ' s'
    : (timing.last_rerender_s != null ? formatDuration(timing.last_rerender_s) : '—');

  const subParts = [];
  if (timing.clip_duration_s != null) subParts.push(`${formatDuration(timing.clip_duration_s)} clip`);
  if (timing.processing_fps != null) subParts.push(`${Number(timing.processing_fps).toFixed(1)} fps`);
  if (timing.inference_device) subParts.push(String(timing.inference_device).toUpperCase());
  $('clip-timing-sub').textContent = subParts.join(' · ');
  $('clip-timing-completed').textContent = formatCompletedStamp(timing.completed_at);

  const rerenderEl = $('clip-timing-rerender');
  if (timing.last_rerender_s != null) {
    rerenderEl.textContent = `Score re-render: ${formatDuration(timing.last_rerender_s)}`;
    rerenderEl.hidden = false;
  } else {
    rerenderEl.textContent = '';
    rerenderEl.hidden = true;
  }

  const bar = $('clip-timing-bar');
  const rows = $('clip-timing-list');
  bar.replaceChildren();
  rows.replaceChildren();

  const features = Array.isArray(timing.features) ? timing.features : [];
  bar.hidden = features.length === 0;

  for (const feat of features) {
    const color = FEATURE_COLORS[feat.key] || FEATURE_COLORS.other;
    if (feat.pct > 0) {
      const seg = document.createElement('span');
      seg.className = 'timing-seg';
      seg.style.width = `${Math.max(1.2, feat.pct)}%`;
      seg.style.backgroundColor = color;
      seg.title = `${feat.label}: ${formatDuration(feat.seconds)} (${feat.pct}%)`;
      bar.appendChild(seg);
    }

    const row = document.createElement('div');
    row.className = 'timing-row';

    const left = document.createElement('div');
    left.className = 'timing-row-label';
    const swatch = document.createElement('span');
    swatch.className = 'timing-swatch';
    swatch.style.backgroundColor = color;
    const name = document.createElement('span');
    name.textContent = feat.label;
    left.append(swatch, name);

    const right = document.createElement('div');
    right.className = 'timing-row-metrics';
    if (feat.ms_per_frame != null) {
      const perFrame = document.createElement('span');
      perFrame.className = 'muted small';
      perFrame.textContent = `${feat.ms_per_frame} ms/f`;
      right.appendChild(perFrame);
    }
    const dur = document.createElement('strong');
    dur.textContent = formatDuration(feat.seconds);
    const pct = document.createElement('span');
    pct.className = 'timing-pct';
    pct.textContent = `${Math.round(feat.pct)}%`;
    right.append(dur, pct);

    row.append(left, right);
    rows.appendChild(row);
  }

  const noteEl = $('clip-timing-note');
  const notes = [];
  if (timing.detection_cache_hits) {
    notes.push(`Reused model results for ${timing.detection_cache_hits} matching images, including crops.`);
  }
  if (timing.reused_review_s != null) {
    notes.push(`Restored from saved review in ${formatDuration(timing.reused_review_s)}. Original stage timings shown above.`);
  } else if (timing.partial && features.length) {
    notes.push('Perception timings from saved telemetry; scoring and render timings are recorded on new runs.');
  }
  noteEl.textContent = notes.join(' ');
  noteEl.hidden = notes.length === 0;

  details.hidden = false;
}

function mergeIngestPreflight(preflight) {
  const base = preflight && typeof preflight === 'object' ? preflight : null;
  const warnings = base && Array.isArray(base.warnings) ? [...base.warnings] : [];
  const tips = base && Array.isArray(base.tips) ? [...base.tips] : [];
  if (ingestWarning && !warnings.includes(ingestWarning)) {
    warnings.unshift(ingestWarning);
  } else if (ingestInfo && ingestInfo.mode && ingestInfo.mode.startsWith('cfr_')) {
    const tip = `Converted WebM to ${ingestInfo.output_fps} FPS MP4 for playback and tracking.`;
    if (!tips.includes(tip)) tips.unshift(tip);
  }
  if (!base && !warnings.length && !tips.length) return null;
  return {
    ...(base || {}),
    status: warnings.length > 0 ? 'warn' : (base ? base.status : 'ok'),
    warnings,
    tips,
  };
}

function renderPreflight(preflight) {
  const el = $('clip-preflight');
  if (!preflight || typeof preflight !== 'object') {
    el.replaceChildren();
    el.className = 'preflight';
    el.hidden = true;
    return;
  }
  const warnings = Array.isArray(preflight.warnings) ? preflight.warnings.filter(Boolean) : [];
  const tips = Array.isArray(preflight.tips) ? preflight.tips.filter(Boolean) : [];
  const isWarn = preflight.status === 'warn' || warnings.length > 0;
  if (!isWarn && !tips.length) {
    el.hidden = true;
    return;
  }
  el.className = `preflight ${isWarn ? 'warn' : ''}`;
  const title = document.createElement('strong');
  title.textContent = isWarn ? 'Framing check warning' : 'Clip note';
  const nodes = [title];
  if (warnings.length || tips.length) {
    const ul = document.createElement('ul');
    for (const msg of [...warnings, ...tips]) {
      const li = document.createElement('li');
      li.textContent = String(msg);
      ul.appendChild(li);
    }
    nodes.push(ul);
  }
  el.replaceChildren(...nodes);
  el.hidden = false;
}

function reset() {
  clearElapsedTimer();
  selected = null;
  selectedDuration = null;
  clip = null;
  scoreReview = null;
  showRallyCalls(null);
  renderTimingDetails(null);
  frame = null;
  points = [];
  suggestedPoints = [];
  input.value = '';
  saved = false;
  lastPreflight = null;
  ingestInfo = null;
  ingestWarning = null;
  $('clip-submit').disabled = true;
  $('clip-selected').hidden = true;
  $('timing-details').open = false;
  const video = $('clip-output');
  video.pause();
  video.removeAttribute('src');
  video.load();
  opening.reset();
  renderPreflight(null);
  showError();
  showStep('step-upload');
}

async function jsonRequest(url, options) {
  const response = await fetch(url, options);
  let data;
  try {
    data = await response.json();
  } catch {
    throw new Error('The server returned an unexpected response. Please try again.');
  }
  if (!response.ok || !data.ok) {
    throw new Error(data.error || 'The server could not complete the request.');
  }
  return data;
}

function postJSON(url, body) {
  return jsonRequest(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
}

function updatePins() {
  for (const el of pinInputs) {
    if (document.activeElement !== el) {
      el.value = Math.round(points[+el.dataset.pin][+el.dataset.axis]);
    }
  }
  $('clip-calibration-status').textContent = saved
    ? 'Saved court corners'
    : 'Drag P1–P4 to match the four outside court corners';
}

function solveHomography(pts) {
  const src = [[0, 0], [20, 0], [20, 44], [0, 44]];
  const A = [];
  for (let i = 0; i < 4; i++) {
    const [u, v] = src[i];
    const [x, y] = pts[i];
    A.push([u, v, 1, 0, 0, 0, -u * x, -v * x, x]);
    A.push([0, 0, 0, u, v, 1, -u * y, -v * y, y]);
  }
  for (let col = 0; col < 8; col++) {
    let piv = col;
    for (let r = col + 1; r < 8; r++) {
      if (Math.abs(A[r][col]) > Math.abs(A[piv][col])) piv = r;
    }
    if (Math.abs(A[piv][col]) < 1e-9) return null;
    [A[col], A[piv]] = [A[piv], A[col]];
    const div = A[col][col];
    for (let k = col; k < 9; k++) A[col][k] /= div;
    for (let r = 0; r < 8; r++) {
      if (r === col) continue;
      const factor = A[r][col];
      for (let k = col; k < 9; k++) A[r][k] -= factor * A[col][k];
    }
  }
  return [A[0][8], A[1][8], A[2][8], A[3][8], A[4][8], A[5][8], A[6][8], A[7][8], 1.0];
}

function drawCourtLines(pts, pxScale) {
  const H = solveHomography(pts);
  if (!H) return;
  const proj = (u, v) => {
    const d = H[6] * u + H[7] * v + H[8];
    return [(H[0] * u + H[1] * v + H[2]) / (d || 1), (H[3] * u + H[4] * v + H[5]) / (d || 1)];
  };
  const seg = (a, b, color, width) => {
    const [x1, y1] = proj(a[0], a[1]);
    const [x2, y2] = proj(b[0], b[1]);
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.strokeStyle = color;
    ctx.lineWidth = width * pxScale;
    ctx.stroke();
  };
  seg([0, 22], [20, 22], '#3b82f6', 2.4);
  seg([0, 15], [20, 15], 'rgba(240, 241, 243, 0.72)', 1.6);
  seg([0, 29], [20, 29], 'rgba(240, 241, 243, 0.72)', 1.6);
  seg([10, 0], [10, 15], 'rgba(240, 241, 243, 0.6)', 1.4);
  seg([10, 29], [10, 44], 'rgba(240, 241, 243, 0.6)', 1.4);
}

function validPoints() {
  if (points.length !== 4 || points.some((p) => p.some((v) => !Number.isFinite(v)))) return false;
  const cross = points.map((a, i) => {
    const b = points[(i + 1) % 4];
    const c = points[(i + 2) % 4];
    return (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]);
  });
  return cross.every((v) => v > 1) || cross.every((v) => v < -1);
}

function draw() {
  if (!frame || !points.length || canvas.clientWidth === 0) return;
  const nw = frame.naturalWidth || 1280;
  const nh = frame.naturalHeight || 720;

  const minX = Math.min(...points.map((p) => p[0]));
  const maxX = Math.max(...points.map((p) => p[0]));
  padLeftPx = minX < 0 ? Math.abs(minX) + 48 : 0;
  const padRightPx = maxX > nw ? (maxX - nw) + 48 : 0;
  totalViewportWidth = nw + padLeftPx + padRightPx;

  const cssWidth = canvas.clientWidth;
  const cssHeight = Math.min(540, cssWidth * (nh / totalViewportWidth));
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.round(cssWidth * dpr);
  canvas.height = Math.round(cssHeight * dpr);
  canvas.style.height = `${cssHeight}px`;

  const scaleX = canvas.width / totalViewportWidth;
  const scaleY = canvas.height / nh;
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.fillStyle = '#0d0e10';
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  ctx.setTransform(scaleX, 0, 0, scaleY, padLeftPx * scaleX, 0);
  ctx.drawImage(frame, 0, 0, nw, nh);

  const pxScale = totalViewportWidth / cssWidth;

  ctx.beginPath();
  points.forEach((p, i) => (i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1])));
  ctx.closePath();
  ctx.fillStyle = 'rgba(59, 130, 246, 0.16)';
  ctx.fill();

  if (validPoints()) drawCourtLines(points, pxScale);

  ctx.beginPath();
  points.forEach((p, i) => (i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1])));
  ctx.closePath();
  ctx.strokeStyle = '#f0f1f3';
  ctx.lineWidth = 2.2 * pxScale;
  ctx.stroke();

  points.forEach(([x, y], i) => {
    const active = dragIndex === i || hoverIndex === i;
    const pinR = (active ? 10 : 8.5) * pxScale;

    ctx.beginPath();
    ctx.arc(x, y, pinR + 4 * pxScale, 0, Math.PI * 2);
    ctx.fillStyle = 'rgba(20, 21, 23, 0.65)';
    ctx.fill();

    ctx.beginPath();
    ctx.arc(x, y, pinR, 0, Math.PI * 2);
    ctx.fillStyle = PIN_COLORS[i];
    ctx.fill();
    ctx.strokeStyle = '#141517';
    ctx.lineWidth = 2 * pxScale;
    ctx.stroke();

    const label = PIN_CODES[i];
    const badgeY = i < 2 ? y - 20 * pxScale : y + 21 * pxScale;
    ctx.font = `600 ${Math.round(11 * pxScale)}px system-ui, sans-serif`;
    const bw = ctx.measureText(label).width + 12 * pxScale;
    const bh = 18 * pxScale;
    ctx.fillStyle = 'rgba(20, 21, 23, 0.9)';
    ctx.fillRect(x - bw / 2, badgeY - bh / 2, bw, bh);
    ctx.strokeStyle = PIN_COLORS[i];
    ctx.lineWidth = 1.2 * pxScale;
    ctx.strokeRect(x - bw / 2, badgeY - bh / 2, bw, bh);
    ctx.fillStyle = '#f0f1f3';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(label, x, badgeY);
  });
}

function nativePointer(event) {
  const rect = canvas.getBoundingClientRect();
  const nh = frame ? frame.naturalHeight : 720;
  return [
    ((event.clientX - rect.left) * totalViewportWidth) / rect.width - padLeftPx,
    ((event.clientY - rect.top) * nh) / rect.height,
  ];
}

async function loadCourt() {
  const calibration = await jsonRequest(`/api/court-calibration?clip=${encodeURIComponent(clip)}`);
  if (!Array.isArray(calibration.corners_px) || calibration.corners_px.length !== 4) {
    throw new Error('Court positions could not be loaded.');
  }
  points = calibration.corners_px.map((p) => [Math.round(Number(p[0])), Math.round(Number(p[1]))]);
  suggestedPoints = points.map((p) => [...p]);
  saved = Boolean(calibration.is_saved);
  frame = await new Promise((resolve, reject) => {
    const image = new Image();
    image.onload = () => resolve(image);
    image.onerror = () => reject(new Error('The first frame could not be loaded. Please try another clip.'));
    image.src = `/api/frame0?clip=${encodeURIComponent(clip)}&t=${Date.now()}`;
  });
  updatePins();
  lastPreflight = calibration.preflight || null;
  renderPreflight(mergeIngestPreflight(lastPreflight));
  showStep('step-setup');
}

async function pollResult(onProgress = setProgress) {
  while (true) {
    const status = await jsonRequest(`/api/pipeline-status?clip=${encodeURIComponent(clip)}`);
    if (status.clip !== clip) {
      throw new Error('This analysis is no longer available. Please try again.');
    }
    onProgress(status.status || 'Processing…', status.progress_pct, status);
    if (status.error) throw new Error(status.error);
    if (!status.running) {
      if (status.result) return status.result;
      throw new Error('Analysis ended without a result. Please try again.');
    }
    await new Promise((resolve) => setTimeout(resolve, 1500));
  }
}

function formatTeamLabel(team) {
  if (team === 'A' || team === 'near') return 'Team A (Near)';
  if (team === 'B' || team === 'far') return 'Team B (Far)';
  return team || 'unknown team';
}

function showScoreReview(review) {
  scoreReview = review;
  showRallyCalls(review, formatTeamLabel, {
    onConfirmCall: saveCall,
    onSaveBoard: saveBoard,
    onPreviewBoard: previewBoard,
  });
}

async function previewBoard(payload) {
  if (!scoreReview) throw new Error('No score review loaded.');
  return postJSON('/api/score-review-preview', {
    clip,
    revision: scoreReview.revision,
    ...payload,
  });
}

async function saveBoard(payload, options = {}) {
  if (busy || !scoreReview) return;
  const status = $('clip-call-status');
  busy = true;
  $('clip-output').pause();
  setBoardInert(true);
  status.textContent = 'Saving changes and re-rendering video…';
  try {
    await postJSON('/api/score-review', {
      clip,
      revision: scoreReview.revision,
      ...payload,
    });
    const result = await pollResult((message) => { status.textContent = message; });
    showResult(result, { preserveElapsed: true });
    const next = $('clip-calls').querySelector('[aria-current="step"]');
    if (!next && Number.isInteger(options.focusFrame)) jumpToCall(options.focusFrame);
    status.textContent = result.correction_export?.status === 'failed'
      ? 'Score saved. The correction frames could not be exported.'
      : 'Changes saved. Scoreboard and video updated.';
    if (next) status.textContent += ` Ready for ${next.getAttribute('aria-label')}.`;
  } catch (err) {
    status.textContent = err.message;
  } finally {
    setBoardInert(false);
    busy = false;
  }
}

async function saveCall(event, change, legalServeFrame = null) {
  if (busy || !scoreReview) return;
  const status = $('clip-call-status');
  const events = scoreReview.events.flatMap((row) => {
    if (row.frame_idx === legalServeFrame && event.same_rally_review_frame === legalServeFrame) return [];
    const savedRow = {
      frame_idx: row.frame_idx,
      original_frame_idx: row.frame_idx,
      winner_team: row.winner_team,
      reason: row.reason,
    };
    if (row.frame_idx !== event.frame_idx) return [savedRow];
    return change ? [{ ...savedRow, ...change }] : [];
  });
  busy = true;
  $('clip-output').pause();
  setBoardInert(true);
  status.textContent = 'Saving call and updating video…';
  try {
    await postJSON('/api/score-review', {
      clip,
      revision: scoreReview.revision,
      events,
      starting_state: scoreReview.starting_state,
    });
    const result = await pollResult((message) => { status.textContent = message; });
    showResult(result, { preserveElapsed: true });
    const next = $('clip-calls').querySelector('[aria-current="step"]');
    if (!next) jumpToCall(change?.frame_idx ?? event.frame_idx);
    status.textContent = change?.confirm
      ? 'Call confirmed. Score and video saved.'
      : change
        ? 'Correction saved. Scoreboard and video updated.'
        : 'Call removed. Score recalculated.';
    if (next) status.textContent += ` Ready for ${next.getAttribute('aria-label')}.`;
    if (result.correction_export?.status === 'failed') {
      status.textContent += ' The correction frames could not be exported.';
    }
  } catch (err) {
    status.textContent = err.message;
  } finally {
    setBoardInert(false);
    busy = false;
  }
}

async function getSavedReview(name) {
  const data = await jsonRequest(`/api/score-review?clip=${encodeURIComponent(name)}`, { cache: 'no-store' });
  return data.result;
}

function showResult(result, { preserveElapsed = false } = {}) {
  if (!preserveElapsed) freezeElapsedTimer();
  if (!result.preview_url || !result.telemetry_url || !result.score_review_url) {
    throw new Error('The server did not return all broadcast result files.');
  }
  $('clip-call-status').textContent = '';
  const fresh = `${result.preview_url}${result.preview_url.includes('?') ? '&' : '?'}t=${Date.now()}`;
  const video = $('clip-output');
  video.src = fresh;
  video.load();
  $('clip-download-video').href = fresh;
  $('clip-download-data').href = result.telemetry_url;
  $('clip-download-score').href = result.score_review_url;

  $('clip-result-score').textContent = result.score_pending_review
    ? `${result.score_call} · Provisional`
    : (result.score_call || 'SCORE REVIEW');
  $('clip-result-frames').textContent = result.frames_processed ?? '—';
  $('clip-result-ball').textContent = result.ball_detect_pct == null ? '—' : `${result.ball_detect_pct}%`;

  renderTimingDetails(result.processing_timing || null);

  const warning = $('clip-truncation-warning');
  warning.hidden = !result.truncated;
  warning.textContent = result.truncated
    ? `This result covers only the first ${result.frames_processed} frames. The video and score timeline end at the frame limit.`
    : '';

  const outcomes = Array.isArray(result.suggested_outcomes) && result.suggested_outcomes.length
    ? result.suggested_outcomes
    : (result.suggested_outcome ? [result.suggested_outcome] : []);
  const noRally = result.score_call === 'No rally';
  const outcomeEl = $('clip-result-outcome');
  const outcomeText = noRally || result.review
    ? ''
    : outcomes.length
      ? outcomes.map((o) => {
        const status = o.state === 'RALLY_SUPERSEDED_BY_REVIEW'
          ? 'Superseded'
          : (o.winner_team ? formatTeamLabel(o.winner_team) : 'Review pending');
        return `${status} · ${(o.reason || 'reason unavailable').replace(/_/g, ' ')} (frame ${o.frame_idx ?? '—'})`;
      }).join(' | ')
      : '';
  outcomeEl.textContent = outcomeText;
  outcomeEl.hidden = !outcomeText;

  showStep('step-result');
  showScoreReview(noRally ? null : result.review);
  setupShotView(result, jumpToCall, frameAtPlayhead, formatDuration);
  if (!noRally && !result.review) {
    getSavedReview(result.clip).then((savedResult) => {
      if (clip === result.clip) {
        if (savedResult.processing_timing) renderTimingDetails(savedResult.processing_timing);
        showScoreReview(savedResult.review);
        setupShotView(savedResult, jumpToCall, frameAtPlayhead, formatDuration);
      }
    }).catch((err) => {
      if (clip === result.clip) showError(err.message);
    });
  }
}

async function runAnalysis(savePins) {
  if (busy || !clip) return;
  showError();
  try {
    const score = opening.read();
    const frameLimit = $('clip-frame-limit');
    const frames = frameLimit.value === '' ? null : frameLimit.valueAsNumber;
    if (frameLimit.validity.badInput || (frames !== null && (!Number.isSafeInteger(frames) || frames < 1))) {
      throw new Error('Enter a positive whole-number frame limit or leave it blank.');
    }
    if (savePins && !validPoints()) {
      throw new Error('Place four distinct corners in order (P1, P2, P3, P4) without crossing lines.');
    }
    busy = true;
    window.pickvizSetServiceStatus?.('busy', 'Analyzing clip…');
    showStep('step-progress');
    startElapsedTimer();
    setProgress(savePins ? 'Saving court corners…' : 'Starting analysis…', 2, { stage: 'Queued', queued: true });
    if (savePins) {
      const response = await postJSON('/api/court-calibration', { clip, corners_px: points });
      if (!response.saved) {
        throw new Error('The server could not save the court corners. Please try again.');
      }
      saved = true;
      updatePins();
    }
    const enqueued = await postJSON('/api/run-pipeline', {
      clip, frames, multiscale: false, fresh_run: $('clip-fresh-run').checked, ...score,
    });
    if (enqueued.queued) {
      setProgress(enqueued.message || 'Waiting in queue…', 2, { stage: 'Queued', queued: true });
    }
    const result = await pollResult();
    showResult(result);
  } catch (err) {
    freezeElapsedTimer();
    showStep('step-setup');
    showError(err.message || 'Something went wrong. Please try again.');
  } finally {
    busy = false;
    window.pickvizSetServiceStatus?.('ok', 'Services ready');
  }
}

async function openSavedReviewByName(name) {
  if (busy || !name) return;
  busy = true;
  showError();
  clearElapsedTimer();
  try {
    const result = await getSavedReview(name);
    clip = result.clip;
    opening.reset();
    frame = null;
    points = [];
    saved = false;
    showResult(result, { preserveElapsed: true });
  } catch (err) {
    showError(err.message);
  } finally {
    busy = false;
  }
}

window.pickvizOpenSavedReview = openSavedReviewByName;

const params = new URLSearchParams(location.search);
const requestedReview = params.get('review');
const freshByDefault = params.get('fresh') === '1';
if (requestedReview || freshByDefault) window.pickvizNavigate('clip-lab');
if (requestedReview) openSavedReviewByName(requestedReview);

// Saved score review loader
$('clip-open-review').addEventListener('toggle', async () => {
  if (!$('clip-open-review').open) return;
  try {
    const data = await jsonRequest('/api/score-review', { cache: 'no-store' });
    $('clip-review-library').replaceChildren(...data.clips.map((name) => new Option(name, name)));
    $('clip-load-review').disabled = !data.clips.length;
  } catch (err) {
    showError(err.message);
  }
});

$('clip-load-review').addEventListener('click', () => {
  openSavedReviewByName($('clip-review-library').value);
});

// Upload events
input.addEventListener('change', () => choose(input.files[0]));
$('clip-change').addEventListener('click', () => input.click());
for (const event of ['dragenter', 'dragover']) {
  drop.addEventListener(event, (e) => {
    e.preventDefault();
    drop.classList.add('dragging');
  });
}
for (const event of ['dragleave', 'drop']) {
  drop.addEventListener(event, (e) => {
    e.preventDefault();
    drop.classList.remove('dragging');
  });
}
drop.addEventListener('drop', (e) => choose(e.dataTransfer.files[0]));
drop.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' || e.key === ' ') {
    e.preventDefault();
    input.click();
  }
});

$('clip-submit').addEventListener('click', async () => {
  if (!selected || busy) return;
  busy = true;
  showError();
  showStep('step-progress');
  startElapsedTimer();
  const isWebm = /\.webm$/i.test(selected.name);
  setProgress(
    isWebm ? 'Uploading and converting WebM to MP4…' : 'Uploading your clip…',
    10,
    { stage: 'Uploading' },
  );
  try {
    const data = await jsonRequest('/api/clips/upload', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/octet-stream',
        'X-Filename': encodeURIComponent(selected.name),
      },
      body: selected,
    });
    if (!data.staged_only || !data.clip) {
      throw new Error('Please restart frontend/serve.py to load the latest backend.');
    }
    clip = data.clip;
    ingestInfo = data.converted_from_webm ? (data.ingest || null) : null;
    ingestWarning = data.quality_warning || null;
    $('clip-frame-limit').value = '';
    $('clip-fresh-run').checked = freshByDefault;
    setProgress('Loading first frame and suggested court corners…', 65, { stage: 'Initializing' });
    await loadCourt();
    clearElapsedTimer();
  } catch (err) {
    clearElapsedTimer();
    showStep('step-upload');
    showError(err.message || 'Upload failed. Please try again.');
  } finally {
    busy = false;
  }
});

// Canvas pointer events
canvas.addEventListener('pointerdown', (e) => {
  if (!frame || !points.length || canvas.clientWidth === 0) return;
  const [x, y] = nativePointer(e);
  const radius = (28 * totalViewportWidth) / canvas.clientWidth;
  let best = radius;
  points.forEach((p, i) => {
    const d = Math.hypot(p[0] - x, p[1] - y);
    if (d < best) {
      best = d;
      dragIndex = i;
    }
  });
  if (dragIndex !== null) {
    canvas.setPointerCapture(e.pointerId);
    canvas.style.cursor = 'grabbing';
    e.preventDefault();
    draw();
  }
});

canvas.addEventListener('pointermove', (e) => {
  if (!frame || !points.length || canvas.clientWidth === 0) return;
  const [x, y] = nativePointer(e);
  if (dragIndex !== null) {
    const nw = frame.naturalWidth || 1280;
    const nh = frame.naturalHeight || 720;
    points[dragIndex] = [
      Math.round(Math.max(-500, Math.min(nw + 500, x))),
      Math.round(Math.max(-200, Math.min(nh + 200, y))),
    ];
    saved = false;
    updatePins();
    draw();
    return;
  }
  const radius = (24 * totalViewportWidth) / canvas.clientWidth;
  let nextHover = null;
  let best = radius;
  points.forEach((p, i) => {
    const d = Math.hypot(p[0] - x, p[1] - y);
    if (d < best) {
      best = d;
      nextHover = i;
    }
  });
  if (nextHover !== hoverIndex) {
    hoverIndex = nextHover;
    canvas.style.cursor = hoverIndex !== null ? 'grab' : 'crosshair';
    draw();
  }
});

for (const event of ['pointerup', 'pointercancel', 'lostpointercapture']) {
  canvas.addEventListener(event, () => {
    if (dragIndex !== null) {
      dragIndex = null;
      canvas.style.cursor = hoverIndex !== null ? 'grab' : 'crosshair';
      draw();
    }
  });
}

for (const el of pinInputs) {
  el.addEventListener('input', () => {
    if (!frame || !points.length) return;
    const value = Number(el.value);
    const axis = +el.dataset.axis;
    if (el.value.trim() === '' || !Number.isFinite(value)) return;
    const nw = frame.naturalWidth || 1280;
    const nh = frame.naturalHeight || 720;
    const minB = axis ? -200 : -500;
    const maxB = axis ? nh + 200 : nw + 500;
    points[+el.dataset.pin][axis] = Math.round(Math.max(minB, Math.min(maxB, value)));
    saved = false;
    $('clip-calibration-status').textContent = 'Corners updated (not saved yet)';
    draw();
  });
  el.addEventListener('change', updatePins);
}

window.addEventListener('resize', () => {
  if (!$('step-setup').hidden) draw();
});

$('clip-reset-pins').addEventListener('click', () => {
  if (!suggestedPoints.length) return;
  points = suggestedPoints.map((p) => [...p]);
  saved = false;
  showError();
  updatePins();
  draw();
});

$('clip-analyze').addEventListener('click', () => runAnalysis(true));
$('clip-run-unsaved').addEventListener('click', () => runAnalysis(false));
$('clip-new').addEventListener('click', reset);
$('clip-reset').addEventListener('click', () => { if (!busy) reset(); });

$('clip-edit').addEventListener('click', async () => {
  if (busy) return;
  $('clip-output').pause();
  showError();
  if (!frame || !points.length) {
    busy = true;
    try {
      await loadCourt();
    } catch (err) {
      showError(err.message);
    } finally {
      busy = false;
    }
    return;
  }
  updatePins();
  renderPreflight(mergeIngestPreflight(lastPreflight));
  showStep('step-setup');
});
