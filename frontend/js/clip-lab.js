import {jumpToCall, showRallyCalls} from './rally-calls.js';

const $ = (id) => document.getElementById(id);
const input = $('clip-file');
const drop = $('clip-drop');
const canvas = $('clip-court-canvas');
const ctx = canvas.getContext('2d');
const colors = ['#ff6666', '#55c8ff', '#ffdb58', '#62e9ad'];
const pinCodes = ['P1', 'P2', 'P3', 'P4'];
const pinInputs = [...document.querySelectorAll('#clip-pin-controls input')];

let selected = null;
let clip = null;
let points = [];
let suggestedPoints = [];
let frame = null;
let saved = false;
let dragIndex = null;
let hoverIndex = null;
let busy = false;
let scoreReview = null;
let scorePreviewTimer;
let scorePreviewRevision = 0;
let reviewDirty = false;
let padLeftPx = 0;
let totalViewportWidth = 1280;
let lastPreflight = null;
let ingestInfo = null;
let ingestWarning = null;

function mergeIngestPreflight(preflight) {
  const base = preflight && typeof preflight === 'object' ? preflight : null;
  const warnings = base && Array.isArray(base.warnings) ? [...base.warnings] : [];
  const tips = base && Array.isArray(base.tips) ? [...base.tips] : [];
  if (ingestWarning && !warnings.includes(ingestWarning)) {
    warnings.unshift(ingestWarning);
  } else if (ingestInfo && ingestInfo.mode && ingestInfo.mode.startsWith('cfr_')) {
    const tip = `Converted WebM to smooth ${ingestInfo.output_fps} FPS MP4 for playback and tracking.`;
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

function showError(message = '') {
  $('clip-error').textContent = message;
  $('clip-error').hidden = !message;
}

function renderPreflight(preflight) {
  const el = $('clip-preflight');
  if (!el) return;
  if (!preflight || typeof preflight !== 'object') {
    el.replaceChildren();
    el.className = 'clip-preflight';
    el.hidden = true;
    return;
  }
  const warnings = Array.isArray(preflight.warnings) ? preflight.warnings.filter(Boolean) : [];
  const tips = Array.isArray(preflight.tips) ? preflight.tips.filter(Boolean) : [];
  const isWarn = preflight.status === 'warn' || warnings.length > 0;
  el.className = `clip-preflight ${isWarn ? 'warn' : 'ok'}`;
  const nodes = [];
  const title = document.createElement('strong');
  title.textContent = isWarn
    ? 'Framing & camera check — review before running'
    : 'Framing check passed · steady camera & court in view';
  nodes.push(title);
  if (warnings.length || tips.length) {
    const list = document.createElement('ul');
    for (const msg of [...warnings, ...tips]) {
      const li = document.createElement('li');
      li.textContent = String(msg);
      list.appendChild(li);
    }
    nodes.push(list);
  }
  el.replaceChildren(...nodes);
  el.hidden = false;
}

function showPanel(id) {
  for (const panel of ['clip-upload-card', 'clip-workbench', 'clip-progress', 'clip-result']) {
    $(panel).hidden = panel !== id;
  }
  if (id === 'clip-workbench') {
    requestAnimationFrame(draw);
  }
}

function syncServerNumberField() {
  const fmt = $('clip-score-format').value;
  $('clip-server-number').disabled = fmt !== 'doubles';
}

function choose(file) {
  showError();
  if (!file) return;
  if (!/\.(mp4|mov|webm)$/i.test(file.name) || !file.size || file.size > 100000000) {
    selected = null;
    input.value = '';
    $('clip-submit').disabled = true;
    $('clip-selected').hidden = true;
    showError('Choose an MP4, MOV or WebM video up to 100 MB.');
    return;
  }
  selected = file;
  $('clip-filename').textContent = `${file.name} · ${(file.size / 1000000).toFixed(1)} MB`;
  $('clip-selected').hidden = false;
  $('clip-submit').disabled = false;
}

function reset() {
  selected = null;
  clip = null;
  scoreReview = null;
  showRallyCalls(null);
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
  $('clip-output').pause();
  $('clip-output').removeAttribute('src');
  $('clip-output').load();
  // Blank scores select automatic doubles. A pair of zeros explicitly
  // selects the configured serving side, even on a brand new upload.
  $('clip-score-near').value = '';
  $('clip-score-far').value = '';
  $('clip-serving-team').value = 'near';
  $('clip-server-number').value = '2';
  $('clip-score-format').value = 'doubles';
  syncServerNumberField();
  renderPreflight(null);
  showError();
  showPanel('clip-upload-card');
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

function setProgress(status, percent) {
  $('clip-status').textContent = status;
  const value = Math.max(0, Math.min(100, Number(percent) || 0));
  $('clip-progress-bar').setAttribute('aria-valuenow', String(value));
  $('clip-progress-fill').style.width = `${value}%`;
  $('clip-progress-text').textContent = `${Math.round(value)}% · ${status}`;
}

function updatePins() {
  for (const el of pinInputs) {
    if (document.activeElement !== el) {
      el.value = Math.round(points[+el.dataset.pin][+el.dataset.axis]);
    }
  }
  $('clip-calibration-status').textContent = saved
    ? 'Saved 4-point court geometry · Drag any pin or edit X/Y to re-calibrate.'
    : 'Auto-suggested or adjusted USAP 20×44 ft corners · Click "Pin & retrack court" to save & run.';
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
  seg([0, 22], [20, 22], '#FF4D00', 2.5); // Net line (22 ft)
  seg([0, 15], [20, 15], '#DFFF00', 2.0); // Far NVZ Kitchen line (15 ft)
  seg([0, 29], [20, 29], '#DFFF00', 2.0); // Near NVZ Kitchen line (29 ft)
  seg([10, 0], [10, 15], 'rgba(255,255,255,0.88)', 1.8); // Far centerline
  seg([10, 29], [10, 44], 'rgba(255,255,255,0.88)', 1.8); // Near centerline
}

function draw() {
  if (!frame || !points.length || canvas.clientWidth === 0) return;
  const nw = frame.naturalWidth || 1280;
  const nh = frame.naturalHeight || 720;

  const minX = Math.min(...points.map((p) => p[0]));
  const maxX = Math.max(...points.map((p) => p[0]));
  padLeftPx = minX < 0 ? Math.abs(minX) + 56 : 0;
  const padRightPx = maxX > nw ? (maxX - nw) + 56 : 0;
  totalViewportWidth = nw + padLeftPx + padRightPx;

  const cssWidth = canvas.clientWidth;
  const cssHeight = Math.min(580, cssWidth * (nh / totalViewportWidth));
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(cssWidth * dpr);
  canvas.height = Math.round(cssHeight * dpr);
  canvas.style.height = `${cssHeight}px`;

  const scaleX = canvas.width / totalViewportWidth;
  const scaleY = canvas.height / nh;
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.fillStyle = '#080C12';
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  ctx.setTransform(scaleX, 0, 0, scaleY, padLeftPx * scaleX, 0);
  ctx.drawImage(frame, 0, 0, nw, nh);

  const pxScale = totalViewportWidth / cssWidth;

  // Semi-transparent court surface fill
  ctx.beginPath();
  points.forEach((p, i) => (i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1])));
  ctx.closePath();
  ctx.fillStyle = 'rgba(27, 86, 138, 0.28)';
  ctx.fill();

  // Live projected USAP regulation court lines (Net, NVZ Kitchen, Centerlines)
  if (validPoints()) {
    drawCourtLines(points, pxScale);
  }

  // Outer perimeter boundary
  ctx.beginPath();
  points.forEach((p, i) => (i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1])));
  ctx.closePath();
  ctx.strokeStyle = '#ffffff';
  ctx.lineWidth = 3 * pxScale;
  ctx.stroke();

  // Interactive P1-P4 corner handles + coordinate badges
  points.forEach(([x, y], i) => {
    const active = dragIndex === i || hoverIndex === i;
    const glowR = (active ? 16 : 12) * pxScale;
    const pinR = (active ? 9.5 : 8) * pxScale;

    ctx.beginPath();
    ctx.arc(x, y, glowR, 0, Math.PI * 2);
    ctx.fillStyle = `${colors[i]}44`;
    ctx.fill();

    ctx.beginPath();
    ctx.arc(x, y, pinR, 0, Math.PI * 2);
    ctx.fillStyle = colors[i];
    ctx.fill();
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 2 * pxScale;
    ctx.stroke();

    const badgeY = i < 2 ? y - 19 * pxScale : y + 21 * pxScale;
    const label = `${pinCodes[i]} (${Math.round(x)}, ${Math.round(y)})`;
    ctx.font = `bold ${Math.round(11 * pxScale)}px sans-serif`;
    const tw = ctx.measureText(label).width;
    const bh = 18 * pxScale;
    const bw = tw + 12 * pxScale;

    ctx.fillStyle = 'rgba(11, 17, 26, 0.88)';
    ctx.beginPath();
    if (ctx.roundRect) {
      ctx.roundRect(x - bw / 2, badgeY - bh / 2, bw, bh, 5 * pxScale);
    } else {
      ctx.rect(x - bw / 2, badgeY - bh / 2, bw, bh);
    }
    ctx.fill();
    ctx.strokeStyle = colors[i];
    ctx.lineWidth = 1.2 * pxScale;
    ctx.stroke();

    ctx.fillStyle = '#ffffff';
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

function validPoints() {
  if (points.length !== 4 || points.some((p) => p.some((v) => !Number.isFinite(v)))) return false;
  const cross = points.map((a, i) => {
    const b = points[(i + 1) % 4];
    const c = points[(i + 2) % 4];
    return (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]);
  });
  return cross.every((v) => v > 1) || cross.every((v) => v < -1);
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
  showPanel('clip-workbench');
}

function scoreOptions() {
  const near = $('clip-score-near').value.trim();
  const far = $('clip-score-far').value.trim();
  if (!near && !far) return {};
  if (
    !/^\d+$/.test(near) ||
    !/^\d+$/.test(far) ||
    !Number.isSafeInteger(Number(near)) ||
    !Number.isSafeInteger(Number(far))
  ) {
    throw new Error('Enter a non-negative whole number for both team scores, or leave both blank.');
  }
  const fmt = $('clip-score-format').value;
  return {
    rally_score: [Number(near), Number(far)],
    serving_team: $('clip-serving-team').value,
    server_number: fmt === 'doubles' ? Number($('clip-server-number').value) : null,
    score_format: fmt,
  };
}

async function pollResult(onProgress = setProgress) {
  while (true) {
    const status = await jsonRequest(`/api/pipeline-status?clip=${encodeURIComponent(clip)}`);
    if (status.clip !== clip) {
      throw new Error('This analysis is no longer available. Please try again.');
    }
    onProgress(status.status || 'Processing…', status.progress_pct);
    if (status.error) throw new Error(status.error);
    if (!status.running) {
      if (status.result) return status.result;
      throw new Error('Analysis ended without a result. Please try again.');
    }
    await new Promise((resolve) => setTimeout(resolve, 1400));
  }
}

function formatTeamLabel(team) {
  if (team === 'A' || team === 'near') return 'Team A (Near)';
  if (team === 'B' || team === 'far') return 'Team B (Far)';
  return team || 'unknown team';
}

function labeledReviewInput(label, control) {
  const wrapper = document.createElement('label');
  wrapper.textContent = label;
  wrapper.append(control);
  return wrapper;
}

function serveLandingAdvisory(suggestion, frame) {
  const advisory = document.createElement('p');
  advisory.className = 'clip-footnote';
  advisory.textContent = `Frame ${frame} · Unverified serve landing · ${suggestion.status} · Calibration confidence ${suggestion.calibration_confidence}.`;
  if (suggestion.line_margin_ft != null) advisory.textContent += ` Line margin ${suggestion.line_margin_ft} ft.`;
  if (suggestion.basis) advisory.textContent += ` ${suggestion.basis}`;
  return advisory;
}

function reviewAction(label, action) {
  const button = document.createElement('button');
  button.type = 'button';
  button.className = 'clip-secondary';
  button.textContent = label;
  button.addEventListener('click', action);
  return button;
}

function addReviewRow(event) {
  const row = document.createElement('fieldset');
  row.dataset.originalFrame = event.frame_idx ?? '';
  row.className = 'clip-score-options clip-score-grid';
  const legend = document.createElement('legend');
  const frameInput = document.createElement('input');
  frameInput.type = 'number';
  frameInput.min = scoreReview.first_frame;
  frameInput.max = scoreReview.last_frame;
  frameInput.step = 1;
  frameInput.required = true;
  frameInput.value = event.frame_idx ?? '';
  const bounds = scoreReview.rally_windows?.[event.frame_idx];
  const start = frameInput.cloneNode();
  const end = frameInput.cloneNode();
  start.required = end.required = false;
  start.value = start.defaultValue = bounds?.[0] ?? '';
  end.value = end.defaultValue = bounds?.[1] ?? '';

  const winner = document.createElement('select');
  winner.append(new Option('REVIEW', ''), new Option('Team A (Near)', 'A'), new Option('Team B (Far)', 'B'));
  winner.value = event.winner_team || '';
  const reason = document.createElement('select');
  reason.append(new Option('Select reason', ''));
  for (const value of scoreReview.reasons) reason.append(new Option(value.replaceAll('_', ' '), value));
  if (event.reason && !scoreReview.reasons.includes(event.reason)) {
    reason.append(new Option('Keep recorded reason', event.reason));
  }
  reason.value = event.reason || '';
  const help = document.createElement('p');
  help.className = 'clip-footnote';
  help.textContent = event.reason || '';
  const remove = reviewAction('', () => {
    row.remove();
    reviewDirty = true;
    queueScorePreview();
  });
  const jump = reviewAction('Jump to call', () => jumpToCall(frameInput.valueAsNumber));
  row.append(legend, labeledReviewInput('Decision frame', frameInput),
    labeledReviewInput('Rally start frame', start), labeledReviewInput('Rally end frame', end),
    labeledReviewInput('Winner', winner), labeledReviewInput('Reason', reason), jump, remove, help);
  if (Number.isInteger(event.serve_frame)) {
    const serveTime = scoreReview.frame_timestamps?.[event.serve_frame] ?? event.serve_frame / scoreReview.fps;
    row.append(reviewAction(`Jump to serve (${serveTime.toFixed(1)}s)`, () => jumpToCall(event.serve_frame)));
  }
  const details = scoreReview.details?.[event.frame_idx] || {};
  const netFrame = details.net_replay?.impact_frame;
  if (Number.isInteger(netFrame)) {
    row.append(reviewAction(`Jump to net contact (f${netFrame})`, () => jumpToCall(netFrame)));
  }
  const nextServe = event.next_serve?.frame_idx;
  if (Number.isInteger(nextServe)) {
    row.append(reviewAction(`Jump to next serve (f${nextServe})`, () => jumpToCall(nextServe)));
  }
  row.dataset.lowSignal = details.low_signal ? 'true' : 'false';
  const notes = document.createElement('div');
  notes.style.gridColumn = '1 / -1';
  if (details.serve_landing) notes.append(serveLandingAdvisory(details.serve_landing, details.serve_landing.frame_idx));
  for (const note of details.review_notes || []) {
    const advisory = document.createElement('p');
    advisory.className = 'clip-footnote';
    advisory.textContent = note;
    notes.append(advisory);
  }
  const replay = details.contact_replay;
  if (replay?.kind === 'passing_drive') {
    for (const [i, landing] of replay.landings.entries()) {
      const f = landing.frame_idx;
      row.append(reviewAction(`Jump to bounce ${i + 1} (f${f})`, () => jumpToCall(f)));
    }
  }
  if (replay?.kind === 'paddle_or_bounce' && Number.isInteger(replay.contact_frame)) {
    notes.append(reviewAction('Jump to possible paddle contact', () => jumpToCall(replay.contact_frame)));
  }
  const dbReview = details.double_bounce_review;
  if (dbReview && Array.isArray(dbReview.turns) && dbReview.turns.length >= 2) {
    const [t1, t2] = dbReview.turns;
    const actions = document.createElement('div');
    actions.style.display = 'flex';
    actions.style.flexWrap = 'wrap';
    actions.style.gap = '6px';
    actions.style.marginTop = '4px';
    if (Number.isInteger(t1.frame_idx)) {
      actions.append(reviewAction(`Jump to bounce 1 (f${t1.frame_idx})`, () => jumpToCall(t1.frame_idx)));
    }
    if (Number.isInteger(t2.frame_idx)) {
      actions.append(reviewAction(`Jump to bounce 2 (f${t2.frame_idx})`, () => jumpToCall(t2.frame_idx)));
    }
    notes.append(actions);
  }
  for (const suggestion of details.hypotheses || []) {
    const advisory = document.createElement('p');
    advisory.className = 'clip-footnote';
    advisory.textContent = `Unverified suggestion · Frame ${suggestion.frame_idx} · ${formatTeamLabel(suggestion.winner_team)} · ${suggestion.reason.replaceAll('_', ' ')}.`;
    if (suggestion.basis) advisory.textContent += ` ${suggestion.basis}`;
    notes.append(advisory);
    if (suggestion.actionable === false) continue;
    const use = reviewAction('Accept suggestion', () => {
      frameInput.value = suggestion.frame_idx;
      winner.value = suggestion.winner_team;
      reason.value = suggestion.reason;
      row.dataset.lowSignal = 'false';
      refreshRow();
      reviewDirty = true;
      queueScorePreview();
    });
    notes.append(use);
  }
  function refreshRow() {
    legend.textContent = winner.value
      ? (event.state === 'RALLY_SUPERSEDED_BY_REVIEW' ? 'Superseded rally outcome' : 'Rally outcome')
      : 'Pending call';
    remove.textContent = winner.value ? 'Delete outcome' : 'Dismiss (no point)';
    notes.hidden = !!winner.value;
    const section = $(winner.value ? 'clip-review-rows' : 'clip-review-pending');
    if (row.parentElement !== section) section.append(row);
  }
  row.addEventListener('input', () => {
    row.dataset.lowSignal = 'false';
    refreshRow();
  });
  refreshRow();
  row.append(notes);
}

function syncReviewServerNumber() {
  const doubles = $('clip-review-format').value === 'doubles';
  $('clip-review-server').disabled = !doubles;
  $('clip-review-server').required = doubles;
}

function showScoreReview(review) {
  scoreReview = review;
  reviewDirty = false;
  showRallyCalls(review, formatTeamLabel, saveCall);
  $('clip-review-editor').hidden = !review;
  $('clip-review-status').textContent = '';
  if (!review) {
    queueScorePreview();
    return;
  }
  const state = review.starting_state;
  $('clip-review-a').value = state.starting_score?.[0] ?? '';
  $('clip-review-b').value = state.starting_score?.[1] ?? '';
  $('clip-review-serving').value = state.starting_serving_team ?? '';
  $('clip-review-server').value = state.starting_server_number ?? '';
  $('clip-review-format').value = state.score_format;
  $('clip-review-opening').open = !state.starting_score || !state.starting_serving_team
    || (state.score_format === 'doubles' && !state.starting_server_number);
  syncReviewServerNumber();
  $('clip-review-rows').replaceChildren();
  $('clip-review-pending').replaceChildren();
  review.events.forEach(addReviewRow);
  queueScorePreview();
}

function reviewPayload() {
  const events = [...$('clip-review-pending').children, ...$('clip-review-rows').children].map(row => {
    const [winner, reason] = row.querySelectorAll('select');
    const [frame, start, end] = row.querySelectorAll('input');
    const changed = start.value !== start.defaultValue || end.value !== end.defaultValue;
    return {frame_idx: frame.valueAsNumber,
      ...(changed ? {rally_window: [start.valueAsNumber, end.valueAsNumber]} : {}),
      winner_team: winner.value || null, reason: reason.value || null,
      original_frame_idx: row.dataset.originalFrame ? Number(row.dataset.originalFrame) : null};
  });
  const format = $('clip-review-format').value;
  return {clip, revision: scoreReview.revision, events, starting_state: {
    starting_score: [$('clip-review-a').valueAsNumber, $('clip-review-b').valueAsNumber],
    starting_serving_team: $('clip-review-serving').value,
    starting_server_number: format === 'doubles' ? Number($('clip-review-server').value) : null,
    score_format: format,
  }};
}

function lowSignalRows() {
  return $('clip-review-pending').querySelectorAll('[data-low-signal="true"]');
}

function queueScorePreview() {
  clearTimeout(scorePreviewTimer);
  const revision = ++scorePreviewRevision;
  const summary = $('clip-review-final');
  const pending = $('clip-review-pending').children.length;
  $('clip-review-empty').hidden = pending > 0;
  $('clip-review-summary').textContent = pending ? `Edit scoring details (${pending} unresolved)` : 'Edit scoring details';
  $('clip-review-dismiss-low').disabled = !scoreReview || !lowSignalRows().length;
  if (!scoreReview) return;
  if (!$('clip-review-form').checkValidity()) {
    summary.textContent = 'Complete the starting score and decision frames to preview the final score.';
    return;
  }
  scorePreviewTimer = setTimeout(async () => {
    try {
      const {final} = await postJSON('/api/score-review-preview', reviewPayload());
      if (revision !== scorePreviewRevision) return;
      summary.textContent = final.score_unverified
        ? `Provisional final score ${final.score_call} · Review pending · ${formatTeamLabel(final.serving_team)} serving`
        : `Corrected final score ${final.score_call} · ${formatTeamLabel(final.serving_team)} serving`;
    } catch (err) {
      if (revision === scorePreviewRevision) summary.textContent = err.message;
    }
  }, 180);
}

async function saveCall(event, change) {
  if (busy || !scoreReview) return;
  const status = $('clip-call-status');
  if (reviewDirty) {
    status.textContent = 'Save your edits in the scoring details before confirming another call.';
    $('clip-review-editor').open = true;
    return;
  }
  // Only edit the selected rally. Leave other automatic predictions unconfirmed.
  const events = scoreReview.events.flatMap(row => {
    const saved = {frame_idx: row.frame_idx, original_frame_idx: row.frame_idx,
      winner_team: row.winner_team, reason: row.reason};
    if (row.frame_idx !== event.frame_idx) return [saved];
    return change ? [{...saved, ...change}] : [];
  });
  busy = true;
  $('clip-output').pause();
  $('clip-calls').inert = $('clip-review-editor').inert = true;
  status.textContent = 'Saving call and updating the video…';
  try {
    await postJSON('/api/score-review', {clip, revision: scoreReview.revision, events,
      starting_state: scoreReview.starting_state});
    const result = await pollResult(message => { status.textContent = message; });
    showResult(result);
    const at = change?.frame_idx ?? event.frame_idx;
    jumpToCall(at);
    status.textContent = change?.confirm ? 'Call confirmed. Your score and video are saved.'
      : change ? 'Correction saved. The scoreboard and video are updated.' : 'Call removed. The score was recalculated.';
    if (result.correction_export?.status === 'failed') {
      status.textContent += ' The correction frames could not be exported.';
    }
  } catch (err) {
    status.textContent = err.message;
  } finally {
    $('clip-calls').inert = $('clip-review-editor').inert = false;
    busy = false;
  }
}

async function getSavedReview(name) {
  const data = await jsonRequest(`/api/score-review?clip=${encodeURIComponent(name)}`, {cache: 'no-store'});
  return data.result;
}

function showResult(result) {
  if (!result.preview_url || !result.telemetry_url || !result.score_review_url) {
    throw new Error('The server did not return all broadcast result files.');
  }
  $('clip-call-status').textContent = '';
  $('clip-review-editor').open = false;
  const fresh = `${result.preview_url}${result.preview_url.includes('?') ? '&' : '?'}t=${Date.now()}`;
  $('clip-output').src = fresh;
  $('clip-output').load();
  $('clip-download-video').href = fresh;
  $('clip-download-data').href = result.telemetry_url;
  $('clip-download-score').href = result.score_review_url;
  $('clip-result-score').textContent = result.score_pending_review
    ? `${result.score_call} · Provisional`
    : (result.score_call || 'SCORE REVIEW');
  $('clip-result-bounces').textContent = result.bounces_detected ?? '—';
  $('clip-result-frames').textContent = result.frames_processed ?? '—';
  $('clip-result-ball').textContent = result.ball_detect_pct == null ? '—' : `${result.ball_detect_pct}%`;
  const warning = $('clip-truncation-warning');
  warning.hidden = !result.truncated;
  warning.textContent = result.truncated
    ? `This result covers only the first ${result.frames_processed} frames. The video and score timeline end at the frame limit.`
    : '';
  const outcomes = Array.isArray(result.suggested_outcomes) && result.suggested_outcomes.length
    ? result.suggested_outcomes
    : (result.suggested_outcome ? [result.suggested_outcome] : []);
  const noRally = result.score_call === 'No rally';
  $('clip-result-outcome').textContent = noRally || result.review?.calls ? '' : outcomes.length
    ? outcomes.map(o => {
      const status = o.state === 'RALLY_SUPERSEDED_BY_REVIEW' ? 'Superseded'
        : (o.winner_team ? formatTeamLabel(o.winner_team) : 'Review pending');
      return `${status} · ${(o.reason || 'reason unavailable').replace(/_/g, ' ')} (frame ${o.frame_idx ?? '—'})`;
    }).join(' | ')
    : 'No terminal rally fault/winner was inferred within this clip window. Review the broadcast and score report.';
  showPanel('clip-result');
  showScoreReview(noRally ? null : result.review);
  if (!noRally && !result.review) {
    getSavedReview(result.clip).then(savedResult => {
      if (clip === result.clip) showScoreReview(savedResult.review);
    }).catch(err => { if (clip === result.clip) showError(err.message); });
  }
}

async function run(savePins) {
  if (busy || !clip) return;
  showError();
  try {
    const score = scoreOptions();
    const frameLimit = $('clip-frame-limit');
    const frames = frameLimit.value === '' ? null : frameLimit.valueAsNumber;
    if (frameLimit.validity.badInput || (frames !== null && (!Number.isSafeInteger(frames) || frames < 1))) {
      throw new Error('Enter a positive whole-number frame limit or leave it blank.');
    }
    if (savePins && !validPoints()) {
      throw new Error('Place four distinct corners in order (P1 Far-Left → P2 Far-Right → P3 Near-Right → P4 Near-Left) without crossing lines.');
    }
    busy = true;
    showPanel('clip-progress');
    setProgress(savePins ? 'Saving 4-point court geometry…' : 'Starting broadcast tracking…', 5);
    if (savePins) {
      const response = await postJSON('/api/court-calibration', { clip, corners_px: points });
      if (!response.saved) {
        throw new Error('The server could not save the court geometry. Please try again.');
      }
      saved = true;
      updatePins();
    }
    await postJSON('/api/run-pipeline', { clip, frames, multiscale: false, ...score });
    showResult(await pollResult());
  } catch (err) {
    showPanel('clip-workbench');
    showError(err.message || 'Something went wrong. Please try again.');
  } finally {
    busy = false;
  }
}

$('clip-open-review').addEventListener('toggle', async () => {
  if (!$('clip-open-review').open) return;
  try {
    const data = await jsonRequest('/api/score-review', {cache: 'no-store'});
    $('clip-review-library').replaceChildren(...data.clips.map(name => new Option(name, name)));
    $('clip-load-review').disabled = !data.clips.length;
  } catch (err) {
    showError(err.message);
  }
});
$('clip-load-review').addEventListener('click', async () => {
  if (busy || !$('clip-review-library').value) return;
  busy = true;
  showError();
  try {
    const result = await getSavedReview($('clip-review-library').value);
    clip = result.clip;
    frame = null;
    points = [];
    saved = false;
    showResult(result);
  } catch (err) {
    showError(err.message);
  } finally {
    busy = false;
  }
});
$('clip-review-format').addEventListener('change', syncReviewServerNumber);
for (const type of ['input', 'change']) {
  $('clip-review-form').addEventListener(type, () => {
    reviewDirty = true;
    queueScorePreview();
  });
}
$('clip-review-add').addEventListener('click', () => {
  addReviewRow({});
  reviewDirty = true;
  queueScorePreview();
});
$('clip-review-dismiss-low').addEventListener('click', () => {
  for (const row of lowSignalRows()) row.remove();
  reviewDirty = true;
  queueScorePreview();
});
$('clip-review-form').addEventListener('submit', async event => {
  event.preventDefault();
  if (busy || !scoreReview) return;
  busy = true;
  $('clip-review-save').disabled = true;
  $('clip-review-status').textContent = 'Re-rendering scoreboard from saved telemetry…';
  try {
    await postJSON('/api/score-review', reviewPayload());
    const result = await pollResult();
    showResult(result);
    $('clip-review-status').textContent = result.correction_export?.status === 'failed'
      ? 'Score saved. The correction frames could not be exported.'
      : 'Saved. The scoreboard has been re-rendered.';
  } catch (err) {
    $('clip-review-status').textContent = err.message;
  } finally {
    busy = false;
    $('clip-review-save').disabled = false;
  }
});

input.addEventListener('change', () => choose(input.files[0]));
$('clip-change').addEventListener('click', () => input.click());
$('clip-score-format').addEventListener('change', syncServerNumberField);
syncServerNumberField();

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
  showPanel('clip-progress');
  const isWebm = /\.webm$/i.test(selected.name);
  setProgress(isWebm ? 'Uploading & converting WebM to smooth MP4…' : 'Uploading your clip…', 0);
  try {
    const data = await jsonRequest('/api/clips/upload', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/octet-stream',
        'X-Filename': encodeURIComponent(selected.name),
        'X-Auto-Run': 'false',
      },
      body: selected,
    });
    if (!data.staged_only || !data.clip) {
      throw new Error(
        'Your terminal server is still running an older backend build. Please restart frontend/serve.py (Ctrl+C, then re-run) and try again.'
      );
    }
    clip = data.clip;
    ingestInfo = data.converted_from_webm ? (data.ingest || null) : null;
    ingestWarning = data.quality_warning || null;
    $('clip-frame-limit').value = '';
    setProgress('Detecting court lines on frame 0…', 50);
    await loadCourt();
  } catch (err) {
    showPanel('clip-upload-card');
    showError(err.message || 'Upload failed. Please try again.');
  } finally {
    busy = false;
  }
});

canvas.addEventListener('pointerdown', (e) => {
  if (!frame || !points.length || canvas.clientWidth === 0) return;
  const [x, y] = nativePointer(e);
  const radius = (26 * totalViewportWidth) / canvas.clientWidth;
  let best = radius;
  points.forEach((p, i) => {
    const distance = Math.hypot(p[0] - x, p[1] - y);
    if (distance < best) {
      best = distance;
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
  const radius = (22 * totalViewportWidth) / canvas.clientWidth;
  let nextHover = null;
  let best = radius;
  points.forEach((p, i) => {
    const distance = Math.hypot(p[0] - x, p[1] - y);
    if (distance < best) {
      best = distance;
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
    $('clip-calibration-status').textContent = 'Adjusted USAP 20×44 ft corners · not saved yet';
    draw();
  });
  el.addEventListener('change', () => updatePins());
}

if (typeof ResizeObserver !== 'undefined' && canvas.parentElement) {
  new ResizeObserver(() => {
    if (!$('clip-workbench').hidden) requestAnimationFrame(draw);
  }).observe(canvas.parentElement);
}
window.addEventListener('resize', draw);

$('clip-reset-pins').addEventListener('click', () => {
  if (!suggestedPoints.length) return;
  points = suggestedPoints.map((p) => [...p]);
  saved = false;
  showError();
  updatePins();
  draw();
});
$('clip-pin-run').addEventListener('click', () => run(true));
$('clip-run').addEventListener('click', () => run(false));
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
  showPanel('clip-workbench');
});
