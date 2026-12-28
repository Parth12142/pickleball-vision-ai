// Lightweight AI Coach Module: Stroke Biomechanics + On-Demand Live Pose + Position Review.
// Zero background loops when idle; webcam/pose only runs when explicitly started.

const $ = (id) => document.getElementById(id);

let selectedFile = null;
let strokeReport = null;
let contactTimeS = 0;

// Tab switcher
document.querySelectorAll('[data-coach-tab]').forEach((btn) => {
  btn.addEventListener('click', () => {
    const tab = btn.dataset.coachTab;
    document.querySelectorAll('[data-coach-tab]').forEach((b) => b.classList.toggle('active', b === btn));
    $('coach-tab-stroke').hidden = tab !== 'stroke';
    $('coach-tab-live').hidden = tab !== 'live';
    if (tab !== 'live') stopLivePose();
  });
});

// ============================================================================
// 1. SINGLE-STROKE BIOMECHANICS
// ============================================================================
const fileInput = $('sc-file-input');
const dropzone = $('sc-dropzone');
const video = $('sc-preview-video');
const speedCanvas = $('sc-speed-canvas');
const speedCtx = speedCanvas?.getContext('2d');

function setStrokeStatus(msg) {
  $('sc-status-text').textContent = msg;
}

function chooseStrokeFile(file) {
  if (!file) return;
  if (!/\.(mp4|webm)$/i.test(file.name)) {
    setStrokeStatus('Please choose an MP4 or WebM file.');
    return;
  }
  if (file.size > 100_000_000) {
    setStrokeStatus('Choose a video smaller than 100 MB.');
    return;
  }
  selectedFile = file;
  $('sc-file-label').textContent = `${file.name} (${(file.size / 1_000_000).toFixed(1)} MB)`;
  setStrokeStatus('Clip selected. Click Analyze stroke biomechanics.');
}

fileInput.addEventListener('change', () => chooseStrokeFile(fileInput.files[0]));
for (const ev of ['dragenter', 'dragover']) {
  dropzone.addEventListener(ev, (e) => {
    e.preventDefault();
    dropzone.classList.add('dragging');
  });
}
for (const ev of ['dragleave', 'drop']) {
  dropzone.addEventListener(ev, (e) => {
    e.preventDefault();
    dropzone.classList.remove('dragging');
  });
}
dropzone.addEventListener('drop', (e) => chooseStrokeFile(e.dataTransfer.files[0]));

function drawSpeedChart(report) {
  if (!speedCanvas || !speedCtx) return;
  const series = report?.wrist_speed_series || report?.kinematics?.wrist_speed_norm || [];
  const w = speedCanvas.clientWidth || 360;
  const h = 150;
  speedCanvas.width = w;
  speedCanvas.height = h;
  speedCtx.clearRect(0, 0, w, h);

  if (!Array.isArray(series) || series.length < 2) {
    speedCtx.fillStyle = '#64748b';
    speedCtx.font = '12px system-ui, sans-serif';
    speedCtx.fillText('Wrist velocity curve unavailable for this report.', 12, h / 2);
    return;
  }

  const values = series.map((p) => (typeof p === 'number' ? p : Number(p.speed ?? p.v ?? 0)));
  const maxV = Math.max(0.01, ...values);
  const pad = 16;

  speedCtx.strokeStyle = '#2563eb';
  speedCtx.lineWidth = 2;
  speedCtx.beginPath();
  values.forEach((v, i) => {
    const x = pad + (i / (values.length - 1)) * (w - pad * 2);
    const y = h - pad - (v / maxV) * (h - pad * 2);
    if (i === 0) speedCtx.moveTo(x, y);
    else speedCtx.lineTo(x, y);
  });
  speedCtx.stroke();

  const contactIdx = report?.contact?.frame_idx ?? report?.contact_detection?.contact_frame;
  if (Number.isInteger(contactIdx) && contactIdx >= 0 && contactIdx < values.length) {
    const cx = pad + (contactIdx / (values.length - 1)) * (w - pad * 2);
    speedCtx.strokeStyle = '#ef4444';
    speedCtx.lineWidth = 1.5;
    speedCtx.beginPath();
    speedCtx.moveTo(cx, pad);
    speedCtx.lineTo(cx, h - pad);
    speedCtx.stroke();
  }
}

speedCanvas?.addEventListener('click', (e) => {
  if (!video.duration) return;
  const rect = speedCanvas.getBoundingClientRect();
  const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
  video.currentTime = ratio * video.duration;
});

function renderStrokeReport(report, previewUrl) {
  strokeReport = report;
  const strokeName = report.stroke || $('sc-stroke-select').value || 'Stroke';
  $('sc-report-heading').textContent = `${strokeName[0].toUpperCase()}${strokeName.slice(1)} Biomechanics`;

  if (previewUrl) {
    video.src = `${previewUrl}${previewUrl.includes('?') ? '&' : '?'}t=${Date.now()}`;
    video.load();
  }

  contactTimeS = Number(report.contact?.timestamp_s ?? report.contact_detection?.contact_time_s ?? 0);
  const contactFrame = report.contact?.frame_idx ?? report.contact_detection?.contact_frame;
  $('sc-prov-contact').textContent = contactFrame != null
    ? `f${contactFrame} (${contactTimeS.toFixed(2)}s)`
    : `${contactTimeS.toFixed(2)}s`;

  const lref = report.body_scale?.l_ref_px ?? report.provenance?.l_ref_px;
  $('sc-prov-scale').textContent = lref != null ? `${Number(lref).toFixed(0)} px` : '—';
  const stable = report.body_scale?.stable ?? report.provenance?.scale_stable;
  $('sc-prov-stability').textContent = stable == null ? '—' : (stable ? 'Stable' : 'Variable');
  const rec = report.recovery_time_s ?? report.metrics?.recovery_time_s;
  $('sc-prov-recovery').textContent = rec != null ? `${Number(rec).toFixed(2)}s` : '—';

  const metricsGrid = $('sc-metrics-grid');
  metricsGrid.replaceChildren();
  const metrics = report.metrics || {};
  const entries = [
    ['Hitting elbow', 'elbow_hitting_deg', '°'],
    ['Lead knee', 'knee_lead_deg', '°'],
    ['Trunk turn', 'trunk_turn_deg', '°'],
    ['Contact height', 'contact_height_ratio', '× Lref'],
    ['Stance width', 'stance_width_ratio', '× Lref'],
    ['Hip shift', 'hip_shift_ratio', '× Lref'],
  ];
  for (const [label, key, unit] of entries) {
    const box = document.createElement('div');
    box.className = 'stat';
    const l = document.createElement('span');
    l.className = 'stat-label';
    l.textContent = label;
    const v = document.createElement('strong');
    v.className = 'stat-value tabular';
    v.textContent = metrics[key] == null
      ? '—'
      : `${Number(metrics[key]).toFixed(unit === '°' ? 1 : 2)}${unit}`;
    box.append(l, v);
    metricsGrid.appendChild(box);
  }

  const fbList = $('sc-feedback-list');
  fbList.replaceChildren();
  for (const item of report.feedback || []) {
    const row = document.createElement('div');
    row.className = 'feedback-row';
    const title = document.createElement('strong');
    title.className = 'small';
    title.textContent = item.status === 'warning'
      ? 'Camera / visibility note'
      : item.status === 'good'
        ? 'Within reference range'
        : 'Coaching focus';
    const msg = document.createElement('span');
    msg.className = 'muted small';
    msg.textContent = item.message || String(item);
    row.append(title, msg);
    fbList.appendChild(row);
  }

  $('sc-results-section').hidden = false;
  requestAnimationFrame(() => drawSpeedChart(report));
}

$('sc-load-sample-btn').addEventListener('click', async () => {
  setStrokeStatus('Loading sample forehand report…');
  try {
    let res = await fetch('/api/coach/sample');
    let data = await res.json();
    if (!res.ok || !data.report) {
      res = await fetch('/api/coach/analyze-sample', { method: 'POST' });
      data = await res.json();
    }
    if (!res.ok || !data.report) throw new Error(data.error || 'Sample forehand not available.');
    renderStrokeReport(data.report, data.preview_url);
    setStrokeStatus('Sample forehand loaded.');
  } catch (err) {
    setStrokeStatus(err.message);
  }
});

$('sc-analyze-btn').addEventListener('click', async () => {
  if (!selectedFile) {
    setStrokeStatus('Choose a stroke clip first, or click Load sample forehand.');
    return;
  }
  const btn = $('sc-analyze-btn');
  btn.disabled = true;
  setStrokeStatus('Analyzing stroke biomechanics on server…');
  try {
    const res = await fetch('/api/coach/analyze', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/octet-stream',
        'X-Stroke': $('sc-stroke-select').value,
        'X-View': $('sc-view-select').value,
        'X-Hand': $('sc-hand-select').value,
        'X-Filename': encodeURIComponent(selectedFile.name),
      },
      body: selectedFile,
    });
    const data = await res.json();
    if (!res.ok || !data.report) throw new Error(data.error || 'Stroke analysis failed.');
    renderStrokeReport(data.report, data.preview_url);
    setStrokeStatus('Stroke analysis complete.');
  } catch (err) {
    setStrokeStatus(err.message);
  } finally {
    btn.disabled = false;
  }
});

$('sc-jump-contact-btn').addEventListener('click', () => {
  video.pause();
  video.currentTime = contactTimeS;
});

document.querySelectorAll('[data-sc-speed]').forEach((btn) => {
  btn.addEventListener('click', () => {
    video.playbackRate = Number(btn.dataset.scSpeed) || 1;
  });
});

video?.addEventListener('timeupdate', () => {
  const fps = strokeReport?.video?.fps || 30;
  $('sc-live-frame-readout').textContent = `Frame ${Math.round(video.currentTime * fps)} · ${video.currentTime.toFixed(2)}s`;
});

$('sc-download-json-btn').addEventListener('click', () => {
  if (!strokeReport) return;
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([JSON.stringify(strokeReport, null, 2)], { type: 'application/json' }));
  a.download = 'stroke-coach-report.json';
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
});

// ============================================================================
// 2. LIVE POSE TRACKER (ONLY ACTIVE WHEN STARTED)
// ============================================================================
const liveVideo = $('coach-video');
const poseCanvas = $('coach-pose-canvas');
const poseCtx = poseCanvas?.getContext('2d');
let liveStream = null;
let liveTimer = null;
let liveInFlight = false;

function stopLivePose() {
  if (liveTimer) {
    clearInterval(liveTimer);
    liveTimer = null;
  }
  if (liveStream) {
    liveStream.getTracks().forEach((t) => t.stop());
    liveStream = null;
  }
  if (liveVideo) {
    liveVideo.pause();
    liveVideo.srcObject = null;
  }
  $('coach-live-status').textContent = 'Stopped.';
}

window.pickvizStopLiveCoach = stopLivePose;

async function samplePoseFrame() {
  if (liveInFlight || !liveVideo.videoWidth || liveVideo.paused || liveVideo.ended) return;
  liveInFlight = true;
  try {
    const w = 480;
    const h = Math.round((liveVideo.videoHeight / liveVideo.videoWidth) * w);
    poseCanvas.width = w;
    poseCanvas.height = h;
    poseCtx.drawImage(liveVideo, 0, 0, w, h);
    const dataUrl = poseCanvas.toDataURL('image/jpeg', 0.72);
    const res = await fetch('/api/coach/pose', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ image: dataUrl, hand: $('coach-hand').value }),
    });
    const data = await res.json();
    if (!res.ok || !data.ok) return;

    poseCtx.drawImage(liveVideo, 0, 0, w, h);
    if (Array.isArray(data.keypoints)) {
      poseCtx.fillStyle = '#3b82f6';
      for (const kp of data.keypoints) {
        if (!kp || kp[2] < 0.3) continue;
        poseCtx.beginPath();
        poseCtx.arc(kp[0], kp[1], 4, 0, Math.PI * 2);
        poseCtx.fill();
      }
    }
    const mBox = $('coach-measurements');
    mBox.replaceChildren();
    for (const [k, val] of Object.entries(data.measurements || {})) {
      if (val == null) continue;
      const tile = document.createElement('div');
      tile.className = 'stat';
      tile.innerHTML = `<span class="stat-label">${k.replace(/_/g, ' ')}</span><strong class="stat-value tabular">${val}</strong>`;
      mBox.appendChild(tile);
    }
  } catch {
    // ignore transient frame error
  } finally {
    liveInFlight = false;
  }
}

$('coach-camera').addEventListener('click', async () => {
  stopLivePose();
  try {
    liveStream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 360 } });
    liveVideo.srcObject = liveStream;
    liveVideo.hidden = true;
    await liveVideo.play();
    $('coach-live-status').textContent = 'Camera running (polling at 3 FPS to keep CPU low).';
    liveTimer = setInterval(samplePoseFrame, 330);
  } catch (err) {
    $('coach-live-status').textContent = `Camera error: ${err.message}`;
  }
});

$('coach-video-file').addEventListener('change', async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  stopLivePose();
  liveVideo.src = URL.createObjectURL(file);
  liveVideo.hidden = false;
  await liveVideo.play().catch(() => {});
  $('coach-live-status').textContent = `Tracking ${file.name} (3 FPS).`;
  liveTimer = setInterval(samplePoseFrame, 330);
});

$('coach-stop').addEventListener('click', stopLivePose);

// ============================================================================
// 3. MATCH TELEMETRY POSITION REVIEW (CLIENT-SIDE)
// ============================================================================
$('coach-form').addEventListener('submit', async (e) => {
  e.preventDefault();
  const statusEl = $('coach-status');
  statusEl.hidden = true;
  const file = $('coach-file').files[0];
  if (!file) return;

  try {
    const data = JSON.parse(await file.text());
    const slot = $('coach-player').value;
    const stream = data.telemetry_stream || [];
    let total = 0;
    let nearNet = 0;
    let deep = 0;

    for (const frame of stream) {
      const players = frame.players || [];
      const p = players.find((item) => item.id === slot || item.slot === slot || item.track_label === slot);
      const y = p?.court_ft?.[1] ?? p?.y_ft;
      if (typeof y !== 'number' || !Number.isFinite(y)) continue;
      total += 1;
      const distFromNet = Math.abs(y - 22);
      if (distFromNet <= 10) nearNet += 1;
      if (distFromNet > 15) deep += 1;
    }

    if (!total) throw new Error(`No calibrated court positions found for ${slot} in this JSON.`);
    const nearPct = Math.round((nearNet / total) * 100);
    const deepPct = Math.round((deep / total) * 100);

    $('coach-summary').textContent = `Analyzed ${total} tracked frames for ${slot}.`;
    $('coach-line').textContent = `${nearPct}%`;
    $('coach-deep').textContent = `${deepPct}%`;
    $('coach-focus').textContent = nearPct >= 55
      ? 'Strong NVZ presence — you consistently control the kitchen line.'
      : 'Work on advancing behind your third-shot drop to reduce time spent deep.';
    $('coach-result').hidden = false;
  } catch (err) {
    statusEl.textContent = err.message;
    statusEl.hidden = false;
  }
});
