// Court-position coaching based on observed, calibrated player locations.
export function analyzeCoach(data, slot) {
  if (!data || !Array.isArray(data.telemetry_stream) || !data.telemetry_stream.length)
    throw new Error('This file has no telemetry frames. Choose a pipeline telemetry JSON file.');
  if (data.court?.calibrated !== true && data.court_calibrated !== true)
    throw new Error('The court is not calibrated. Calibrate the clip and run the pipeline first.');
  const frames = data.telemetry_stream;
  let observed = 0, nearLine = 0, deep = 0;
  for (const frame of frames) {
    if (!Array.isArray(frame?.players)) continue;
    const player = frame.players.find(p => p?.slot === slot);
    if (!player || player.is_coasting || !['near', 'far'].includes(player.side)) continue;
    const point = player.court_ft;
    if (!Array.isArray(point) || point.length < 2 || !point.slice(0, 2).every(Number.isFinite)) continue;
    const [x, y] = point;
    // Exclude extrapolated points outside the regulation court and across the net.
    if (x < 0 || x > 20 || y < 0 || y > 44 || (player.side === 'near' ? y < 22 : y > 22)) continue;
    observed++;
    const distanceFromNet = Math.abs(y - 22);
    if (distanceFromNet <= 10) nearLine++;
    if (distanceFromNet > 15) deep++;
  }
  if (!observed) throw new Error(`No usable calibrated observations for ${slot}. Choose another player or clip.`);
  const coverage = observed / frames.length;
  const linePct = Math.round(100 * nearLine / observed);
  const deepPct = Math.round(100 * deep / observed);
  let focus;
  if (coverage < 0.5) focus = 'Tracking coverage is limited. Review the video and improve calibration or visibility before drawing conclusions.';
  else if (linePct < 25) focus = 'This clip shows relatively little time near the kitchen line. Review whether there were safe chances to move forward after your shot.';
  else focus = 'This clip includes time near the kitchen line. Review how you recover to a balanced position after each shot.';
  return { observed, total: frames.length, coverage: Math.round(coverage * 100), linePct, deepPct, focus };
}

export function initCoach() {
  const form = document.getElementById('coach-form');
  if (!form) return;
  form.addEventListener('submit', async event => {
    event.preventDefault();
    const status = document.getElementById('coach-status');
    const result = document.getElementById('coach-result');
    result.hidden = true;
    status.textContent = '';
    try {
      const file = document.getElementById('coach-file').files[0];
      if (!file) throw new Error('Choose a telemetry JSON file first.');
      const data = JSON.parse(await file.text());
      const slot = document.getElementById('coach-player').value;
      const report = analyzeCoach(data, slot);
      document.getElementById('coach-summary').textContent = `${slot} · ${report.observed} of ${report.total} frames (${report.coverage}%) contain usable positions`;
      document.getElementById('coach-line').textContent = `${report.linePct}%`;
      document.getElementById('coach-deep').textContent = `${report.deepPct}%`;
      document.getElementById('coach-focus').textContent = report.focus;
      result.hidden = false;
    } catch (error) {
      status.textContent = error instanceof SyntaxError ? 'Could not read this JSON file. Choose a valid telemetry file.' : error.message;
    }
  });
}

// Angles are measured in the image plane, not in 3D space.
export function jointAngle(points, a, vertex, b, threshold = 0.35) {
  const p = [points[a], points[vertex], points[b]];
  if (p.some(point => !point || !point.every(Number.isFinite) || point[2] < threshold)) return null;
  const u = [p[0][0] - p[1][0], p[0][1] - p[1][1]];
  const v = [p[2][0] - p[1][0], p[2][1] - p[1][1]];
  const lengths = Math.hypot(...u) * Math.hypot(...v);
  if (lengths < 1e-6) return null;
  return Math.round(Math.acos(Math.max(-1, Math.min(1, (u[0]*v[0] + u[1]*v[1]) / lengths))) * 180 / Math.PI);
}

export function poseMeasurements(points) {
  const angle = (a, b, c) => jointAngle(points, a, b, c);
  const nose = points[0];
  const wrists = [points[9], points[10]].filter(p => p && p.every(Number.isFinite) && p[2] >= 0.35);
  const reach = !nose || !nose.every(Number.isFinite) || nose[2] < 0.35 || !wrists.length
    ? 'Not visible' : wrists.some(p => p[1] < nose[1]) ? 'Wrist above nose' : 'Wrists below nose';
  return { leftElbow: angle(5,7,9), rightElbow: angle(6,8,10), leftKnee: angle(11,13,15), rightKnee: angle(12,14,16), reach };
}

export function initLiveCoach() {
  const video = document.getElementById('coach-video');
  const canvas = document.getElementById('coach-pose-canvas');
  const status = document.getElementById('coach-live-status');
  const measurements = document.getElementById('coach-measurements');
  const fileInput = document.getElementById('coach-video-file');
  if (!video || !canvas) return;
  const ctx = canvas.getContext('2d');
  const snapshot = document.createElement('canvas');
  const edges = [[5,6],[5,7],[7,9],[6,8],[8,10],[5,11],[6,12],[11,12],[11,13],[13,15],[12,14],[14,16],[0,1],[0,2],[1,3],[2,4],[0,5],[0,6]];
  let stream = null, objectUrl = null, generation = 0;
  function stop() {
    generation++;
    if (stream) stream.getTracks().forEach(track => track.stop());
    stream = null;
    video.pause();
    video.srcObject = null;
    video.removeAttribute('src');
    video.load();
    if (objectUrl) URL.revokeObjectURL(objectUrl);
    objectUrl = null;
    video.hidden = true;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    measurements.replaceChildren();
  }
  async function run(token) {
    while (token === generation) {
      if (video.readyState < 2 || video.paused || video.ended) {
        if (video.ended) { status.textContent = 'Video finished. Press play to review it again.'; }
        await new Promise(resolve => setTimeout(resolve, 100));
        continue;
      }
      const scale = Math.min(1, 960 / video.videoWidth);
      snapshot.width = Math.round(video.videoWidth * scale);
      snapshot.height = Math.round(video.videoHeight * scale);
      snapshot.getContext('2d').drawImage(video, 0, 0, snapshot.width, snapshot.height);
      // Preserve the exact frame sent to inference so joints never drift onto another frame.
      const frame = snapshot.toDataURL('image/jpeg', 0.8);
      try {
        const response = await fetch('/api/coach/pose', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({image:frame.split(',')[1]})});
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || 'Pose request failed');
        if (token !== generation) return;
        const image = new Image();
        image.src = frame;
        await image.decode();
        if (token !== generation) return;
        canvas.width = data.width; canvas.height = data.height;
        ctx.drawImage(image, 0, 0);
        ctx.lineWidth = Math.max(2, data.width / 400);
        measurements.replaceChildren();
        for (const [index, points] of data.people.entries()) {
          ctx.strokeStyle = '#b9ff42'; ctx.fillStyle = '#ffffff';
          for (const [a,b] of edges) {
            if (points[a]?.[2] < 0.35 || points[b]?.[2] < 0.35 || !points[a] || !points[b]) continue;
            ctx.beginPath(); ctx.moveTo(points[a][0],points[a][1]); ctx.lineTo(points[b][0],points[b][1]); ctx.stroke();
          }
          const metrics = poseMeasurements(points);
          const visible = points.filter(p => p && p[2] >= 0.35);
          if (visible.length) {
            const x = Math.max(0, Math.min(...visible.map(p => p[0])));
            const y = Math.max(18, Math.min(...visible.map(p => p[1])) - 8);
            ctx.font = `bold ${Math.max(14, Math.round(data.width / 60))}px sans-serif`;
            ctx.lineWidth = 3; ctx.strokeStyle = '#10251a'; ctx.fillStyle = '#fff';
            ctx.strokeText(`Person ${index + 1}`, x, y); ctx.fillText(`Person ${index + 1}`, x, y);
          }
          const card = document.createElement('div');
          const degrees = value => value === null ? 'not visible' : `${value}°`;
          const heading = document.createElement('strong'); heading.textContent = `Person ${index + 1}`;
          const detail = document.createElement('p');
          detail.textContent = `Elbows L/R: ${degrees(metrics.leftElbow)} / ${degrees(metrics.rightElbow)} · Knees L/R: ${degrees(metrics.leftKnee)} / ${degrees(metrics.rightKnee)} · ${metrics.reach}`;
          card.append(heading, detail); measurements.append(card);
          for (const [x,y,confidence] of points) {
            if (confidence < 0.35) continue;
            ctx.beginPath(); ctx.arc(x,y,Math.max(3,data.width/250),0,Math.PI*2); ctx.fill();
          }
        }
        status.textContent = `${data.people.length} ${data.people.length === 1 ? 'person' : 'people'} detected in the latest analyzed frame.`;
      } catch (error) {
        if (token === generation) status.textContent = error.message || 'Unable to analyze the frame.';
        return;
      }
    }
  }
  document.getElementById('coach-camera').addEventListener('click', async () => {
    stop(); const token = generation;
    try {
      const selected = await navigator.mediaDevices.getUserMedia({video:true, audio:false});
      if (token !== generation) { selected.getTracks().forEach(track => track.stop()); return; }
      stream = selected; video.srcObject = stream; video.hidden = true;
      await video.play(); status.textContent = 'Starting pose detection…'; run(token);
    } catch (error) { if (token === generation) status.textContent = `Camera unavailable: ${error.message}`; }
  });
  fileInput.addEventListener('change', async () => {
    const file = fileInput.files[0]; stop();
    if (!file) return;
    const token = generation; objectUrl = URL.createObjectURL(file); video.src = objectUrl; video.hidden = false;
    try { await video.play(); status.textContent = 'Starting pose detection…'; run(token); }
    catch (error) { status.textContent = `Could not play video: ${error.message}`; }
  });
  document.getElementById('coach-stop').addEventListener('click', () => { stop(); fileInput.value = ''; status.textContent = 'Tracking stopped.'; });
  document.addEventListener('visibilitychange', () => { if (document.hidden && stream) { stop(); status.textContent = 'Camera stopped while the page was hidden.'; } });
  return stop;
}
