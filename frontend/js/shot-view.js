let current;
let review;
let cachedKey = null;
let cachedPayload = null;

const template = `
  <div class="shot-head">
    <strong>Ball X-ray</strong>
    <select aria-label="Rally" class="shot-rallies"></select>
    <button type="button" class="shot-players" aria-pressed="true" hidden>Players</button>
    <button type="button" class="shot-mode" aria-pressed="false">Show all paths</button>
    <button type="button" class="shot-save" title="Save X-ray PNG snapshot">PNG</button>
  </div>
  <div class="shot-scene">
    <output aria-live="off"><strong></strong><span></span></output>
    <canvas aria-label="Ball paths and bounce locations on the pickleball court"></canvas>
    <div class="shot-angles">
      <button type="button" data-angle="top" aria-pressed="true">Top</button>
      <button type="button" data-angle="baseline" title="Near baseline (reset pan)">Baseline</button>
      <button type="button" data-angle="far" title="Far baseline">Far</button>
      <button type="button" data-angle="side">Side</button>
    </div>
  </div>
  <div class="shot-inspect" aria-live="polite" hidden></div>
  <div class="shot-key" hidden>
    <select aria-label="Jump to path" class="shot-picker"></select>
    <span data-key="A">Team A</span><span data-key="B">Team B</span>
    <span data-key="track">Unassigned</span><span data-key="bounce">Bounce (In)</span>
    <span data-key="out">Bounce (Out)</span><span data-key="contact">Hit</span>
    <span data-key="filled">Estimated segment</span>
  </div>
  <div class="shot-note"></div>`;

function closeCourt() {
  current?.abort();
  current = null;
  const root = document.getElementById('shot-view');
  root.hidden = true;
  root.replaceChildren();
}

export function clearShotView() {
  review?.abort();
  review = null;
  closeCourt();
  const tools = document.getElementById('shot-tools');
  tools.hidden = true;
  tools.replaceChildren();
}

function formatBounceBadge(point) {
  const parts = ['Bounce'];
  if (point.in_court === true) {
    parts.push(point.margin_in != null ? `IN (+${Math.abs(point.margin_in).toFixed(1)}")` : 'IN');
  } else if (point.in_court === false) {
    parts.push(point.margin_in != null ? `OUT (${Math.abs(point.margin_in).toFixed(1)}")` : 'OUT');
  }
  if (point.speed) parts.push(`${Math.round(point.speed)} mph`);
  return parts.join(' · ');
}

function formatInspect(target) {
  if (!target) return '';
  const { type, data } = target;
  if (type === 'bounce') {
    const parts = ['Bounce'];
    if (data.in_court === true) {
      parts.push(`IN (${Math.abs(data.margin_in ?? 0).toFixed(1)}" inside ${data.nearest_line || 'line'})`);
    } else if (data.in_court === false) {
      parts.push(`OUT (${Math.abs(data.margin_in ?? 0).toFixed(1)}" past ${data.nearest_line || 'line'})`);
    }
    if (data.xy) parts.push(`(${data.xy[0].toFixed(1)}, ${data.xy[1].toFixed(1)}) ft`);
    if (data.speed) parts.push(`${Math.round(data.speed)} mph`);
    parts.push(`Frame ${data.frame}`);
    return parts.join(' · ');
  }
  if (type === 'contact') {
    const label = data.kind === 'serve' ? 'Serve' : data.kind === 'volley' ? 'Volley' : 'Paddle hit';
    const parts = [label];
    if (data.team) parts.push(`Team ${data.team}`);
    if (data.z != null) parts.push(`~${data.z.toFixed(1)} ft`);
    parts.push(`Frame ${data.frame}`);
    return parts.join(' · ');
  }
  if (type === 'path') {
    const parts = [data.team ? `Team ${data.team} shot` : 'Unassigned path'];
    if (data.peak_height != null) parts.push(`Peak ${data.peak_height.toFixed(1)} ft`);
    if (data.peak_speed != null) parts.push(`${Math.round(data.peak_speed)} mph`);
    if (data.net_clearance_in != null) {
      const sign = data.net_clearance_in >= 0 ? '+' : '';
      parts.push(`Net ${sign}${Math.round(data.net_clearance_in)}"`);
    }
    parts.push(`Frame ${data.first}`);
    return parts.join(' · ');
  }
  return '';
}

export function setupShotView(result, jumpToCall, frameAtPlayhead, formatDuration) {
  clearShotView();
  const label = document.getElementById('clip-run-label');
  const timing = result.processing_timing;
  label.hidden = !timing?.fresh_run || timing.reused_review_s != null || !!result.reused_review_from;
  label.textContent = label.hidden ? '' :
    `Fresh run · ${timing.total_s.toFixed(2)} s server time · ${timing.detection_cache_hits} detection cache hits`;
  if (!result.review?.revision) return;
  const cacheKey = `${result.clip}::${result.review.revision}`;
  if (cachedKey !== cacheKey) {
    cachedKey = null;
    cachedPayload = null;
  }
  review = new AbortController();
  const { signal } = review;
  const tools = document.getElementById('shot-tools');
  const video = document.getElementById('clip-output');
  const scored = video.src;
  tools.innerHTML = `
    <div title="Player and ball tracking, court calibration and bounce checks">Tracking<strong class="shot-tracking"></strong></div>
    <div>Rally analysis<strong class="shot-scoring"></strong></div>
    <div title="Separate server time to load saved tracking and prepare the replay">X-ray<strong class="shot-duration" role="status">Not run</strong></div>
    <button type="button" aria-controls="shot-view" aria-expanded="false">Run X-ray</button>
    <span class="shot-error" role="alert" hidden></span>`;
  if (result.older_minimap) {
    const note = document.createElement('span');
    note.className = 'shot-archive';
    note.textContent = 'This saved video uses the older map. Choose Fresh run on the original clip to rebuild it.';
    tools.append(note);
  }
  const features = result.processing_timing?.features || [];
  const tracking = features.filter(f => ['players', 'ball', 'court', 'bounce_3d'].includes(f.key));
  tools.querySelector('.shot-tracking').textContent = tracking.length
    ? formatDuration(tracking.reduce((sum, feature) => sum + feature.seconds, 0)) : '—';
  tools.querySelector('.shot-scoring').textContent = formatDuration(features.find(f => f.key === 'scoring')?.seconds);
  const duration = tools.querySelector('.shot-duration');
  const button = tools.querySelector('button');
  const error = tools.querySelector('.shot-error');
  tools.hidden = false;

  function formatXrayTime(ms) {
    return ms < 1000
      ? (ms < 1 ? '<1 ms' : Math.round(ms) + ' ms')
      : formatDuration(ms / 1000);
  }

  function switchCamera(url) {
    if (!url) return;
    const resolved = new URL(url, window.location.href).href;
    if (video.src === resolved) return;
    const time = video.currentTime;
    const playing = !video.paused;
    const restore = () => {
      if (Number.isFinite(time) && time > 0) {
        video.currentTime = Number.isFinite(video.duration) ? Math.min(time, video.duration) : time;
      }
      if (playing) video.play().catch(() => {});
    };
    video.addEventListener('loadedmetadata', restore, { once: true, signal });
    video.src = resolved;
  }

  async function openPayload(payload, fromCache) {
    const { shot_view, xray_time_ms, reviewed_preview_url } = payload;
    if (!shot_view?.some(r => r.paths.length || r.bounces.length || r.markers?.length)) {
      throw new Error('No usable ball path. Check the four court corners and retrack the clip.');
    }
    await showShotView(result, shot_view, jumpToCall, frameAtPlayhead);
    if (signal.aborted) return;
    switchCamera(reviewed_preview_url);
    duration.textContent = fromCache
      ? formatXrayTime(xray_time_ms) + ' (cached)'
      : formatXrayTime(xray_time_ms);
    button.textContent = 'Hide X-ray';
    button.setAttribute('aria-expanded', 'true');
  }

  button.onclick = async () => {
    if (current) {
      closeCourt();
      switchCamera(scored);
      button.setAttribute('aria-expanded', 'false');
      button.textContent = cachedPayload ? 'Show X-ray' : 'Run X-ray again';
      return;
    }
    button.disabled = true;
    error.hidden = true;
    try {
      if (cachedKey === cacheKey && cachedPayload) {
        await openPayload(cachedPayload, true);
        return;
      }
      button.textContent = 'Building X-ray…';
      duration.textContent = 'Running…';
      const response = await fetch('/api/clip-xray', {
        method: 'POST', signal, headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ clip: result.clip, revision: result.review.revision }),
      });
      const data = await response.json();
      if (signal.aborted) return;
      if (!response.ok || !data.ok) throw new Error(data.error || 'Could not run X-ray.');
      cachedKey = cacheKey;
      cachedPayload = data.result;
      await openPayload(data.result, false);
    } catch (failure) {
      if (signal.aborted) return;
      closeCourt();
      error.textContent = failure.message;
      error.hidden = false;
      duration.textContent = 'Unavailable';
      button.textContent = 'Retry X-ray';
    } finally {
      button.disabled = false;
    }
  };
}

async function showShotView(result, rallies, jumpToCall, frameAtPlayhead) {
  const root = document.getElementById('shot-view');
  const video = document.getElementById('clip-output');
  root.hidden = false;
  const controller = new AbortController();
  current = controller;
  const { signal } = controller;
  try {
    const { createCourt } = await import('./shot-court.js');
    if (signal.aborted) return;
    root.innerHTML = template;
    const find = selector => root.querySelector(selector);
    const rallyPicker = find('.shot-rallies');
    const pathPicker = find('.shot-picker');
    const playersToggle = find('.shot-players');
    const mode = find('.shot-mode');
    const saveBtn = find('.shot-save');
    const key = find('.shot-key');
    const inspect = find('.shot-inspect');
    const position = find('output strong');
    const details = find('output span');
    let rally, samples, pinnedInspect = '';

    function showInspect(target, pin = false) {
      const text = formatInspect(target);
      if (pin) pinnedInspect = text;
      const shown = text || pinnedInspect;
      inspect.textContent = shown;
      inspect.hidden = !shown;
    }

    const court = createCourt(
      find('canvas'),
      (frame, hit) => {
        showInspect(hit, true);
        if (frame != null) seek(frame);
      },
      hit => showInspect(hit, false),
    );
    signal.addEventListener('abort', () => court.destroy());

    function seek(frame) {
      const path = rally.paths.find(p => p.first === frame);
      if (result.review && result.score_call !== 'No rally') {
        jumpToCall(frame);
      } else {
        video.pause();
        video.currentTime = path?.points[0].t ?? samples.get(frame)?.t ?? rally.start;
      }
      const players = rally.players?.[String(frame)] || [];
      court.update(samples.get(frame), samples.get(frame)?.first ?? frame, players);
    }

    function display(next) {
      rally = next;
      pinnedInspect = '';
      inspect.hidden = true;
      rallyPicker.value = String(rallies.indexOf(rally));
      court.setRally(rally);
      samples = new Map((rally.markers || []).map(point => [point.frame, point]));
      const choices = new Map();
      const keys = new Set();
      for (const path of rally.paths) {
        choices.set(path.first, path);
        keys.add(path.team || 'track');
        for (const point of path.points) {
          if (point.filled || point.estimated) keys.add('filled');
          samples.set(point.frame, { ...point, first: path.first });
        }
      }
      for (const point of rally.bounces) {
        keys.add(point.in_court === false ? 'out' : 'bounce');
        if (!samples.has(point.frame)) samples.set(point.frame, point);
      }
      if (rally.contacts?.length) keys.add('contact');
      root.querySelectorAll('[data-key]').forEach(item => {
        item.hidden = !keys.has(item.dataset.key);
      });
      pathPicker.replaceChildren(new Option('Jump to path', ''));
      for (const [frame, path] of choices) {
        const team = path.team ? 'Team ' + path.team : 'Unassigned';
        const extra = path.peak_speed ? ` · ${Math.round(path.peak_speed)} mph` : '';
        const firstSample = samples.get(frame) || path.points[0];
        pathPicker.add(new Option(firstSample.t.toFixed(2) + ' s · ' + team + extra, frame));
      }
      pathPicker.hidden = !choices.size;
      const hasPlayers = Boolean(rally.players && Object.keys(rally.players).length);
      playersToggle.hidden = !hasPlayers;
      find('.shot-angles').hidden = rally.flat;
      const note = rally.flat ? '2D estimates only.' : 'Height and depth estimated from one camera.';
      const hint = rally.flat ? '' : ' Drag a 3D view to rotate.';
      find('.shot-note').textContent = (rally.reviewed ? 'Reviewed contacts. ' : '') +
        note + ' Left and right are from the near baseline. A hollow ball marks an estimate.' + hint;
    }

    const fps = result.review?.fps || 30;
    function sync(time) {
      const t = time + 0.0005;
      const next = rallies.find(r => t >= r.start && t < r.end);
      if (next && next !== rally) display(next);
      const frame = result.review ? frameAtPlayhead(time, result.review) : Math.floor(t * fps);
      const point = next ? samples.get(frame) : null;
      const players = next && rally.players ? (rally.players[String(frame)] || []) : [];
      const info = [];
      if (point) {
        const where = point.location || 'Ball in play';
        position.textContent = [where, point.direction].filter(Boolean).join('  ·  ');
        if (point.bounce) {
          info.push(formatBounceBadge(point));
        } else {
          if (point.filled) info.push('Interpolated');
          else if (point.area_only) info.push('Area estimate');
          else if (point.z == null) info.push('2D estimate');
          else if (point.estimated) info.push('Estimate');
          if (point.z != null) info.push('~' + point.z.toFixed(1) + ' ft high');
          if (Math.round(point.speed) > 0) info.push(Math.round(point.speed) + ' mph');
        }
      } else {
        position.textContent = next ? 'Tracking gap' : t < rally.start ? 'Before rally' : 'Rally ended';
      }
      details.textContent = info.join(' · ');
      court.update(point, point?.first ?? null, players);
    }

    playersToggle.onclick = () => {
      const enabled = playersToggle.getAttribute('aria-pressed') !== 'true';
      playersToggle.setAttribute('aria-pressed', String(enabled));
      court.setShowPlayers(enabled);
    };
    mode.onclick = () => {
      const all = key.hidden;
      key.hidden = !all;
      mode.textContent = all ? 'Follow ball' : 'Show all paths';
      mode.setAttribute('aria-pressed', String(all));
      court.showAll(all);
    };
    saveBtn.onclick = () => {
      const link = document.createElement('a');
      const stem = (result.clip || 'clip').replace(/\.[^.]+$/, '').replace(/[^a-zA-Z0-9_-]+/g, '_');
      link.download = `ball-xray-${stem}.png`;
      link.href = court.snapshot();
      link.click();
    };
    rallyPicker.hidden = rallies.length < 2;
    rallies.forEach((_, index) => rallyPicker.add(new Option('Rally ' + (index + 1), index)));
    display(rallies[0]);
    rallyPicker.onchange = () => {
      display(rallies[Number(rallyPicker.value)]);
      seek(rally.first);
    };
    pathPicker.onchange = () => {
      if (pathPicker.value) seek(Number(pathPicker.value));
      pathPicker.value = '';
    };
    find('.shot-angles').onclick = event => {
      const angle = event.target.dataset.angle;
      if (!angle) return;
      root.querySelectorAll('[data-angle]').forEach(el => el.setAttribute('aria-pressed', String(el.dataset.angle === angle)));
      court.setView(angle);
    };
    let callback;
    const tick = (_, metadata) => {
      sync(metadata?.mediaTime ?? video.currentTime);
      if (video.paused || signal.aborted) return;
      callback = video.requestVideoFrameCallback
        ? video.requestVideoFrameCallback(tick) : requestAnimationFrame(tick);
    };
    function stop() {
      if (video.cancelVideoFrameCallback) video.cancelVideoFrameCallback(callback);
      else cancelAnimationFrame(callback);
    }
    signal.addEventListener('abort', stop);
    video.addEventListener('play', () => {
      stop();
      tick();
    }, { signal });
    video.addEventListener('pause', () => {
      stop();
      sync(video.currentTime);
    }, { signal });
    video.addEventListener('seeked', () => sync(video.currentTime), { signal });
    tick();
  } catch (error) {
    controller.abort();
    throw new Error('The X-ray viewer could not load. Please retry.', { cause: error });
  }
}
