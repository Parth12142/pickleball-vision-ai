let current;
let review;

const template = `
  <div class="shot-head">
    <strong>Ball X-ray</strong>
    <select aria-label="Rally" class="shot-rallies"></select>
    <button type="button" class="shot-mode" aria-pressed="false">Show all paths</button>
  </div>
  <div class="shot-scene">
    <canvas aria-label="Ball paths and bounce locations on the pickleball court"></canvas>
    <output aria-live="off"></output>
    <div class="shot-angles">
      <button type="button" data-angle="baseline" title="Reset camera">Baseline</button>
      <button type="button" data-angle="side">Side</button>
      <button type="button" data-angle="top">Top</button>
    </div>
  </div>
  <div class="shot-key" hidden>
    <select aria-label="Jump to path" class="shot-picker"></select>
    <span data-key="A">Team A</span><span data-key="B">Team B</span>
    <span data-key="track">Unassigned</span><span data-key="bounce">Bounce</span>
    <span data-key="filled">Interpolated</span>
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

export function setupShotView(result, jumpToCall, frameAtPlayhead, formatDuration) {
  clearShotView();
  if (!result.review?.revision) return;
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
  const features = result.processing_timing?.features || [];
  const tracking = features.filter(f => ['players', 'ball', 'court', 'bounce_3d'].includes(f.key));
  tools.querySelector('.shot-tracking').textContent = tracking.length
    ? formatDuration(tracking.reduce((sum, feature) => sum + feature.seconds, 0)) : '—';
  tools.querySelector('.shot-scoring').textContent = formatDuration(features.find(f => f.key === 'scoring')?.seconds);
  const duration = tools.querySelector('.shot-duration');
  const button = tools.querySelector('button');
  const error = tools.querySelector('.shot-error');
  tools.hidden = false;

  function switchCamera(url) {
    if (!url || video.src === url) return;
    const time = video.currentTime;
    const playing = !video.paused;
    video.src = url;
    video.currentTime = time;
    if (playing) video.play().catch(() => {});
  }

  button.onclick = async () => {
    if (current) {
      closeCourt();
      switchCamera(scored);
      button.setAttribute('aria-expanded', 'false');
      button.textContent = 'Run X-ray again';
      return;
    }
    button.disabled = true;
    button.textContent = 'Building X-ray…';
    error.hidden = true;
    duration.textContent = 'Running…';
    try {
      const response = await fetch('/api/clip-xray', {
        method: 'POST', signal, headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ clip: result.clip, revision: result.review.revision }),
      });
      const data = await response.json();
      if (signal.aborted) return;
      if (!response.ok || !data.ok) throw new Error(data.error || 'Could not run X-ray.');
      const { shot_view, xray_time_ms, reviewed_preview_url } = data.result;
      if (!shot_view?.some(r => r.paths.length || r.bounces.length)) {
        throw new Error('No usable ball path. Check the four court corners and retrack the clip.');
      }
      await showShotView(result, shot_view, jumpToCall, frameAtPlayhead);
      if (signal.aborted) return;
      switchCamera(reviewed_preview_url);
      duration.textContent = xray_time_ms < 1000
        ? (xray_time_ms < 1 ? '<1 ms' : Math.round(xray_time_ms) + ' ms')
        : formatDuration(xray_time_ms / 1000);
      button.textContent = 'Hide X-ray';
      button.setAttribute('aria-expanded', 'true');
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
    const mode = find('.shot-mode');
    const key = find('.shot-key');
    const status = find('output');
    let rally, samples;
    const court = createCourt(find('canvas'), seek);
    signal.addEventListener('abort', () => court.destroy());

    function seek(frame) {
      const path = rally.paths.find(p => p.first === frame);
      if (result.review && result.score_call !== 'No rally') {
        jumpToCall(frame);
      } else {
        video.pause();
        video.currentTime = path?.points[0].t ?? samples.get(frame)?.t ?? rally.start;
      }
      court.update(samples.get(frame), frame);
    }

    function display(next) {
      rally = next;
      rallyPicker.value = String(rallies.indexOf(rally));
      court.setRally(rally);
      samples = new Map();
      const choices = new Map();
      const keys = new Set();
      for (const path of rally.paths) {
        choices.set(path.first, path.team);
        keys.add(path.team || 'track');
        for (const point of path.points) {
          if (point.filled) keys.add('filled');
          samples.set(point.frame, { ...point, first: path.first });
        }
      }
      for (const point of rally.bounces) {
        keys.add('bounce');
        if (!samples.has(point.frame)) samples.set(point.frame, point);
      }
      root.querySelectorAll('[data-key]').forEach(item => {
        item.hidden = !keys.has(item.dataset.key);
      });
      pathPicker.replaceChildren(new Option('Jump to path', ''));
      for (const [frame, team] of choices) {
        const label = team ? 'Team ' + team : 'Unassigned';
        pathPicker.add(new Option(samples.get(frame).t.toFixed(2) + ' s · ' + label, frame));
      }
      pathPicker.hidden = !choices.size;
      find('.shot-angles').hidden = rally.flat;
      const note = rally.reviewed ? 'Reviewed contacts · Estimated height' : 'Estimated height from one camera';
      find('.shot-note').textContent = rally.flat
        ? '2D positions only. Height unavailable for this rally.'
        : note + ' · Drag to rotate';
    }

    const fps = result.review?.fps || 30;
    function sync(time) {
      const t = time + 0.0005;
      const next = rallies.find(r => t >= r.start && t < r.end);
      if (next && next !== rally) display(next);
      const frame = result.review ? frameAtPlayhead(time, result.review) : Math.floor(t * fps);
      const point = next ? samples.get(frame) : null;
      const preview = t < rally.start ? rally.paths[0] : rally.paths.at(-1);
      let label = t < rally.start ? 'Before rally' : 'Rally ended';
      if (next) label = 'Tracking gap';
      if (point) {
        label = point.bounce ? 'Bounce' : rally.flat ? 'Ball in play' : '~' + point.z.toFixed(1) + ' ft high';
        if (point.filled) label += ' · Interpolated';
      }
      status.textContent = label;
      court.update(point, point?.first ?? (next ? null : preview?.first));
    }

    mode.onclick = () => {
      const all = key.hidden;
      key.hidden = !all;
      mode.textContent = all ? 'Follow ball' : 'Show all paths';
      mode.setAttribute('aria-pressed', String(all));
      court.showAll(all);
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
      if (event.target.dataset.angle) court.setView(event.target.dataset.angle);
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
