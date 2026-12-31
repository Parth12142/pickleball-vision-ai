import { draw, sourcePoint } from './display.js';
import { BufferedPlayback } from './playback.js';

const $ = id => document.getElementById(id);
const pixels = document.createElement('canvas');
const capture = pixels.getContext('2d', { willReadFrequently: true });
const snapshot = $('snapshot');
const seek = $('seek');
const preferences = $('preferences');
let video = document.querySelector('video');
let config;
let source;
let sourceVersion = 0;
let session;
let running = false;
let preparing = false;
let startPending = false;
let pins = null;
let result = null;
let shownTime = 0;
let updateTimes = [];
let playback;
let frameRequest;
let seekTimer;

function notice(message) {
  $('notice').hidden = !message;
  $('notice').querySelector('span').textContent = message || '';
}

function clock(seconds) {
  const whole = Math.floor(seconds || 0);
  return Math.floor(whole / 60) + ':' + String(whole % 60).padStart(2, '0');
}

function updateTime(time = video.currentTime) {
  $('current').textContent = clock(time);
  if (!source?.stream && video.duration) {
    seek.value = time;
    seek.style.setProperty('--played', (100 * time / video.duration) + '%');
  }
}

function refreshControls() {
  const camera = !!source?.stream;
  const ready = !!source && !pins && !preparing;
  $('state').dataset.active = ready;
  $('state').textContent = running ? 'Tracking' : preparing ? 'Preparing' : pins ? 'Calibrating' : ready ? 'Ready' : 'Idle';
  $('start').disabled = !source || (!!pins && !orderedCourt());
  $('playButton').disabled = !ready;
  $('calibrate').disabled = !source || !!pins;
  $('cameraButton').querySelector('span').textContent = camera ? 'Disconnect' : 'Camera';
  $('sourceIcon').setAttribute('href', camera ? '#camera' : '#clip');
  $('start').classList.toggle('running', running);
  const action = running ? 'Stop tracking' : startPending ? 'Cancel start' : 'Start tracking';
  $('start').querySelector('span').textContent = action;
  $('start').querySelector('use').setAttribute('href', running ? '#stop' : '#play');
  $('playButton').setAttribute('aria-label', running ? 'Pause tracking' : action);
  $('playButton').querySelector('use').setAttribute('href', running ? '#pause' : '#play');
  $('controls').hidden = !!pins;
  $('pinControls').hidden = !pins;
  $('overlay').classList.toggle('pinning', !!pins);
  $('empty').hidden = !!source;
  $('busy').hidden = !preparing;
  $('busy').textContent = startPending ? 'Starting tracking…' : 'Checking frame…';
  $('mapHint').hidden = !ready || !!source.corners;
  seek.disabled = !source || camera;
  seek.hidden = $('repeat').hidden = camera;
  $('duration').textContent = camera ? 'Camera' : clock(video.duration);
  $('resolution').textContent = source ? video.videoWidth + ' × ' + video.videoHeight : '';
}

function redraw() {
  snapshot.hidden = !running && !result;
  $('estimate').hidden = !result?.estimated && (!running || $('sync').checked);
  draw(video, result, pins && (orderedCourt() || pins));
}

function showResult(data) {
  result = data;
  $('players').textContent = result?.players.length ?? '—';
  $('ballState').textContent = result ? 'Ball lost' : '—';
  if (result?.ball) $('ballState').textContent = result.estimated ? 'Estimated' : 'Detected';
  redraw();
}

function resetSession() {
  clearTimeout(seekTimer);
  playback?.stop();
  playback = null;
  session = crypto.randomUUID();
  running = preparing = false;
  startPending = false;
  video.pause();
  updateTimes = [];
  $('age').textContent = $('rate').textContent = '—';
  showResult(null);
  refreshControls();
}

function readImage() {
  const width = video.videoWidth;
  const height = video.videoHeight;
  if (width * height > 4096 * 2160) throw new Error('Choose a clip or camera up to 4K.');
  if (!width || !height || video.readyState < 2) return null;
  if (pixels.width !== width || pixels.height !== height) {
    pixels.width = width;
    pixels.height = height;
  }
  capture.clearRect(0, 0, width, height);
  capture.drawImage(video, 0, 0);
  const image = capture.getImageData(0, 0, width, height);
  return image.data[3] ? image : null;
}

function present({ image, time, captured }, data) {
  if (snapshot.width !== image.width || snapshot.height !== image.height) {
    snapshot.width = image.width;
    snapshot.height = image.height;
  }
  snapshot.getContext('2d').putImageData(image, 0, 0);
  shownTime = time;
  updateTime(time);
  if (running) {
    $('busy').hidden = true;
    $('age').textContent = Math.round(performance.now() - captured);
  }
  showResult(data);
}

function failed(token, error) {
  if (token !== session) return;
  resetSession();
  notice(error.name === 'TimeoutError' ? 'The tracker took too long. Press Start tracking to retry.' : error.message);
}

async function analyze(token, { image, time }) {
  // Old CPU work can outlive a seek. Submit only the current session's frame.
  if (frameRequest) await frameRequest.catch(() => {});
  if (token !== session) return;
  const { width, height } = image;
  frameRequest = fetch('/api/frame', {
    method: 'POST',
    headers: { 'X-Frame': JSON.stringify({ session: token, width, height, time, corners: source.corners }) },
    body: new Blob([image.data], { type: 'application/octet-stream' }),
    signal: AbortSignal.timeout(60000),
  });
  const response = await frameRequest;
  const data = await response.json();
  if (session !== token) return;
  if (!response.ok) throw new Error(data.error);
  if (!source.corners && data.corners) {
    source.corners = data.corners;
    refreshControls();
  }
  if (running) {
    updateTimes.push(performance.now());
    if (updateTimes.length > 10) updateTimes.shift();
    const elapsed = updateTimes.at(-1) - updateTimes[0];
    if (elapsed > 0) $('rate').textContent = (1000 * (updateTimes.length - 1) / elapsed).toFixed(1);
  }
  return data;
}

async function preview(playWhenReady = false) {
  resetSession();
  if (!source || pins) return;
  preparing = true;
  startPending = playWhenReady;
  refreshControls();
  const token = session;
  try {
    const started = performance.now();
    // A paused clip may fire loadeddata before the first image is paintable.
    let image = readImage();
    while (!image) {
      if (performance.now() - started > 2000) throw new Error('Could not read this video frame.');
      await new Promise(requestAnimationFrame);
      if (token !== session) return;
      image = readImage();
    }
    const frame = { image, time: video.currentTime };
    const data = await analyze(token, frame);
    if (token !== session) return;
    present(frame, data);
    preparing = false;
    if (startPending) return start();
    refreshControls();
  } catch (error) {
    failed(token, error);
  }
}

async function start() {
  if (running || preparing || !source || pins) return;
  resetSession();
  notice('');
  if (video.ended) video.currentTime = 0;
  shownTime = video.currentTime;
  running = true;
  refreshControls();
  const token = session;
  try {
    snapshot.width = video.videoWidth;
    snapshot.height = video.videoHeight;
    snapshot.getContext('2d').drawImage(video, 0, 0);
    snapshot.hidden = false;
    $('busy').hidden = false;
    $('busy').textContent = 'Buffering…';
    playback = new BufferedPlayback(video, readImage, frame => analyze(token, frame),
      present, finish, error => failed(token, error));
    playback.start();
    await video.play();
  } catch (error) {
    failed(token, error);
  }
}

function finish() {
  // The decoder can reach the end while the last half second is still queued.
  if ($('repeat').getAttribute('aria-pressed') === 'true') return startOver();
  playback.stop();
  playback = null;
  session = crypto.randomUUID();
  running = false;
  updateTime();
  refreshControls();
}

function pause() {
  if (source.stream) preview();
  else seekClip(shownTime);
}

function release(input) {
  input?.stream?.getTracks().forEach(track => track.stop());
  if (input?.url) URL.revokeObjectURL(input.url);
}

function disconnect() {
  sourceVersion++;
  pins = null;
  resetSession();
  release(source);
  source = null;
  video.srcObject = null;
  video.removeAttribute('src');
  video.load();
  $('name').textContent = 'Video source';
  seek.value = 0;
  seek.style.setProperty('--played', '0%');
  $('current').textContent = '0:00';
  refreshControls();
}

function readCourt(key, fallback) {
  try {
    const saved = JSON.parse(localStorage.getItem(key));
    if (validCourt(saved)) return saved;
  } catch { /* Storage can be disabled in private browsers. */ }
  return validCourt(fallback) ? fallback : null;
}

async function loadSource(input, version) {
  const next = document.createElement('video');
  next.muted = next.playsInline = next.disablePictureInPicture = true;
  try {
    await new Promise((resolve, reject) => {
      next.onloadeddata = resolve;
      next.onerror = () => reject(new Error('Cannot play this video. Try an H.264 MP4 or WebM clip.'));
      if (input.stream) {
        next.srcObject = input.stream;
        next.play().catch(reject);
      } else {
        next.src = input.url;
      }
    });
    if (version !== sourceVersion) return release(input);
    next.pause();
    resetSession();
    release(source);
    video.replaceWith(next);
    video = next;
    source = input;
    pins = null;
    const track = source.stream?.getVideoTracks()[0];
    const key = track?.getSettings().deviceId || source.key;
    const storageKey = () => 'pickviz-live:' + JSON.stringify([key, video.videoWidth, video.videoHeight]);
    source.storage = storageKey();
    source.corners = readCourt(source.storage, source.corners);
    if (track) {
      track.onended = () => {
        if (source !== input) return;
        disconnect();
        notice('Camera disconnected. Reconnect it to start again.');
      };
    }
    video.onerror = () => {
      if (source === input) {
        disconnect();
        notice('The video stopped decoding. Try another clip.');
      }
    };
    video.onresize = () => {
      if (source !== input || !video.videoWidth || storageKey() === source.storage) return;
      source.corners = null;
      source.storage = storageKey();
      preview();
      notice('Video size changed. Check the court map before resuming.');
    };
    $('name').textContent = source.name;
    $('name').title = source.name;
    seek.max = source.stream ? 1 : video.duration;
    notice('');
    updateTime();
    if (source.stream && !source.corners) calibrate();
    else preview();
  } catch (error) {
    release(input);
    if (version === sourceVersion) notice(error.message);
  }
}

function startOver() {
  resetSession();
  video.currentTime = 0;
  start();
}

async function loadSample() {
  const version = ++sourceVersion;
  try {
    const response = await fetch('/sample.mp4');
    if (!response.ok) throw new Error('Sample unavailable. Open a local clip.');
    const url = URL.createObjectURL(await response.blob());
    await loadSource({ name: config.sample, key: 'sample', url, corners: config.corners }, version);
  } catch (error) {
    if (version === sourceVersion) notice(error.message);
  }
}

$('open').onclick = () => $('file').click();
$('file').onchange = () => {
  const file = $('file').files[0];
  if (!file) return;
  const key = [file.name, file.size, file.lastModified];
  loadSource({ name: file.name, key, url: URL.createObjectURL(file) }, ++sourceVersion);
  $('file').value = '';
};

$('cameraButton').onclick = async () => {
  if (source?.stream) return disconnect();
  const version = ++sourceVersion;
  notice('');
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1920 }, height: { ideal: 1080 } }, audio: false,
    });
    if (version !== sourceVersion) return release({ stream });
    await loadSource({ stream, key: 'camera', name: stream.getVideoTracks()[0].label || 'Camera' }, version);
  } catch (error) {
    if (version !== sourceVersion) return;
    notice(error.name === 'NotAllowedError'
      ? 'Allow camera access in your browser to connect.'
      : 'Could not open the camera. Check the connection and close other camera apps.');
  }
};

function validCourt(points) {
  if (!Array.isArray(points) || points.length !== 4) return false;
  if (points.some(([x, y]) => x < 0 || x > video.videoWidth || y < 0 || y > video.videoHeight)) return false;
  const [a, b, c, d] = points;
  if (a[0] >= b[0] || d[0] >= c[0] || a[1] >= d[1] || b[1] >= c[1]) return false;
  let twiceArea = 0;
  for (const [i, p] of points.entries()) {
    const q = points[(i + 1) % 4];
    const r = points[(i + 2) % 4];
    if ((q[0] - p[0]) * (r[1] - p[1]) <= (q[1] - p[1]) * (r[0] - p[0])) return false;
    twiceArea += p[0] * q[1] - q[0] * p[1];
  }
  return twiceArea >= 0.02 * video.videoWidth * video.videoHeight;
}

function orderedCourt() {
  if (pins.length !== 4) return null;
  // Keep the click sequence for Undo. The tracker expects clockwise corners
  // starting with the left end of the far baseline.
  const sorted = [...pins].sort((a, b) => a[1] - b[1]);
  const far = sorted.slice(0, 2).sort((a, b) => a[0] - b[0]);
  const near = sorted.slice(2).sort((a, b) => b[0] - a[0]);
  const corners = [...far, ...near];
  return validCourt(corners) ? corners : null;
}

function showPins() {
  const corners = orderedCourt();
  $('undo').disabled = !pins.length;
  $('save').disabled = !corners;
  refreshControls();
  $('instruction').textContent = pins.length < 4
    ? 'Click all four court corners in any order (' + pins.length + '/4)'
    : corners ? 'Court ready. Start tracking or save for preview.' : 'Use Undo and mark four distinct corners.';
  redraw();
}

function calibrate() {
  if (running && !source.stream) video.currentTime = shownTime;
  resetSession();
  notice('');
  pins = [];
  showPins();
}

$('calibrate').onclick = calibrate;
$('overlay').onclick = event => {
  if (!pins || pins.length === 4) return;
  const point = sourcePoint(video, event);
  if (point) pins.push(point);
  showPins();
};
$('undo').onclick = () => {
  pins.pop();
  showPins();
};
$('cancel').onclick = () => {
  pins = null;
  preview();
};
function saveCourt() {
  source.corners = orderedCourt();
  pins = null;
  try {
    localStorage.setItem(source.storage, JSON.stringify(source.corners));
  } catch {
    notice('Browser storage unavailable. These corners apply to this session only.');
  }
}
$('save').onclick = () => {
  saveCourt();
  preview();
};

$('start').onclick = () => {
  if (preparing) {
    startPending = !startPending;
    refreshControls();
    return;
  }
  if (pins) saveCourt();
  if (!running) start();
  else if (source.stream) disconnect();
  else seekClip(0);
};
$('playButton').onclick = () => running ? pause() : start();
$('repeat').onclick = () => {
  const active = $('repeat').getAttribute('aria-pressed') === 'true';
  $('repeat').setAttribute('aria-pressed', !active);
};
function seekClip(time) {
  resetSession();
  preparing = true;
  refreshControls();
  video.currentTime = time;
  updateTime();
  const token = session;
  seekTimer = setTimeout(() => {
    if (token !== session) return;
    if (video.seeking) video.addEventListener('seeked', () => {
      if (token === session) preview(startPending);
    }, { once: true });
    else preview(startPending);
  }, 140);
}
seek.oninput = () => seekClip(Number(seek.value));

async function expand(panel) {
  try {
    if (document.fullscreenElement) await document.exitFullscreen();
    else await panel.requestFullscreen();
  } catch {
    notice('Full screen is unavailable in this browser.');
  }
}
$('fullscreen').onclick = () => expand($('feed'));
$('mapExpand').onclick = () => expand(document.querySelector('.map'));
$('settings').onclick = () => preferences.showModal();
preferences.querySelector('button').onclick = () => preferences.close();
preferences.onchange = redraw;
$('sample').onclick = () => {
  preferences.close();
  loadSample();
};
$('notice').querySelector('button').onclick = () => notice('');
const resize = new ResizeObserver(redraw);
resize.observe($('stage'));
resize.observe($('map'));
window.addEventListener('pagehide', disconnect);

try {
  const response = await fetch('/api/config');
  config = await response.json();
  const backend = config.backend === 'openvino' ? 'OpenVINO' : 'PyTorch';
  $('backend').textContent = backend + ' · ' + config.device.toUpperCase();
  $('ballModel').textContent = config.ballModel + ' · ' + config.ballSize;
  $('playerModel').textContent = config.playerModel + ' · ' + config.playerSize;
  $('sample').disabled = !config.sample;
  if (config.sample && !sourceVersion) await loadSample();
  else refreshControls();
} catch {
  notice('Unable to connect to the live tracker. Check the server and reload.');
}
