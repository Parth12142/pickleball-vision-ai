const overlay = document.querySelector('#overlay');
const map = document.querySelector('#map');
const style = getComputedStyle(document.documentElement);
const color = name => style.getPropertyValue('--' + name).trim();
const near = color('near');
const far = color('far');
const lime = color('lime');

function surface(canvas) {
  const ratio = window.devicePixelRatio || 1;
  const width = Math.round(canvas.clientWidth * ratio);
  const height = Math.round(canvas.clientHeight * ratio);
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.setLineDash([]);
  ctx.clearRect(0, 0, canvas.clientWidth, canvas.clientHeight);
  return ctx;
}

// Calibration and detections use source pixels, including on letterboxed video.
function placement(video) {
  const scale = Math.min(overlay.clientWidth / video.videoWidth, overlay.clientHeight / video.videoHeight);
  return {
    scale,
    x: (overlay.clientWidth - video.videoWidth * scale) / 2,
    y: (overlay.clientHeight - video.videoHeight * scale) / 2,
  };
}

export function sourcePoint(video, event) {
  const { scale, x, y } = placement(video);
  const rect = overlay.getBoundingClientRect();
  const px = Math.round((event.clientX - rect.left - x) / scale);
  const py = Math.round((event.clientY - rect.top - y) / scale);
  if (px >= 0 && py >= 0 && px <= video.videoWidth && py <= video.videoHeight) return [px, py];
}

function disc(ctx, x, y, radius, fill, border, text) {
  ctx.beginPath();
  ctx.arc(x, y, radius, 0, Math.PI * 2);
  ctx.fillStyle = fill;
  ctx.fill();
  ctx.lineWidth = 1.8;
  ctx.strokeStyle = border;
  ctx.stroke();
  if (text) {
    ctx.font = 'bold ' + Math.round(radius * 0.8) + 'px Arial';
    ctx.fillStyle = '#071724';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(text, x, y + 0.8);
  }
}

function drawPins(ctx, points, scale) {
  ctx.beginPath();
  for (const [x, y] of points) ctx.lineTo(x * scale, y * scale);
  if (points.length === 4) {
    ctx.closePath();
    ctx.fillStyle = '#c1fc5520';
    ctx.fill();
  }
  ctx.strokeStyle = lime;
  ctx.lineWidth = 2;
  ctx.stroke();
  points.forEach(([x, y], i) => disc(ctx, x * scale, y * scale, 12, lime, '#0c1305', i + 1));
}

function drawPlayer(ctx, player, scale, compact) {
  const tint = player.side === 'near' ? near : far;
  const [left, top, right, bottom] = player.box.map(v => v * scale);
  const pad = compact ? 2 : 4;
  const edge = Math.min(compact ? 8 : 14, (right - left) * 0.35);
  ctx.beginPath();
  for (const [x, dx] of [[left - pad, 1], [right + pad, -1]]) {
    for (const [y, dy] of [[top - pad, 1], [bottom + pad, -1]]) {
      ctx.moveTo(x, y + dy * edge);
      ctx.lineTo(x, y);
      ctx.lineTo(x + dx * edge, y);
    }
  }
  ctx.lineJoin = 'round';
  ctx.strokeStyle = '#09101d70';
  ctx.lineWidth = compact ? 2.75 : 4;
  ctx.stroke();
  ctx.strokeStyle = tint;
  ctx.lineWidth = compact ? 1.5 : 2.5;
  ctx.stroke();

  const width = compact ? 23 : 32;
  const height = compact ? 15 : 21;
  const cx = (left + right) / 2;
  const y = Math.max(1, top - pad - height - 4);
  ctx.beginPath();
  ctx.roundRect(cx - width / 2, y, width, height, 5);
  ctx.fillStyle = tint;
  ctx.fill();
  ctx.font = compact ? 'bold 10px Arial' : 'bold 13px Arial';
  ctx.textBaseline = 'middle';
  ctx.textAlign = 'center';
  ctx.fillStyle = '#09131a';
  ctx.fillText(player.slot, cx, y + height / 2 + 1);
}

function drawMap(players, ball, estimated) {
  const ctx = surface(map);
  const w = map.clientWidth;
  const h = map.clientHeight;
  if (!w || !h) return;
  // Reserve the apron so players standing behind either baseline stay visible.
  const unit = Math.min(w / 34, h / 58);
  const left = w / 2 - 10 * unit;
  const top = h / 2 - 22 * unit;
  const width = 20 * unit;
  const height = 44 * unit;
  ctx.fillStyle = '#1d3951';
  ctx.fillRect(left, top, width, height);
  ctx.fillStyle = '#28516c';
  ctx.fillRect(left, top + 15 * unit, width, 14 * unit);
  ctx.lineWidth = 1.6;
  ctx.strokeStyle = '#b5d1e6';
  ctx.strokeRect(left, top, width, height);
  ctx.beginPath();
  for (const y of [15, 29]) {
    const line = top + y * unit;
    ctx.moveTo(left, line);
    ctx.lineTo(left + width, line);
    ctx.moveTo(w / 2, line);
    ctx.lineTo(w / 2, y === 15 ? top : top + height);
  }
  ctx.stroke();
  ctx.fillStyle = '#101820';
  ctx.fillRect(left - 6, h / 2 - 3, width + 12, 6);
  ctx.setLineDash([5, 3]);
  ctx.strokeStyle = '#e2eef7';
  ctx.beginPath();
  ctx.moveTo(left - 5, h / 2);
  ctx.lineTo(left + width + 5, h / 2);
  ctx.stroke();
  ctx.setLineDash(estimated ? [4, 3] : []);

  const radius = Math.max(10, Math.min(18, unit * 1.75));
  for (const player of players) {
    if (!player.court_ft) continue;
    const [x, y] = player.court_ft;
    const cy = Math.max(radius + 2, Math.min(h - radius - 2, top + y * unit));
    disc(ctx, left + x * unit, cy, radius, player.side === 'near' ? near : far, '#09131c', player.slot);
  }
  if (ball?.court_ft) {
    const [x, y] = ball.court_ft;
    ctx.shadowColor = lime;
    ctx.shadowBlur = 10;
    disc(ctx, left + x * unit, top + y * unit, radius * 0.48, lime, '#142409');
    ctx.shadowBlur = 0;
  }
}

export function draw(video, result, pins) {
  const players = document.querySelector('#showPlayers').checked ? result?.players ?? [] : [];
  const ball = document.querySelector('#showBall').checked ? result?.ball : null;
  drawMap(players, ball, result?.estimated);
  const ctx = surface(overlay);
  if (!video?.videoWidth) return;
  const { x, y, scale } = placement(video);
  ctx.translate(x, y);
  if (pins) return drawPins(ctx, pins, scale);

  const compact = overlay.clientWidth < 580;
  ctx.setLineDash(result?.estimated ? [5, 3] : []);
  for (const player of players) drawPlayer(ctx, player, scale, compact);
  if (ball) {
    const [bx, by] = ball.pixel.map(v => v * scale);
    const radius = compact ? 8 : 14;
    disc(ctx, bx, by, radius + 1, 'transparent', '#101a1480');
    disc(ctx, bx, by, radius, '#ccff551f', lime);
  }
}
