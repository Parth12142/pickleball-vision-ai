// Display-only tracking. Each detector response replaces all motion estimates.
const MAX_SEED_AGE = 0.65;
const MAX_FRAME_GAP = 0.1;

function project(matrix, x, y) {
  if (!matrix) return null;
  const row = i => matrix[i][0] * x + matrix[i][1] * y + matrix[i][2];
  const depth = row(2);
  return Math.abs(depth) > 1e-6 ? [row(0) / depth, row(1) / depth] : null;
}

// Search a small neighborhood for a compact yellow-green patch. A prediction
// only centers the search: no visible candidate means no marker on this frame.
function locateBall(image, center, diameter, radius) {
  const { data, width, height } = image;
  const [cx, cy] = center;
  const left = Math.max(0, Math.floor(cx - radius));
  const top = Math.max(0, Math.floor(cy - radius));
  const right = Math.min(width, Math.ceil(cx + radius));
  const bottom = Math.min(height, Math.ceil(cy + radius));
  const stride = right - left + 2;
  if (right <= left || bottom <= top) return null;

  // A one-pixel empty border lets each flood fill stop at the search boundary.
  const mask = new Uint8Array(stride * (bottom - top + 2));
  for (let y = top; y < bottom; y++) {
    let pixel = (y * width + left) * 4;
    let index = (y - top + 1) * stride + 1;
    for (let x = left; x < right; x++, pixel += 4, index++) {
      const red = data[pixel], green = data[pixel + 1], blue = data[pixel + 2];
      if (green >= 90 && green - blue >= 36 && red > blue - 8 &&
          red >= green * 0.42 && red <= green + 30) mask[index] = 1;
    }
  }

  const neighbors = [1, -1, stride, -stride];
  const stack = [];
  let best = null;
  let bestScore = Infinity;
  let secondScore = Infinity;
  for (let i = 0; i < mask.length; i++) {
    if (!mask[i]) continue;
    stack.push(i);
    mask[i] = 0;
    let count = 0, sumX = 0, sumY = 0;
    let minX = right, maxX = left, minY = bottom, maxY = top;
    while (stack.length) {
      const cell = stack.pop();
      const x = left + cell % stride - 1;
      const y = top + Math.floor(cell / stride) - 1;
      count++;
      sumX += x;
      sumY += y;
      minX = Math.min(minX, x);
      maxX = Math.max(maxX, x);
      minY = Math.min(minY, y);
      maxY = Math.max(maxY, y);
      for (const step of neighbors) {
        if (mask[cell + step]) {
          mask[cell + step] = 0;
          stack.push(cell + step);
        }
      }
    }
    const w = maxX - minX + 1, h = maxY - minY + 1;
    if (count < Math.max(4, diameter * diameter * 0.03) || count < 0.33 * w * h ||
        Math.max(w, h) > 2.3 * diameter || Math.max(w, h) > 4 * Math.min(w, h)) continue;
    const x = sumX / count + 0.5, y = sumY / count + 0.5;
    const distance = Math.hypot(x - cx, y - cy);
    if (distance > radius) continue;
    const score = distance + Math.abs(Math.sqrt(count) - diameter * 0.65);
    if (score < bestScore) {
      secondScore = bestScore;
      bestScore = score;
      best = [x, y];
    } else {
      secondScore = Math.min(secondScore, score);
    }
  }
  return secondScore - bestScore < diameter * 0.5 ? null : best;
}

// Follow the shirt and head with a sparse block match. Test coarse translations
// first, then refine around the best offset at single-pixel resolution.
function movePlayer(player, previous, image, dt, matrix) {
  const [left, top, right, bottom] = player.box;
  const { data, width, height } = image;
  const radius = Math.max(5, Math.round(Math.min(width * dt * 0.36, (bottom - top) * 0.22, 40)));
  const step = Math.max(2, Math.round(radius / 4));
  const samples = [];
  for (let row = 0; row < 10; row++) {
    const y = Math.floor(top + (bottom - top) * (0.04 + row * 0.055));
    if (y < radius || y >= height - radius) continue;
    for (let col = 0; col < 9; col++) {
      const x = Math.floor(left + (right - left) * (0.18 + col * 0.08));
      if (x >= radius && x < width - radius) samples.push((y * width + x) * 4);
    }
  }
  if (samples.length < 25) return null;
  let best = Infinity, dx = 0, dy = 0;
  function search(cx, cy, span, increment) {
    for (let y = cy - span; y <= cy + span; y += increment) {
      for (let x = cx - span; x <= cx + span; x += increment) {
        if (Math.abs(x) > radius || Math.abs(y) > radius) continue;
        const offset = (y * width + x) * 4;
        let error = 0;
        for (const i of samples) {
          error += Math.abs(previous[i] - data[i + offset])
                 + Math.abs(previous[i + 1] - data[i + offset + 1])
                 + Math.abs(previous[i + 2] - data[i + offset + 2]);
        }
        const cost = error / (3 * samples.length) + 0.12 * (Math.abs(x) + Math.abs(y));
        if (cost < best) {
          best = cost;
          dx = x;
          dy = y;
        }
      }
    }
  }
  search(0, 0, step * 4, step);
  search(dx, dy, step, 1);
  if (best > 38) return null;
  return {
    slot: player.slot, side: player.side,
    box: [left + dx, top + dy, right + dx, bottom + dy],
    court_ft: project(matrix, (left + right) / 2 + dx, bottom + dy),
  };
}

export class MotionTracker {
  update({ image, time, detection }) {
    if (detection) {
      this.seedTime = time;
      this.matrix = detection.homography;
      this.players = detection.players;
      this.ball = null;
      if (detection.ball) {
        const { pixel, box } = detection.ball;
        const diameter = Math.max(5, (box[2] - box[0] + box[3] - box[1]) / 2);
        if (locateBall(image, pixel, diameter, diameter)) {
          this.ball = { pixel, diameter, velocity: [0, 0], time };
        }
      }
      this.previous = image.data;
      this.time = time;
      return detection;
    }

    const dt = time - this.time;
    if (!this.previous || dt <= 0 || dt > MAX_FRAME_GAP || time - this.seedTime > MAX_SEED_AGE) {
      this.previous = null;
      return null;
    }
    this.players = this.players.map(p => movePlayer(p, this.previous, image, dt, this.matrix)).filter(Boolean);
    this.previous = image.data;
    this.time = time;
    let ball = null;
    if (this.ball) {
      const { pixel, diameter, velocity } = this.ball;
      const elapsed = time - this.ball.time;
      const center = pixel.map((v, i) => v + velocity[i] * elapsed);
      const radius = Math.min(130, Math.max(diameter * 2, image.width * elapsed * 1.35));
      // Brief blur can hide the ball. Keep searching for up to 100 ms,
      // leaving the marker blank until current pixels support it again.
      const next = elapsed <= MAX_FRAME_GAP && locateBall(image, center, diameter, radius);
      if (next) {
        this.ball.velocity = next.map((v, i) => (v - pixel[i]) / elapsed);
        this.ball.pixel = next;
        this.ball.time = time;
        ball = { pixel: next, court_ft: project(this.matrix, ...next) };
      } else if (elapsed > MAX_FRAME_GAP) {
        this.ball = null;
      }
    }
    return { players: this.players, ball, estimated: true };
  }
}
