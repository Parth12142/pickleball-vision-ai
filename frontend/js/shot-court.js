import { OrbitControls, PerspectiveCamera, Vector3 } from './vendor/three-camera.js';

const ink = { A: '#66f4c7', B: '#ffad69', track: '#a6c8ff' };
const playerInk = { P1: '#af5ff5', P2: '#23d7f5', P3: '#f5465f', P4: '#ffaf19' };
const radius = 70;
const defaultTarget = new Vector3(0, 1, 0);
const views = {
  baseline: [0, 0.54, 1],
  far: [0, 0.54, -1],
  side: [1, 0.22, 0],
};

// The tracker uses feet from the far-left corner, with height above the floor.
// Center the virtual court at the origin and make the vertical axis Y.
function world(x, y, height = 0) {
  return new Vector3(x - 10, height, y - 22);
}

function netHeight(x) {
  return 34 / 12 + Math.min(1, ((x - 10) / 10) ** 2) / 6;
}

function clamp(value, lo, hi) {
  return Math.max(lo, Math.min(hi, value));
}

function plausiblePoint(xy, z = 0) {
  return (
    Array.isArray(xy) && xy.length === 2
    && Number.isFinite(xy[0]) && Number.isFinite(xy[1])
    && xy[0] >= -12 && xy[0] <= 32
    && xy[1] >= -16 && xy[1] <= 60
    && Number.isFinite(z) && z >= 0 && z <= 25
  );
}

export function createCourt(canvas, onSelect, onHover) {
  const context = canvas.getContext('2d');
  const camera = new PerspectiveCamera(40, 1, 0.1, 260);
  camera.position.set(0, 32, 60);
  const orbit = new OrbitControls(camera, canvas);
  orbit.enablePan = true;
  orbit.panSpeed = 0.85;
  orbit.minDistance = 28;
  orbit.maxDistance = 135;
  orbit.maxPolarAngle = Math.PI / 2 - 0.04;
  orbit.target.copy(defaultTarget);

  let width = 0, height = 0;
  let flatBounds = { minX: -4, maxX: 24, minY: -5, maxY: 49 };
  let rally, active, ball, framePlayers = [];
  let overview = false;
  let angle = 'top';
  const plan = () => angle === 'top' || rally?.flat;
  let showPlayers = true;
  let bounds = [];
  let targets = [];
  let hoveredKey = null;
  let selectedTarget = null;
  let animId = null;

  const tmpVec = new Vector3();

  function cancelAnim() {
    if (animId != null) {
      cancelAnimationFrame(animId);
      animId = null;
    }
  }

  function clampTarget() {
    orbit.target.x = clamp(orbit.target.x, -14, 14);
    orbit.target.y = clamp(orbit.target.y, 0, 8);
    orbit.target.z = clamp(orbit.target.z, -26, 26);
  }

  function setView(view, animate = true) {
    const dir = views[view] || views.baseline;
    cancelAnim();
    const wasPlan = plan();
    angle = view;
    orbit.enabled = !plan();
    if (plan()) {
      draw();
      return;
    }
    const goalPos = new Vector3(...dir).setLength(radius).add(defaultTarget);
    if (wasPlan || !animate || !width || !height) {
      orbit.target.copy(defaultTarget);
      camera.position.copy(goalPos);
      orbit.update();
      draw();
      return;
    }
    const startPos = camera.position.clone();
    const startTarget = orbit.target.clone();
    const t0 = performance.now();
    const duration = 220;
    const step = now => {
      const u = clamp((now - t0) / duration, 0, 1);
      const ease = 1 - (1 - u) ** 3;
      camera.position.lerpVectors(startPos, goalPos, ease);
      orbit.target.lerpVectors(startTarget, defaultTarget, ease);
      orbit.update();
      draw();
      if (u < 1) {
        animId = requestAnimationFrame(step);
      } else {
        animId = null;
      }
    };
    animId = requestAnimationFrame(step);
  }

  function setRally(next) {
    rally = next;
    active = ball = null;
    framePlayers = [];
    selectedTarget = null;
    hoveredKey = null;
    orbit.enabled = !plan();
    bounds = [world(0, 0), world(20, 0), world(20, 44), world(0, 44), world(10, 22, 6)];
    let minX = -3, maxX = 23, minY = -8, maxY = 52;
    for (const point of [...rally.paths.flatMap(path => path.points), ...rally.bounces, ...(rally.markers || [])]) {
      const z = point.z ?? 0;
      if (!plausiblePoint(point.xy, z)) continue;
      bounds.push(world(point.xy[0], point.xy[1], z));
      minX = Math.min(minX, point.xy[0] - 2);
      maxX = Math.max(maxX, point.xy[0] + 2);
      minY = Math.min(minY, point.xy[1] - 2);
      maxY = Math.max(maxY, point.xy[1] + 2);
    }
    flatBounds = { minX, maxX, minY, maxY };
    draw();
  }

  function fitCamera() {
    // Fit the default orbit radius around court center; user zoom/pan moves freely.
    camera.aspect = width / height;
    const inverse = camera.quaternion.clone().invert();
    let maxAbsX = 0.08, maxAbsY = 0.08;
    for (const vertex of bounds) {
      const p = tmpVec.copy(vertex).sub(defaultTarget).applyQuaternion(inverse);
      const denom = radius - p.z;
      if (denom <= 5) continue;
      maxAbsX = Math.max(maxAbsX, Math.abs(p.x / denom));
      maxAbsY = Math.max(maxAbsY, Math.abs(p.y / denom));
    }
    const scale = Math.min(width * 0.44 / maxAbsX, Math.max(80, height - 74) * 0.46 / maxAbsY);
    camera.zoom = clamp(scale * 2 * Math.tan(camera.fov * Math.PI / 360) / height, 0.35, 6);
    camera.updateProjectionMatrix();
    camera.updateMatrixWorld();
  }

  function camZ(x, y, z = 0) {
    return tmpVec.set(x - 10, z, y - 22).applyMatrix4(camera.matrixWorldInverse).z;
  }

  function perspScale(x, y, z = 0) {
    if (plan()) return 1;
    const d = Math.max(12, -camZ(x, y, z));
    return clamp(radius / d, 0.65, 1.55);
  }

  function project(x, y, z = 0) {
    if (plan()) {
      const spanX = Math.max(26, flatBounds.maxX - flatBounds.minX);
      const spanY = Math.max(52, flatBounds.maxY - flatBounds.minY);
      const cx = (flatBounds.minX + flatBounds.maxX) / 2;
      const cy = (flatBounds.minY + flatBounds.maxY) / 2;
      const scale = Math.min((width - 70) / spanX, (height - 26) / spanY);
      return [width / 2 + (x - cx) * scale, height / 2 + (y - cy) * scale];
    }
    const p = world(x, y, z).project(camera);
    return [width / 2 + p.x * width / 2, height / 2 - p.y * height / 2];
  }

  function line(vertices, color, size, fill) {
    if (vertices.length < 2) return;
    context.beginPath();
    context.moveTo(vertices[0][0], vertices[0][1]);
    for (let i = 1; i < vertices.length; i++) context.lineTo(vertices[i][0], vertices[i][1]);
    if (fill) {
      context.closePath();
      context.fillStyle = fill;
      context.fill();
    }
    if (size && color) {
      context.lineWidth = size;
      context.strokeStyle = color;
      context.stroke();
    }
  }

  function dot(at, r, color, border, size = 1.5) {
    context.beginPath();
    context.arc(at[0], at[1], r, 0, Math.PI * 2);
    if (color) {
      context.fillStyle = color;
      context.fill();
    }
    if (border) {
      context.strokeStyle = border;
      context.lineWidth = size;
      context.stroke();
    }
  }

  function diamond(at, r, fill, stroke) {
    context.beginPath();
    context.moveTo(at[0], at[1] - r);
    context.lineTo(at[0] + r, at[1]);
    context.lineTo(at[0], at[1] + r);
    context.lineTo(at[0] - r, at[1]);
    context.closePath();
    if (fill) {
      context.fillStyle = fill;
      context.fill();
    }
    if (stroke) {
      context.strokeStyle = stroke;
      context.lineWidth = 1.6;
      context.stroke();
    }
  }

  function chevron(from, to, color, size) {
    const dx = to[0] - from[0], dy = to[1] - from[1];
    const len = Math.hypot(dx, dy);
    if (len < 6) return;
    const ux = dx / len, uy = dy / len;
    const mx = (from[0] + to[0]) / 2, my = (from[1] + to[1]) / 2;
    const wing = Math.max(4.5, size * 1.9);
    context.beginPath();
    context.moveTo(mx - ux * wing - uy * wing * 0.6, my - uy * wing + ux * wing * 0.6);
    context.lineTo(mx + ux * wing * 0.45, my + uy * wing * 0.45);
    context.lineTo(mx - ux * wing + uy * wing * 0.6, my - uy * wing - ux * wing * 0.6);
    context.strokeStyle = color;
    context.lineWidth = Math.max(1.5, size * 0.72);
    context.stroke();
  }

  function drawFloor() {
    const rect = (a, b, y, end) => [project(a, y), project(b, y), project(b, end), project(a, end)];
    const white = '#d1e6ed';
    line(rect(-3, 23, -4, 48), '#315059', 1, '#132f38');
    for (let i = -2; i <= 22; i += 2) line([project(i, -4), project(i, 48)], '#24444d', 0.6);
    for (let i = -2; i <= 46; i += 2) line([project(-3, i), project(23, i)], '#24444d', 0.6);
    line(rect(0, 20, 0, 44), white, 1.6, '#20524f');
    line(rect(0, 20, 15, 29), white, 1.2, '#24405a');
    for (const [a, b] of [[0, 15], [29, 44]]) {
      line([project(10, a), project(10, b)], white, 1.2);
    }
    if (ball?.region && !overview) {
      const [x0, y0, x1, y1] = ball.region;
      line(rect(x0, x1, y0, y1), null, 0, '#bcff5c38');
    }
    if (plan()) {
      line([project(-1, 22), project(21, 22)], '#eefbff', 2);
      context.fillStyle = '#b1cbd3';
      context.textAlign = 'right';
      context.textBaseline = 'middle';
      context.font = '600 11px system-ui, sans-serif';
      for (const [label, y] of [['FAR', 8], ['NEAR', 36]]) {
        const [left, top] = project(0, y);
        context.fillText(label, left - 22, top);
      }
    }
  }

  function queueNet(drawables) {
    // Split the 22ft net into 1ft vertical strips so balls and players behind
    // the net render behind it and balls/players in front render cleanly over it.
    for (let x = -1; x < 21; x += 1) {
      const x1 = x, x2 = x + 1;
      const z1 = netHeight(x1), z2 = netHeight(x2);
      const midZ = (z1 + z2) / 2;
      drawables.push({
        depth: camZ((x1 + x2) / 2, 22, midZ * 0.5),
        render() {
          const b1 = project(x1, 22, 0), b2 = project(x2, 22, 0);
          const t1 = project(x1, 22, z1), t2 = project(x2, 22, z2);
          line([t1, t2, b2, b1], null, 0, '#03161cb8');
          for (const vx of [x1, x1 + 0.5]) {
            line([project(vx, 22, 0), project(vx, 22, netHeight(vx))], '#aacdd240', 0.6);
          }
          for (let h = 0.5; h < 2.8; h += 0.5) {
            line([project(x1, 22, h), project(x2, 22, h)], '#aacdd240', 0.6);
          }
          line([t1, t2], '#eefbff', 2);
        },
      });
    }
    for (const px of [-1, 21]) {
      drawables.push({
        depth: camZ(px, 22, 1.6),
        render() {
          line([project(px, 22, 0), project(px, 22, 3.2)], '#b6cdd0', 3);
        },
      });
    }
  }

  function queuePlayers(drawables) {
    if (!showPlayers || !framePlayers.length) return;
    for (const player of framePlayers) {
      const [px, py] = player.xy;
      const color = playerInk[player.slot] || ink[player.team] || ink.track;
      const base = project(px, py, 0);
      const ps = perspScale(px, py, 0);
      // Ground footprint ring always lies on the court surface.
      dot(base, 5.2 * ps, color + '26', color + 'b0', 1.2);
      const label = player.slot || (player.team ? 'T' + player.team : 'P');
      const renderFigure = () => {
        if (plan()) {
          dot(base, 6, color + '38', color, 1.6);
          context.font = '600 9.5px system-ui, sans-serif';
          context.textAlign = 'center';
          context.textBaseline = 'middle';
          context.fillStyle = '#e8f7fb';
          context.fillText(label, base[0], base[1] - 11);
          return;
        }
        const torso = project(px, py, 4.1);
        const head = project(px, py, 5.15);
        const s = perspScale(px, py, 2.5);
        line([base, torso], color + '90', Math.max(2, 3.6 * s));
        dot(head, Math.max(2.6, 3.6 * s), '#0d222b', color, 1.5);
        context.font = '600 10px system-ui, sans-serif';
        context.textAlign = 'center';
        context.textBaseline = 'bottom';
        context.fillStyle = '#e8f7fbee';
        context.fillText(label, head[0], head[1] - Math.max(4, 5 * s));
      };
      if (plan()) {
        renderFigure();
      } else {
        drawables.push({ depth: camZ(px, py, 2.4), render: renderFigure });
      }
    }
  }

  function queuePath(path, drawables) {
    const focused = active === path.first;
    const baseAlpha = active == null || focused ? 1 : 0.45;
    const color = !overview && plan() ? '#daff57' : (ink[path.team] || ink.track);
    const duration = plan() ? 0.54 : 1.1;
    const visible = !overview && ball
      ? path.points.filter(p => p.frame <= ball.frame && p.t >= ball.t - duration)
      : path.points;
    if (visible.length < 2) return;
    const pts = visible.map(p => project(p.xy[0], p.xy[1], plan() ? 0 : p.z));
    const size = focused ? 3.3 : 2.1;
    const chevronIndex = visible.length >= 4 && (overview || ball?.direction)
      ? Math.floor(visible.length * 0.55) : -1;

    // Subtle vertical height drop-lines on the focused 3D arc so height reads from any angle.
    if (!plan() && focused && visible.length >= 3) {
      const step = Math.max(2, Math.floor(visible.length / 5));
      for (let i = step; i < visible.length - 1; i += step) {
        const pt = visible[i];
        if (!pt.z || pt.z < 0.5) continue;
        const floorPt = project(pt.xy[0], pt.xy[1], 0);
        const airPt = pts[i];
        drawables.push({
          depth: camZ(pt.xy[0], pt.xy[1], pt.z * 0.5) - 0.02,
          render() {
            context.save();
            context.globalAlpha = 0.32;
            context.setLineDash([2, 3]);
            line([floorPt, airPt], color, 1);
            context.setLineDash([]);
            dot(floorPt, 2, color);
            context.restore();
          },
        });
      }
    }

    for (let i = 1; i < visible.length; i++) {
      const p0 = visible[i - 1], p1 = visible[i];
      const seg = [pts[i - 1], pts[i]];
      targets.push({
        type: 'path',
        key: 'path:' + path.first,
        priority: 1,
        segment: seg,
        frame: path.first,
        data: path,
      });
      const fade = !overview && ball
        ? clamp(0.25 + 0.75 * (1 - (ball.t - p1.t) / duration), 0.25, 1)
        : 1;
      const segAlpha = baseAlpha * fade;
      const isFilled = p1.estimated || p0.estimated || p1.filled || p0.filled;
      const drawArrow = i === chevronIndex;
      const renderSeg = () => {
        context.save();
        context.globalAlpha = segAlpha;
        line(seg, '#091c29aa', size + 1.5);
        if (isFilled) context.setLineDash([3, 4]);
        line(seg, color, size);
        context.setLineDash([]);
        if (drawArrow) chevron(seg[0], seg[1], color, size);
        context.restore();
      };
      if (plan()) {
        renderSeg();
      } else {
        const mx = (p0.xy[0] + p1.xy[0]) / 2;
        const my = (p0.xy[1] + p1.xy[1]) / 2;
        const mz = ((p0.z ?? 0) + (p1.z ?? 0)) / 2;
        drawables.push({ depth: camZ(mx, my, mz), render: renderSeg });
      }
    }
  }

  function queueContacts(drawables) {
    const contacts = rally.contacts || [];
    for (const c of contacts) {
      if (!overview && (!ball || c.t > ball.t || ball.t - c.t > 1.0)) continue;
      const z = plan() ? 0 : (c.z ?? 0);
      const screen = project(c.xy[0], c.xy[1], z);
      const ps = perspScale(c.xy[0], c.xy[1], z);
      const color = ink[c.team] || ink.track;
      const alpha = !overview && ball ? clamp(1 - (ball.t - c.t) / 1.0, 0.2, 1) : 0.9;
      targets.push({
        type: 'contact',
        key: 'contact:' + c.frame,
        priority: 2,
        segment: [screen, screen],
        frame: c.frame,
        data: c,
      });
      const renderContact = () => {
        context.save();
        context.globalAlpha = alpha;
        diamond(screen, (overview ? 4.2 : 5.5) * ps, '#0b1b23', color);
        context.restore();
      };
      if (plan()) {
        renderContact();
      } else {
        drawables.push({ depth: camZ(c.xy[0], c.xy[1], z) + 0.05, render: renderContact });
      }
    }
  }

  function queueNetCrossings(drawables) {
    if (plan()) return;
    const crossings = rally.net_crossings || [];
    for (const c of crossings) {
      if (c.clearance_in == null) continue;
      const isRelevant = overview
        ? (active == null || c.first === active)
        : (c.first === active && ball && ball.t >= c.t - 0.05 && ball.t - c.t <= 1.2);
      if (!isRelevant) continue;
      const screen = project(c.x, 22, c.z);
      const ps = perspScale(c.x, 22, c.z);
      const cleared = c.clearance_in >= 0;
      const ringColor = cleared ? '#7cf7cf' : '#ff7b7b';
      const label = (cleared ? '+' : '') + Math.round(c.clearance_in) + '"';
      drawables.push({
        depth: camZ(c.x, 22, c.z) + 0.08,
        render() {
          dot(screen, 3.6 * ps, '#0b1b23', ringColor, 1.5);
          if (!overview || c.first === active) {
            context.font = '600 10px system-ui, sans-serif';
            context.textAlign = 'center';
            context.textBaseline = 'bottom';
            const padX = 4, textW = context.measureText(label).width;
            const bx = screen[0] - textW / 2 - padX;
            const by = screen[1] - 18;
            context.fillStyle = '#0b1b23d8';
            context.fillRect(bx, by, textW + padX * 2, 13);
            context.fillStyle = ringColor;
            context.fillText(label, screen[0], screen[1] - 6);
          }
        },
      });
    }
  }

  function queueBounces(drawables) {
    for (const point of rally.bounces) {
      if (!overview && (!ball || point.t > ball.t || ball.t - point.t > 1.2)) continue;
      const screen = project(point.xy[0], point.xy[1], 0);
      const ps = perspScale(point.xy[0], point.xy[1], 0);
      const alpha = !overview && ball ? clamp(1 - (ball.t - point.t) / 1.2, 0.22, 1) : 1;
      const key = 'bounce:' + point.frame;
      const isHighlighted = hoveredKey === key || selectedTarget?.key === key;
      const border = point.in_court === false
        ? '#ff7575'
        : (overview ? (ink[point.team] || ink.track) : (ink[point.team] || ink.A));
      const r = (overview ? 4.8 : 7.5) * ps + (isHighlighted ? 2.2 : 0);
      targets.push({
        type: 'bounce',
        key,
        priority: 3,
        segment: [screen, screen],
        frame: point.frame,
        data: point,
      });
      const renderBounce = () => {
        context.save();
        context.globalAlpha = alpha;
        if (isHighlighted) dot(screen, r + 4.5, border + '30');
        dot(screen, r, '#10242d', border, isHighlighted ? 2.6 : 2);
        if (point.in_court === false) {
          dot(screen, Math.max(1.8, r * 0.35), '#ff7575');
        }
        context.restore();
      };
      if (plan()) {
        renderBounce();
      } else {
        drawables.push({ depth: camZ(point.xy[0], point.xy[1], 0) + 0.03, render: renderBounce });
      }
    }
  }

  function queueBall(drawables) {
    if (!ball) return;
    const z = plan() ? 0 : (ball.z ?? 0);
    const screen = project(ball.xy[0], ball.xy[1], z);
    const ps = perspScale(ball.xy[0], ball.xy[1], z);
    if (!plan() && ball.z != null) {
      const shadow = project(ball.xy[0], ball.xy[1], 0);
      const sps = perspScale(ball.xy[0], ball.xy[1], 0);
      dot(shadow, 4.2 * sps, '#051a20b8');
      drawables.push({
        depth: camZ(ball.xy[0], ball.xy[1], z * 0.5) + 0.04,
        render() {
          context.save();
          context.setLineDash([2, 3]);
          line([shadow, screen], '#f7ffaeaa', 1.2);
          context.setLineDash([]);
          context.restore();
        },
      });
    }
    const renderBall = () => {
      dot(screen, 13 * ps, '#e6fa6433');
      if (ball.estimated || ball.filled) {
        dot(screen, 6.4 * ps, '#0b1b23', '#ecff67', 2.2);
        return;
      }
      dot(screen, 6.4 * ps, '#ecff67', '#243424', 1.4);
      dot([screen[0] - 1.5 * ps, screen[1] - 2 * ps], 1.7 * ps, 'white');
    };
    if (plan()) {
      renderBall();
    } else {
      drawables.push({ depth: camZ(ball.xy[0], ball.xy[1], z) + 0.12, render: renderBall });
    }
  }

  function draw() {
    if (!width || !height || !rally) return;
    context.clearRect(0, 0, width, height);
    context.lineCap = context.lineJoin = 'round';
    if (!plan()) fitCamera();
    drawFloor();
    targets = [];
    const drawables = [];
    if (!plan()) queueNet(drawables);
    queuePlayers(drawables);
    if (overview) {
      for (const path of rally.paths) if (path.first !== active) queuePath(path, drawables);
    }
    for (const path of rally.paths) if (path.first === active) queuePath(path, drawables);
    queueContacts(drawables);
    queueNetCrossings(drawables);
    queueBounces(drawables);
    queueBall(drawables);
    if (!plan()) {
      drawables.sort((a, b) => a.depth - b.depth);
      for (const item of drawables) item.render();
    }
  }

  function nearest(event) {
    const { left, top } = canvas.getBoundingClientRect();
    const x = event.clientX - left, y = event.clientY - top;
    let winner = null;
    for (const target of targets) {
      const [[a, b], [c, d]] = target.segment;
      const dx = c - a, dy = d - b;
      const fraction = ((x - a) * dx + (y - b) * dy) / (dx * dx + dy * dy || 1);
      const t = Math.min(1, Math.max(0, fraction));
      const distance = Math.hypot(a + dx * t - x, b + dy * t - y);
      const hitRadius = target.type === 'bounce' ? 13 : target.type === 'contact' ? 11 : 9;
      if (distance <= hitRadius) {
        if (!winner || target.priority > winner.priority
            || (target.priority === winner.priority && distance < winner.distance)) {
          winner = { ...target, distance };
        }
      }
    }
    return winner;
  }

  const observer = new ResizeObserver(([entry]) => {
    ({ width, height } = entry.contentRect);
    const scale = Math.min(2, window.devicePixelRatio || 1);
    canvas.width = Math.round(width * scale);
    canvas.height = Math.round(height * scale);
    context.setTransform(scale, 0, 0, scale, 0, 0);
    draw();
  });
  observer.observe(canvas);
  orbit.addEventListener('change', () => {
    clampTarget();
    draw();
  });
  let press;
  canvas.onpointerdown = event => {
    cancelAnim();
    press = event.isPrimary ? [event.clientX, event.clientY] : null;
  };
  canvas.onpointermove = event => {
    if (press && Math.hypot(event.clientX - press[0], event.clientY - press[1]) > 4) press = null;
    const hit = event.buttons ? null : nearest(event);
    canvas.style.cursor = hit ? 'pointer' : plan() ? 'default' : event.buttons ? 'grabbing' : 'grab';
    const nextKey = hit?.key || null;
    if (nextKey !== hoveredKey) {
      hoveredKey = nextKey;
      if (onHover) onHover(hit);
      draw();
    }
  };
  canvas.onpointerleave = () => {
    if (hoveredKey !== null) {
      hoveredKey = null;
      if (onHover) onHover(null);
      draw();
    }
  };
  canvas.onpointerup = event => {
    const wasClick = Boolean(press);
    const hit = press && nearest(event);
    press = null;
    if (hit) {
      selectedTarget = hit;
      draw();
      onSelect(hit.frame, hit);
    } else if (wasClick && selectedTarget) {
      selectedTarget = null;
      draw();
      onSelect(null, null);
    }
  };
  setView('top', false);

  return {
    setView,
    setRally,
    showAll(enabled) {
      overview = enabled;
      draw();
    },
    setShowPlayers(enabled) {
      showPlayers = enabled;
      draw();
    },
    update(point, selected, players = []) {
      if (ball === point && active === selected && framePlayers === players) return;
      ball = point;
      active = selected;
      framePlayers = players;
      draw();
    },
    snapshot() {
      const out = document.createElement('canvas');
      out.width = canvas.width;
      out.height = canvas.height;
      const ctx = out.getContext('2d');
      ctx.fillStyle = '#0b1b23';
      ctx.fillRect(0, 0, out.width, out.height);
      ctx.drawImage(canvas, 0, 0);
      return out.toDataURL('image/png');
    },
    destroy() {
      cancelAnim();
      observer.disconnect();
      orbit.dispose();
      canvas.onpointerdown = canvas.onpointermove = canvas.onpointerup = canvas.onpointerleave = null;
    },
  };
}
