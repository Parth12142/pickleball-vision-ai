import { OrbitControls, PerspectiveCamera, Vector3 } from './vendor/three-camera.js';

const ink = { A: '#66f4c7', B: '#ffad69', track: '#a6c8ff' };
const radius = 70;
const views = { baseline: [0, 0.54, 1], side: [1, 0.18, 0], top: [0, 1, 0.001] };

// The tracker uses feet from the far-left corner, with height above the floor.
// Center the virtual court at the origin and make the vertical axis Y.
function world(x, y, height = 0) {
  return new Vector3(x - 10, height, y - 22);
}

export function createCourt(canvas, onSelect) {
  const context = canvas.getContext('2d');
  const camera = new PerspectiveCamera(40, 1, 0.1, 200);
  camera.position.set(0, 32, 60);
  const orbit = new OrbitControls(camera, canvas);
  orbit.enablePan = false;
  orbit.minDistance = 36;
  orbit.maxDistance = 120;
  orbit.maxPolarAngle = Math.PI / 2 - 0.04;
  orbit.target.set(0, 1, 0);
  let width = 0, height = 0;
  let centerX, centerY;
  let rally, active, ball;
  let overview = false;
  let bounds = [];
  let targets = [];

  function setView(view) {
    camera.position.set(...views[view]).setLength(radius).add(orbit.target);
    orbit.update();
    draw();
  }

  function setRally(next) {
    rally = next;
    active = ball = null;
    orbit.enabled = !rally.flat;
    bounds = [world(0, 0), world(20, 0), world(20, 44), world(0, 44), world(10, 22, 6)];
    for (const point of [...rally.paths.flatMap(path => path.points), ...rally.bounces]) {
      bounds.push(world(...point.xy, rally.flat ? 0 : point.z));
    }
    draw();
  }

  function fitCamera() {
    // Fit the default orbit radius. User zoom changes the actual distance.
    camera.aspect = width / height;
    const inverse = camera.quaternion.clone().invert();
    let left = Infinity, right = -Infinity, top = -Infinity, bottom = Infinity;
    for (const vertex of bounds) {
      const p = vertex.clone().sub(orbit.target).applyQuaternion(inverse);
      const x = p.x / (radius - p.z), y = p.y / (radius - p.z);
      left = Math.min(left, x);
      right = Math.max(right, x);
      top = Math.max(top, y);
      bottom = Math.min(bottom, y);
    }
    const scale = Math.min(width * 0.82 / (right - left), (height - 74) / (top - bottom));
    centerX = (width - scale * (left + right)) / 2;
    centerY = (height + scale * (top + bottom)) / 2 - 5;
    camera.zoom = scale * 2 * Math.tan(camera.fov * Math.PI / 360) / height;
    camera.updateProjectionMatrix();
    camera.updateMatrixWorld();
  }

  function project(x, y, z = 0) {
    if (rally.flat) {
      const scale = Math.min(width / 30, height / 54);
      return [width / 2 + (x - 10) * scale, height / 2 + (y - 22) * scale];
    }
    const p = world(x, y, z).project(camera);
    return [centerX + p.x * width / 2, centerY - p.y * height / 2];
  }

  function line(vertices, color, size, fill) {
    context.beginPath();
    context.moveTo(...vertices[0]);
    for (let i = 1; i < vertices.length; i++) context.lineTo(...vertices[i]);
    if (fill) {
      context.closePath();
      context.fillStyle = fill;
      context.fill();
    }
    if (size) {
      context.lineWidth = size;
      context.strokeStyle = color;
      context.stroke();
    }
  }

  function dot(at, r, color, border, size = 1.5) {
    context.beginPath();
    context.arc(...at, r, 0, Math.PI * 2);
    context.fillStyle = color;
    context.fill();
    if (border) {
      context.strokeStyle = border;
      context.lineWidth = size;
      context.stroke();
    }
  }

  function ground() {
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
    const tape = [];
    for (let i = -1; i <= 21; i++) {
      const z = 34 / 12 + Math.min(1, ((i - 10) / 10) ** 2) / 6;
      tape.push(project(i, 22, z));
    }
    if (!rally.flat) {
      line([...tape, project(21, 22), project(-1, 22)], null, 0, '#03161ccc');
      for (let i = -1; i <= 21; i += 0.5) {
        line([project(i, 22), project(i, 22, 2.84)], '#aacdd24d', 0.65);
      }
      for (let z = 0.4; z < 2.8; z += 0.4) {
        line([project(-1, 22, z), project(21, 22, z)], '#aacdd24d', 0.65);
      }
      for (const i of [-1, 21]) line([project(i, 22), project(i, 22, 3.2)], '#b6cdd0', 3);
    }
    line(tape, '#eefbff', 2);
  }

  function flight(path) {
    const focused = active === path.first;
    context.globalAlpha = active == null || focused ? 1 : 0.48;
    const color = overview ? ink[path.team] || ink.track : ink.A;
    const visible = !overview && ball
      ? path.points.filter(p => p.frame <= ball.frame && p.t >= ball.t - 0.6)
      : path.points;
    if (visible.length < 2) return;
    const points = visible.map(p => project(...p.xy, p.z));
    const size = focused ? 3.4 : 2.1;
    line(points, '#091c29aa', size + 1.6);
    for (let i = 1; i < points.length; i++) {
      const segment = [points[i - 1], points[i]];
      targets.push({ segment, first: path.first });
      if (visible[i].filled || visible[i - 1].filled) context.setLineDash([3, 4]);
      line(segment, color, size);
      context.setLineDash([]);
    }
    context.globalAlpha = 1;
  }

  function draw() {
    if (!width || !height || !rally) return;
    context.clearRect(0, 0, width, height);
    context.lineCap = context.lineJoin = 'round';
    if (!rally.flat) fitCamera();
    ground();
    targets = [];
    if (overview) {
      for (const path of rally.paths) if (path.first !== active) flight(path);
    }
    for (const path of rally.paths) if (path.first === active) flight(path);
    for (const point of rally.bounces) {
      if (!overview && (!ball || point.t > ball.t || ball.t - point.t > 0.35)) continue;
      const screen = project(...point.xy);
      dot(screen, overview ? 4 : 9, '#10242d', overview ? ink[point.team] || ink.track : ink.A, 2);
      targets.push({ segment: [screen, screen], first: point.frame });
    }
    if (ball) {
      const screen = project(...ball.xy, ball.z);
      if (!rally.flat) {
        const shadow = project(...ball.xy);
        dot(shadow, 4, '#051a20aa');
        context.setLineDash([2, 3]);
        line([shadow, screen], '#f7ffaeaa', 1.2);
        context.setLineDash([]);
      }
      dot(screen, 13, '#e6fa6433');
      dot(screen, 6.5, '#ecff67', '#243424');
      dot([screen[0] - 1.5, screen[1] - 2], 1.7, 'white');
    }
  }

  function nearest(event) {
    const { left, top } = canvas.getBoundingClientRect();
    const x = event.clientX - left, y = event.clientY - top;
    let best = 10, frame = null;
    for (const { segment: [[a, b], [c, d]], first } of targets) {
      const dx = c - a, dy = d - b;
      const fraction = ((x - a) * dx + (y - b) * dy) / (dx * dx + dy * dy || 1);
      const t = Math.min(1, Math.max(0, fraction));
      const distance = Math.hypot(a + dx * t - x, b + dy * t - y);
      if (distance <= best) {
        best = distance;
        frame = first;
      }
    }
    return frame;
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
  orbit.addEventListener('change', draw);
  let press;
  canvas.onpointerdown = event => {
    press = event.isPrimary ? [event.clientX, event.clientY] : null;
  };
  canvas.onpointermove = event => {
    if (press && Math.hypot(event.clientX - press[0], event.clientY - press[1]) > 4) press = null;
    canvas.style.cursor = event.buttons ? 'grabbing' : nearest(event) != null ? 'pointer' : 'grab';
  };
  canvas.onpointerup = event => {
    const frame = press && nearest(event);
    press = null;
    if (frame != null) onSelect(frame);
  };
  setView('baseline');

  return {
    setView, setRally,
    showAll(enabled) {
      overview = enabled;
      draw();
    },
    update(point, selected) {
      if (ball === point && active === selected) return;
      ball = point;
      active = selected;
      draw();
    },
    destroy() {
      observer.disconnect();
      orbit.dispose();
      canvas.onpointerdown = canvas.onpointermove = canvas.onpointerup = null;
    },
  };
}
