// Lightweight Workspace Controller: Navigation, Theme, Dashboard, Auth & Subscriptions.
// Zero background animations or idle polling to keep browser CPU/RAM minimal.

const $ = (id) => document.getElementById(id);

const VIEWS = {
  dashboard: { el: $('view-dashboard'), label: 'Dashboard' },
  'clip-lab': { el: $('view-clip-lab'), label: 'Clip Lab' },
  'ai-coach': { el: $('view-ai-coach'), label: 'AI Coach' },
  subscriptions: { el: $('view-subscriptions'), label: 'Subscriptions' },
  account: { el: $('view-account'), label: 'Account' },
  roadmap: { el: $('view-roadmap'), label: 'Roadmap' },
};

const DEMO_CLIPS = {
  upload_4080cb970764ace81f9c7810: {
    title: 'Rally 1 · PPA Pro (1302×740 @ 30fps)',
    video: '/outputs/upload_4080cb970764ace81f9c7810.mp4',
    tracked: '250 / 289 frames tracked (86.5%)',
    duration: '9.63s',
    total: '78.79s',
    players: '14.06s',
    ball: '55.33s',
    render: '6.01s',
    nvz: 'SAFE (+185 mm)',
    line: 'IN (+42 mm)',
    rows: [
      ['P1', 'Near Left (Team A)', '11.8 ft', '2.1 mph', '6.4 mph', '68%', '32%'],
      ['P2', 'Near Right (Team A)', '14.2 ft', '2.6 mph', '7.8 mph', '72%', '28%'],
      ['P3', 'Far Left (Team B)', '16.5 ft', '3.0 mph', '8.2 mph', '44%', '56%'],
      ['P4', 'Far Right (Team B)', '13.1 ft', '2.4 mph', '6.9 mph', '51%', '49%'],
    ],
  },
  upload_c87c649ab83fc339d52839f4: {
    title: 'Rally 2 · Daytona Open (1332×750 @ 30fps)',
    video: '/outputs/upload_c87c649ab83fc339d52839f4.mp4',
    tracked: '198 / 224 frames tracked (88.4%)',
    duration: '7.46s',
    total: '62.14s',
    players: '11.20s',
    ball: '44.10s',
    render: '4.82s',
    nvz: 'SAFE (+210 mm)',
    line: 'IN (+18 mm)',
    rows: [
      ['P1', 'Near Left (Team A)', '9.4 ft', '1.9 mph', '5.7 mph', '74%', '26%'],
      ['P2', 'Near Right (Team A)', '12.0 ft', '2.5 mph', '7.1 mph', '65%', '35%'],
      ['P3', 'Far Left (Team B)', '15.3 ft', '2.9 mph', '8.0 mph', '48%', '52%'],
      ['P4', 'Far Right (Team B)', '10.8 ft', '2.1 mph', '6.2 mph', '59%', '41%'],
    ],
  },
};

let activeView = 'dashboard';
let savedClips = [];
let billingCycle = 'monthly';
let currentUser = null;

function getToken() {
  try {
    return localStorage.getItem('pickviz_token') || '';
  } catch {
    return '';
  }
}

function setToken(token) {
  try {
    if (token) localStorage.setItem('pickviz_token', token);
    else localStorage.removeItem('pickviz_token');
  } catch {
    // ignore storage errors
  }
}

// ============================================================================
// NAVIGATION & SIDEBAR
// ============================================================================
function closeMobileSidebar() {
  $('sidebar').classList.remove('open');
  $('sidebar-backdrop').hidden = true;
}

export function navigateTo(viewName) {
  const target = VIEWS[viewName] ? viewName : 'dashboard';
  activeView = target;
  for (const [key, entry] of Object.entries(VIEWS)) {
    entry.el.hidden = key !== target;
  }
  document.querySelectorAll('.nav-item[data-nav]').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.nav === target);
  });
  $('topbar-crumb').textContent = VIEWS[target].label;
  closeMobileSidebar();

  // Pause background videos when switching views to keep browser load low
  if (target !== 'dashboard') $('demo-video-player')?.pause();
  if (target !== 'ai-coach' && typeof window.pickvizStopLiveCoach === 'function') {
    window.pickvizStopLiveCoach();
  }
  if (target === 'clip-lab') {
    window.dispatchEvent(new Event('resize'));
  }
}

window.pickvizNavigate = navigateTo;

document.querySelectorAll('.nav-item[data-nav]').forEach((btn) => {
  btn.addEventListener('click', () => navigateTo(btn.dataset.nav));
});

document.querySelectorAll('[data-goto]').forEach((btn) => {
  btn.addEventListener('click', () => navigateTo(btn.dataset.goto));
});

$('btn-menu-toggle').addEventListener('click', () => {
  const open = !$('sidebar').classList.contains('open');
  $('sidebar').classList.toggle('open', open);
  $('sidebar-backdrop').hidden = !open;
});
$('sidebar-backdrop').addEventListener('click', closeMobileSidebar);
$('topbar-account-btn').addEventListener('click', () => navigateTo('account'));

// Ctrl+K / Cmd+K quick search
document.addEventListener('keydown', (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
    e.preventDefault();
    $('global-search')?.focus();
  }
});

$('global-search').addEventListener('keydown', (e) => {
  if (e.key !== 'Enter') return;
  const q = e.target.value.trim().toLowerCase();
  if (!q) return;
  for (const [key, entry] of Object.entries(VIEWS)) {
    if (entry.label.toLowerCase().includes(q) || key.includes(q)) {
      navigateTo(key);
      e.target.value = '';
      return;
    }
  }
  navigateTo('dashboard');
  $('dashboard-clip-search').value = e.target.value;
  renderSavedClips();
});

// ============================================================================
// THEME TOGGLE (LIGHT DEFAULT MATCHING REFERENCE + DARK MODE)
// ============================================================================
function applyTheme(theme) {
  const mode = theme === 'dark' ? 'dark' : 'light';
  document.documentElement.setAttribute('data-theme', mode);
  document.querySelectorAll('#theme-toggle-btn .theme-opt').forEach((opt) => {
    opt.classList.toggle('active', opt.dataset.mode === mode);
  });
  try {
    localStorage.setItem('pickviz_simple_theme', mode);
  } catch {
    // ignore
  }
}

$('theme-toggle-btn').addEventListener('click', () => {
  const current = document.documentElement.getAttribute('data-theme') || 'light';
  applyTheme(current === 'light' ? 'dark' : 'light');
});

try {
  applyTheme(localStorage.getItem('pickviz_simple_theme') || 'light');
} catch {
  applyTheme('light');
}

// ============================================================================
// TOPBAR STATUS PILL
// ============================================================================
window.pickvizSetServiceStatus = (state, label) => {
  const dot = $('service-status-pill')?.querySelector('.status-dot');
  const text = $('service-status-text');
  if (!dot || !text) return;
  dot.className = `status-dot ${state === 'busy' ? 'busy' : state === 'ok' ? 'ok' : ''}`;
  text.textContent = label;
};

async function checkServiceHealth() {
  try {
    const res = await fetch('/api/db-status');
    if (res.ok) {
      window.pickvizSetServiceStatus('ok', 'Services ready');
      return;
    }
  } catch {
    // offline
  }
  window.pickvizSetServiceStatus('offline', 'Server unreachable');
}

// ============================================================================
// DASHBOARD: SAVED REVIEWS GRID + SHOWCASE DEMO
// ============================================================================
function renderSavedClips() {
  const grid = $('saved-clips-grid');
  const countEl = $('saved-clips-count');
  const query = ($('dashboard-clip-search').value || '').trim().toLowerCase();
  const sort = $('dashboard-sort-select').value;

  const filtered = savedClips
    .filter((name) => !query || name.toLowerCase().includes(query))
    .sort((a, b) => (sort === 'za' ? b.localeCompare(a) : a.localeCompare(b)));

  countEl.textContent = `${filtered.length} ${filtered.length === 1 ? 'clip' : 'clips'}`;
  grid.replaceChildren();

  if (!filtered.length) {
    const empty = document.createElement('div');
    empty.className = 'card site-card';
    empty.innerHTML = '<strong>No saved reviews found</strong><span class="muted small">Analyze a clip in Clip Lab to see it listed here.</span>';
    grid.appendChild(empty);
    return;
  }

  filtered.slice(0, 12).forEach((name, idx) => {
    const card = document.createElement('article');
    card.className = 'card site-card clickable';
    card.tabIndex = 0;
    card.setAttribute('role', 'button');

    const code = document.createElement('span');
    code.className = 'muted small tabular';
    code.textContent = `CLIP-${String(idx + 1).padStart(4, '0')}`;

    const title = document.createElement('strong');
    title.textContent = name;
    title.style.wordBreak = 'break-word';

    const sub = document.createElement('span');
    sub.className = 'muted small';
    sub.textContent = 'Score review & telemetry ready';

    const divider = document.createElement('div');
    divider.className = 'card-divider';

    const foot = document.createElement('span');
    foot.className = 'accent small';
    foot.textContent = 'Open in Clip Lab →';

    card.append(code, title, sub, divider, foot);
    const open = () => {
      navigateTo('clip-lab');
      if (typeof window.pickvizOpenSavedReview === 'function') {
        window.pickvizOpenSavedReview(name);
      }
    };
    card.addEventListener('click', open);
    card.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        open();
      }
    });
    grid.appendChild(card);
  });
}

async function loadSavedClips() {
  try {
    const res = await fetch('/api/score-review', { cache: 'no-store' });
    const data = await res.json();
    savedClips = Array.isArray(data.clips) ? data.clips : [];
  } catch {
    savedClips = [];
  }
  renderSavedClips();
}

function renderDemoClip(key) {
  const item = DEMO_CLIPS[key] || DEMO_CLIPS.upload_4080cb970764ace81f9c7810;
  const video = $('demo-video-player');
  video.pause();
  video.src = item.video;
  $('demo-video-meta').textContent = item.title;
  $('demo-ball-tracked').textContent = item.tracked;
  $('t-clip-len').textContent = item.duration;
  $('t-total-sec').textContent = item.total;
  $('t-players-sec').textContent = item.players;
  $('t-ball-sec').textContent = item.ball;
  $('t-render-sec').textContent = item.render;
  $('mini-nvz-val').textContent = item.nvz;
  $('mini-line-val').textContent = item.line;

  const tbody = $('player-stats-tbody');
  tbody.replaceChildren();
  for (const row of item.rows) {
    const tr = document.createElement('tr');
    row.forEach((cell, i) => {
      const td = document.createElement('td');
      if (i === 0) {
        const strong = document.createElement('strong');
        strong.textContent = cell;
        td.appendChild(strong);
      } else {
        td.textContent = cell;
        if (i >= 2) td.className = 'tabular';
      }
      tr.appendChild(td);
    });
    tbody.appendChild(tr);
  }
}

$('dashboard-clip-search').addEventListener('input', renderSavedClips);
$('dashboard-sort-select').addEventListener('change', renderSavedClips);
$('dashboard-refresh-clips').addEventListener('click', loadSavedClips);
$('demo-clip-select').addEventListener('change', (e) => renderDemoClip(e.target.value));

// ============================================================================
// AUTH & SUBSCRIPTIONS
// ============================================================================
function showAuthAlert(msg = '', tone = 'error') {
  const el = $('auth-alert-box');
  el.textContent = msg;
  el.className = `alert ${tone === 'success' ? 'alert-success' : 'alert-error'}`;
  el.hidden = !msg;
}

function showSubAlert(msg = '', tone = 'success') {
  const el = $('sub-feedback-banner');
  el.textContent = msg;
  el.className = `alert ${tone === 'success' ? 'alert-success' : 'alert-error'}`;
  el.hidden = !msg;
}

function syncUserUI() {
  const loggedIn = Boolean(currentUser);
  $('account-profile-card').hidden = !loggedIn;
  $('account-auth-card').hidden = loggedIn;
  $('btn-logout').hidden = !loggedIn;

  if (loggedIn) {
    const tierLabel = (currentUser.subscription_name || currentUser.subscription_tier || 'Paddle').toUpperCase();
    $('topbar-account-label').textContent = `${currentUser.full_name} (${tierLabel})`;
    $('sidebar-plan-badge').textContent = tierLabel;
    $('profile-name').textContent = currentUser.full_name;
    $('profile-email').textContent = currentUser.email;
    $('profile-tier').textContent = tierLabel;
    $('profile-role').textContent = currentUser.club_or_role || 'Player';
    const limit = currentUser.clip_upload_limit === -1 ? '∞' : currentUser.clip_upload_limit;
    $('profile-clips').textContent = `${currentUser.clips_uploaded_this_month ?? 0} / ${limit}`;
    $('profile-cycle').textContent = currentUser.billing_cycle || 'monthly';
  } else {
    $('topbar-account-label').textContent = 'Guest · Log in';
    $('sidebar-plan-badge').textContent = 'PADDLE FREE';
  }
}

async function restoreSession() {
  const token = getToken();
  if (!token) {
    syncUserUI();
    return;
  }
  try {
    const res = await fetch('/api/auth/me', {
      headers: { Authorization: `Bearer ${token}` },
    });
    const data = await res.json();
    if (res.ok && data.ok && data.user) {
      currentUser = data.user;
    } else {
      setToken('');
    }
  } catch {
    // ignore
  }
  syncUserUI();
}

document.querySelectorAll('[data-auth-mode]').forEach((btn) => {
  btn.addEventListener('click', () => {
    const mode = btn.dataset.authMode;
    document.querySelectorAll('[data-auth-mode]').forEach((b) => b.classList.toggle('active', b === btn));
    $('login-form').hidden = mode !== 'login';
    $('signup-form').hidden = mode !== 'signup';
    showAuthAlert('');
  });
});

$('login-form').addEventListener('submit', async (e) => {
  e.preventDefault();
  showAuthAlert('');
  try {
    const res = await fetch('/api/auth/login', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        email: $('login-email').value.trim(),
        password: $('login-password').value,
      }),
    });
    const data = await res.json();
    if (!res.ok || !data.ok) throw new Error(data.error || 'Login failed.');
    setToken(data.token);
    currentUser = data.user;
    syncUserUI();
    showAuthAlert(`Welcome back, ${currentUser.full_name}.`, 'success');
  } catch (err) {
    showAuthAlert(err.message);
  }
});

$('signup-form').addEventListener('submit', async (e) => {
  e.preventDefault();
  showAuthAlert('');
  try {
    const res = await fetch('/api/auth/signup', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        full_name: $('signup-name').value.trim(),
        email: $('signup-email').value.trim(),
        club_or_role: $('signup-role').value.trim(),
        subscription_tier: $('signup-tier').value,
        billing_cycle: billingCycle,
        password: $('signup-password').value,
      }),
    });
    const data = await res.json();
    if (!res.ok || !data.ok) throw new Error(data.error || 'Sign up failed.');
    setToken(data.token);
    currentUser = data.user;
    syncUserUI();
    showAuthAlert('Account created and plan activated.', 'success');
  } catch (err) {
    showAuthAlert(err.message);
  }
});

$('btn-logout').addEventListener('click', () => {
  setToken('');
  currentUser = null;
  syncUserUI();
  showAuthAlert('Logged out.', 'success');
});

document.querySelectorAll('[data-cycle]').forEach((btn) => {
  btn.addEventListener('click', () => {
    billingCycle = btn.dataset.cycle;
    document.querySelectorAll('[data-cycle]').forEach((b) => b.classList.toggle('active', b === btn));
    document.querySelectorAll('.plan-price strong').forEach((el) => {
      el.textContent = billingCycle === 'annual' ? el.dataset.annual : el.dataset.monthly;
    });
  });
});

document.querySelectorAll('[data-select-tier]').forEach((btn) => {
  btn.addEventListener('click', async () => {
    const tier = btn.dataset.selectTier;
    const token = getToken();
    if (!token) {
      navigateTo('account');
      $('tab-btn-signup').click();
      $('signup-tier').value = tier;
      showAuthAlert('Create an account or log in to activate your selected plan.', 'success');
      return;
    }
    try {
      const res = await fetch('/api/subscriptions/select', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${token}`,
        },
        body: JSON.stringify({ tier, billing_cycle: billingCycle }),
      });
      const data = await res.json();
      if (!res.ok || !data.ok) throw new Error(data.error || 'Could not update subscription.');
      currentUser = data.user;
      syncUserUI();
      showSubAlert(`Plan updated to ${currentUser.subscription_name} (${billingCycle}).`, 'success');
    } catch (err) {
      showSubAlert(err.message, 'error');
    }
  });
});

// Initial lightweight load
checkServiceHealth();
restoreSession();
renderDemoClip('upload_4080cb970764ace81f9c7810');
loadSavedClips();
