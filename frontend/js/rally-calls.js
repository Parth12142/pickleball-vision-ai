// Unified Rally & Scoring Board (merges rally confirmation, replay, and scoring details).
// Frame numbers match the zero-based tracking stream, including variable-rate WebM uploads.
const video = document.getElementById('clip-output');
const back = document.getElementById('clip-step-back');
const next = document.getElementById('clip-step-next');
const readout = document.getElementById('clip-frame-readout');

const board = document.getElementById('clip-rally-board');
const list = document.getElementById('clip-calls');
const headingEl = document.getElementById('rally-board-heading');
const progressEl = document.getElementById('rally-board-progress');
const startScoreEl = document.getElementById('rally-board-start-score');
const finalScoreEl = document.getElementById('rally-board-final-score');
const formatTagEl = document.getElementById('rally-board-format-tag');
const toggleOpeningBtn = document.getElementById('rally-toggle-opening');
const openingPanel = document.getElementById('rally-board-opening');
const addBtn = document.getElementById('rally-add-btn');
const dismissLowBtn = document.getElementById('rally-dismiss-low-btn');
const openingA = document.getElementById('rally-opening-a');
const openingB = document.getElementById('rally-opening-b');
const openingServing = document.getElementById('rally-opening-serving');
const openingServer = document.getElementById('rally-opening-server');
const openingFormat = document.getElementById('rally-opening-format');
const saveBar = document.getElementById('rally-board-savebar');
const previewTextEl = document.getElementById('rally-board-preview-text');
const discardBtn = document.getElementById('rally-discard-btn');
const saveAllBtn = document.getElementById('rally-save-all-btn');
const statusEl = document.getElementById('clip-call-status');

let timeline = null;
let teamLabelFn = (t) => (t === 'A' ? 'Team A (Near)' : t === 'B' ? 'Team B (Far)' : t || 'Unknown');
let boardHandlers = {};
let pendingFrame = null;
let replayEnd = null;
let replayCallback = null;

let draftItems = [];
let draftOpening = null;
let boardDirty = false;
let nextDraftId = 1;
let previewTimer = null;
let previewRevision = 0;

function timeAt(frame, review = timeline) {
  if (!review) return 0;
  return review.frame_timestamps?.[frame] ?? frame / review.fps;
}

function cancelReplay() {
  replayEnd = null;
  if (replayCallback !== null && video.cancelVideoFrameCallback) {
    video.cancelVideoFrameCallback(replayCallback);
  }
  replayCallback = null;
}

function checkReplayEnd(time) {
  if (replayEnd === null) return;
  if (time >= replayEnd - 0.0005) {
    cancelReplay();
    video.pause();
  } else if (video.requestVideoFrameCallback) {
    replayCallback = video.requestVideoFrameCallback((_, frame) => checkReplayEnd(frame.mediaTime));
  }
}

function playRally(start, end) {
  cancelReplay();
  pendingFrame = null;
  video.currentTime = timeAt(start);
  replayEnd = timeAt(end);
  if (video.requestVideoFrameCallback) {
    replayCallback = video.requestVideoFrameCallback((_, frame) => checkReplayEnd(frame.mediaTime));
  }
  video.play().catch(cancelReplay);
}

function replayEnding(frame) {
  cancelReplay();
  pendingFrame = null;
  video.currentTime = Math.max(0, timeAt(frame) - 1.6);
  video.play().catch(() => video.pause());
}

video.addEventListener('timeupdate', () => {
  if (!video.requestVideoFrameCallback) checkReplayEnd(video.currentTime);
});
video.addEventListener('ended', cancelReplay);
video.addEventListener('emptied', cancelReplay);

export function frameAtPlayhead(time = video.currentTime, review = timeline) {
  if (!review) return 0;
  let lo = review.first_frame;
  let hi = review.last_frame;
  while (lo < hi) {
    const mid = Math.ceil((lo + hi) / 2);
    if (timeAt(mid, review) <= time + 0.0005) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}

function updateReadout() {
  back.disabled = next.disabled = !timeline || !video.readyState;
  if (!timeline || !video.readyState) {
    readout.textContent = '';
    return;
  }
  const frame = frameAtPlayhead();
  readout.textContent = 'Frame ' + frame + ' · ' + timeAt(frame).toFixed(2) + ' s';
  back.disabled = frame <= timeline.first_frame;
  next.disabled = frame >= timeline.last_frame;
}

function applyJump(frame) {
  if (!timeline || !Number.isInteger(frame) || frame < timeline.first_frame || frame > timeline.last_frame) return;
  video.pause();
  // Seek inside the frame to tolerate rounding to the encoder's time base.
  const t = timeAt(frame);
  const duration = frame < timeline.last_frame ? timeAt(frame + 1) - t : 1 / timeline.fps;
  video.currentTime = t + Math.max(0, duration) * 0.4;
}

export function jumpToCall(frame) {
  cancelReplay();
  if (!timeline || !Number.isInteger(frame) || frame < timeline.first_frame || frame > timeline.last_frame) return;
  if (video.readyState < 1) {
    pendingFrame = frame;
    return;
  }
  pendingFrame = null;
  applyJump(frame);
}

video.addEventListener('loadedmetadata', () => {
  if (pendingFrame !== null) {
    const frame = pendingFrame;
    pendingFrame = null;
    applyJump(frame);
  }
  updateReadout();
});
for (const type of ['loadeddata', 'timeupdate', 'seeked', 'emptied']) video.addEventListener(type, updateReadout);
back.addEventListener('click', () => jumpToCall(frameAtPlayhead() - 1));
next.addEventListener('click', () => jumpToCall(frameAtPlayhead() + 1));

function el(tag, text, className) {
  const node = document.createElement(tag);
  if (text) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function makeBtn(text, action, className = 'rally-btn') {
  const node = el('button', text, className);
  node.type = 'button';
  node.addEventListener('click', action);
  return node;
}

function field(label, control) {
  const node = el('label', label);
  node.append(control);
  return node;
}

function reasonText(reason) {
  if (!reason) return '';
  if (!/^[A-Z_]+$/.test(reason)) return reason;
  const text = reason.replaceAll('_', ' ').toLowerCase();
  return text[0].toUpperCase() + text.slice(1);
}

function spokenStartingScore(state) {
  if (!state) return 'Not set';
  const [a, b] = state.starting_score || [];
  if (!Number.isInteger(a) || !Number.isInteger(b) || !state.starting_serving_team) return 'Not set';
  const parts = state.starting_serving_team === 'A' ? [a, b] : [b, a];
  if (state.score_format === 'doubles') {
    if (!Number.isInteger(state.starting_server_number)) return 'Not set';
    parts.push(state.starting_server_number);
  }
  return parts.join('-');
}

function formatModeLabel(fmt) {
  if (fmt === 'singles') return 'Singles · Side-out';
  if (fmt === 'rally') return 'Rally scoring';
  return 'Doubles · Side-out';
}

function parseIntOrNull(val) {
  if (val === '' || val === null || val === undefined) return null;
  const n = Number(val);
  return Number.isInteger(n) ? n : null;
}

function syncOpeningInputs() {
  if (!draftOpening) return;
  const doubles = draftOpening.score_format === 'doubles';
  if (document.activeElement !== openingA) openingA.value = draftOpening.starting_score?.[0] ?? '';
  if (document.activeElement !== openingB) openingB.value = draftOpening.starting_score?.[1] ?? '';
  if (document.activeElement !== openingServing) openingServing.value = draftOpening.starting_serving_team || '';
  if (document.activeElement !== openingServer) openingServer.value = doubles ? (draftOpening.starting_server_number ?? '') : '';
  openingServer.disabled = !doubles;
  openingServer.required = doubles;
  if (document.activeElement !== openingFormat) openingFormat.value = draftOpening.score_format || 'doubles';
  startScoreEl.textContent = spokenStartingScore(draftOpening);
  formatTagEl.textContent = formatModeLabel(draftOpening.score_format);
}

function setOpeningExpanded(open) {
  openingPanel.hidden = !open;
  toggleOpeningBtn.setAttribute('aria-expanded', open ? 'true' : 'false');
  toggleOpeningBtn.classList.toggle('active', open);
}

function openingComplete(state) {
  if (!state) return false;
  const [a, b] = state.starting_score || [];
  if (!Number.isInteger(a) || a < 0 || !Number.isInteger(b) || b < 0) return false;
  if (!['A', 'B'].includes(state.starting_serving_team)) return false;
  if (state.score_format === 'doubles' && ![1, 2].includes(state.starting_server_number)) return false;
  return true;
}

function buildPayloadFromDraft(overrideConfirmId = null) {
  if (!timeline) return { error: 'No score review loaded.' };
  if (!openingComplete(draftOpening)) {
    return { error: 'Complete the starting score, serving team, and server number.' };
  }
  const seenFrames = new Set();
  const events = [];
  for (const item of draftItems) {
    const f = parseIntOrNull(item.frame_idx);
    if (f === null || f < timeline.first_frame || f > timeline.last_frame) {
      return { error: `Decision frame must be a whole number between ${timeline.first_frame} and ${timeline.last_frame}.` };
    }
    if (seenFrames.has(f)) {
      return { error: `Duplicate decision frame ${f}. Each rally must use a unique frame.` };
    }
    seenFrames.add(f);
    const winner = item.winner_team || null;
    const reason = item.reason || null;
    const contentChanged = item.isNew || f !== item.original_frame_idx
      || winner !== (item.orig_winner_team || null) || reason !== (item.orig_reason || null);
    if (winner && contentChanged && !timeline.reasons.includes(reason)) {
      return { error: `Select a reason for the rally at frame ${f}.` };
    }
    const startF = parseIntOrNull(item.window_start);
    const endF = parseIntOrNull(item.window_end);
    const windowChanged = startF !== item.orig_window_start || endF !== item.orig_window_end;
    const entry = {
      frame_idx: f,
      winner_team: winner,
      reason,
      original_frame_idx: item.original_frame_idx,
    };
    if (windowChanged && startF !== null && endF !== null) {
      if (startF < timeline.first_frame || endF > timeline.last_frame || startF > endF) {
        return { error: `Rally window (${startF}–${endF}) must stay within analyzed frames.` };
      }
      entry.rally_window = [startF, endF];
    }
    if ((item.confirm || item.id === overrideConfirmId) && !contentChanged && winner && item.state !== 'RALLY_SUPERSEDED_BY_REVIEW') {
      entry.confirm = true;
    }
    events.push(entry);
  }
  return {
    payload: {
      events,
      starting_state: {
        starting_score: [draftOpening.starting_score[0], draftOpening.starting_score[1]],
        starting_serving_team: draftOpening.starting_serving_team,
        starting_server_number: draftOpening.score_format === 'doubles' ? draftOpening.starting_server_number : null,
        score_format: draftOpening.score_format,
      },
    },
  };
}

function updateToolbarAndSaveBar() {
  if (!timeline) return;
  const lowSignalItems = draftItems.filter((item) => !item.winner_team && item.low_signal);
  dismissLowBtn.hidden = lowSignalItems.length === 0;
  dismissLowBtn.textContent = lowSignalItems.length > 1
    ? `Dismiss low-signal (${lowSignalItems.length})`
    : 'Dismiss low-signal';

  saveBar.hidden = !boardDirty;
  queuePreview();
}

function queuePreview() {
  clearTimeout(previewTimer);
  const rev = ++previewRevision;
  if (!timeline) return;
  const built = buildPayloadFromDraft();
  if (built.error) {
    previewTextEl.textContent = built.error;
    saveAllBtn.disabled = true;
    if (!boardDirty && timeline.calls?.length) {
      finalScoreEl.textContent = timeline.calls.at(-1).after;
    }
    return;
  }
  saveAllBtn.disabled = false;
  if (!boardHandlers.onPreviewBoard) return;
  previewTimer = setTimeout(async () => {
    try {
      const { final } = await boardHandlers.onPreviewBoard(built.payload);
      if (rev !== previewRevision) return;
      const scoreText = final.score_call || '—';
      finalScoreEl.textContent = final.score_unverified ? `${scoreText}*` : scoreText;
      finalScoreEl.title = final.score_unverified ? 'Provisional until pending rallies are resolved' : '';
      previewTextEl.textContent = final.score_unverified
        ? `Preview final ${scoreText} (provisional) · ${teamLabelFn(final.serving_team)} serving`
        : `Preview final ${scoreText} · ${teamLabelFn(final.serving_team)} serving`;
    } catch (err) {
      if (rev === previewRevision) previewTextEl.textContent = err.message;
    }
  }, 160);
}

function addReplayChips(container, event, confirmed, rallyWindow) {
  const seen = new Set();
  const pushChip = (label, frame, onClick) => {
    const key = `${label}@${frame ?? ''}`;
    if (seen.has(key)) return;
    seen.add(key);
    container.append(makeBtn(label, onClick, 'rally-chip'));
  };

  if (rallyWindow && rallyWindow[1] > rallyWindow[0]) {
    const [start, end] = rallyWindow;
    const range = `${timeAt(start).toFixed(2)}–${timeAt(end).toFixed(2)}s`;
    pushChip(`Play rally · ${range}`, `play-${start}-${end}`, () => playRally(start, end));
  }
  if (Number.isInteger(event.frame_idx)) {
    pushChip('Replay ending', `end-${event.frame_idx}`, () => replayEnding(event.frame_idx));
  }
  if (Number.isInteger(event.serve_frame)) {
    pushChip(`Serve · ${timeAt(event.serve_frame).toFixed(1)}s`, event.serve_frame, () => jumpToCall(event.serve_frame));
  }

  const details = timeline.details?.[event.original_frame_idx ?? event.frame_idx] || {};
  const proof = details.review_replay;
  if (proof && !confirmed) {
    for (const [k, label] of [
      ['departure_frame', 'Shot'],
      ['tape_approach_frame', 'Shot'],
      ['net_drop_frame', 'Net drop'],
      ['second_rebound_frame', 'Second bounce'],
      ['low_turn_frame', 'Low contact'],
      ['exit_frame', 'Ball exit'],
    ]) {
      const f = proof[k];
      if (Number.isInteger(f)) pushChip(`${label} · f${f}`, f, () => jumpToCall(f));
    }
  }
  const replay = details.contact_replay;
  if (['passing_drive', 'in_then_out'].includes(replay?.kind) && Array.isArray(replay.landings)) {
    for (const [i, landing] of replay.landings.entries()) {
      const f = landing.frame_idx;
      if (Number.isInteger(f)) pushChip(`Bounce ${i + 1} · f${f}`, f, () => jumpToCall(f));
    }
  }
  if (replay?.kind === 'paddle_or_bounce' && Number.isInteger(replay.contact_frame)) {
    pushChip(`Paddle contact · f${replay.contact_frame}`, replay.contact_frame, () => jumpToCall(replay.contact_frame));
  }
  const dbReview = details.double_bounce_review;
  if (dbReview && Array.isArray(dbReview.turns) && dbReview.turns.length >= 2) {
    const [t1, t2] = dbReview.turns;
    if (Number.isInteger(t1?.frame_idx)) pushChip(`Bounce 1 · f${t1.frame_idx}`, t1.frame_idx, () => jumpToCall(t1.frame_idx));
    if (Number.isInteger(t2?.frame_idx)) pushChip(`Bounce 2 · f${t2.frame_idx}`, t2.frame_idx, () => jumpToCall(t2.frame_idx));
  }
  const netFrame = details.net_replay?.impact_frame;
  if (Number.isInteger(netFrame)) {
    pushChip(`Net contact · f${netFrame}`, netFrame, () => jumpToCall(netFrame));
  }
  const nextServe = event.next_serve?.frame_idx;
  if (Number.isInteger(nextServe)) {
    pushChip(`Next serve · f${nextServe}`, nextServe, () => jumpToCall(nextServe));
  }
}

function buildInlineEditor(item, call, onClose) {
  const form = el('form', '', 'rally-item-editor');
  const grid = el('div', '', 'rally-editor-grid');

  const winner = el('select');
  winner.append(
    new Option('Unresolved (Review)', ''),
    new Option('Team A (Near)', 'A'),
    new Option('Team B (Far)', 'B'),
  );
  winner.value = item.winner_team || '';

  const reason = el('select');
  reason.append(new Option('Select reason', ''));
  for (const name of timeline.reasons) reason.append(new Option(reasonText(name), name));
  const currentReason = call?.fault_type || item.reason || '';
  if (currentReason && !timeline.reasons.includes(currentReason)) {
    reason.append(new Option(reasonText(currentReason), currentReason));
  }
  reason.value = currentReason;

  const frameWrap = el('div', '', 'rally-frame-input-row');
  const frameInput = el('input');
  frameInput.type = 'number';
  frameInput.min = timeline.first_frame;
  frameInput.max = timeline.last_frame;
  frameInput.step = 1;
  frameInput.required = true;
  frameInput.value = item.frame_idx ?? '';
  const grabBtn = makeBtn('Use playhead', () => {
    if (video.readyState) {
      const f = frameAtPlayhead();
      frameInput.value = f;
      item.frame_idx = f;
      item.dirty = true;
      boardDirty = true;
      updateToolbarAndSaveBar();
    }
  }, 'rally-chip');
  frameWrap.append(frameInput, grabBtn);

  const startInput = el('input');
  startInput.type = 'number';
  startInput.min = timeline.first_frame;
  startInput.max = timeline.last_frame;
  startInput.step = 1;
  startInput.placeholder = 'Optional';
  startInput.value = item.window_start ?? '';

  const endInput = el('input');
  endInput.type = 'number';
  endInput.min = timeline.first_frame;
  endInput.max = timeline.last_frame;
  endInput.step = 1;
  endInput.placeholder = 'Optional';
  endInput.value = item.window_end ?? '';

  const syncItemFromInputs = () => {
    item.winner_team = winner.value;
    item.reason = reason.value;
    item.frame_idx = parseIntOrNull(frameInput.value);
    item.window_start = parseIntOrNull(startInput.value);
    item.window_end = parseIntOrNull(endInput.value);
    item.low_signal = false;
    item.dirty = true;
    item.confirm = false;
    boardDirty = true;
    updateToolbarAndSaveBar();
  };

  winner.addEventListener('change', syncItemFromInputs);
  reason.addEventListener('change', syncItemFromInputs);
  frameInput.addEventListener('input', syncItemFromInputs);
  frameInput.addEventListener('change', () => {
    const f = parseIntOrNull(frameInput.value);
    if (f !== null) jumpToCall(f);
  });
  startInput.addEventListener('input', syncItemFromInputs);
  endInput.addEventListener('input', syncItemFromInputs);

  grid.append(
    field('Winner', winner),
    field('Reason', reason),
    field('Decision frame', frameWrap),
    field('Rally start frame', startInput),
    field('Rally end frame', endInput),
  );

  const warning = el('p', '', 'rally-editor-error');
  warning.setAttribute('role', 'alert');

  const footer = el('div', '', 'rally-editor-footer');
  const saveNow = el('button', 'Save & update video', 'clip-submit rally-save-btn');
  saveNow.type = 'submit';
  const doneBtn = makeBtn('Done editing', () => {
    item.editing = false;
    onClose();
  }, 'rally-tool-btn');
  const removeBtn = makeBtn(item.winner_team ? 'Delete rally' : 'Dismiss (no point)', () => {
    draftItems = draftItems.filter((x) => x.id !== item.id);
    boardDirty = true;
    renderBoard(false);
  }, 'rally-tool-btn danger');

  footer.append(saveNow, doneBtn, removeBtn);
  form.append(grid, warning, footer);

  form.addEventListener('submit', async (e) => {
    e.preventDefault();
    syncItemFromInputs();
    const built = buildPayloadFromDraft();
    if (built.error) {
      warning.textContent = built.error;
      return;
    }
    warning.textContent = '';
    if (boardHandlers.onSaveBoard) {
      await boardHandlers.onSaveBoard(built.payload, { focusFrame: item.frame_idx });
    }
  });

  return form;
}

function renderEvidenceBlock(card, item, call, confirmed, details, openEditorFn) {
  const serveVerified = Boolean(call?.inferred_from_next_serve || item.inferred_from_next_serve);
  const notes = [];

  if (serveVerified && item.reason) {
    const overridden = Boolean(call?.overridden_by_next_serve || item.overridden_by_next_serve);
    const title = overridden
      ? 'Verified from next serve formation (auto-override)'
      : 'Verified from next serve formation';
    let text = item.reason;
    if (overridden && item.previous_inferred_winner) {
      const prevReason = reasonText(item.previous_inferred_reason);
      text += ' · Replaced earlier ball estimate: ' + teamLabelFn(item.previous_inferred_winner)
        + (prevReason ? ' (' + prevReason + ')' : '');
    }
    notes.push({ title, text, open: !confirmed });
  } else if (item.prediction_basis) {
    notes.push({ title: 'Why this call?', text: item.prediction_basis, open: !confirmed });
  }

  if (!item.winner_team && details.serve_landing) {
    const sl = details.serve_landing;
    let txt = `Frame ${sl.frame_idx} · Unverified serve landing · ${sl.status} · Calibration confidence ${sl.calibration_confidence}.`;
    if (sl.line_margin_ft != null) txt += ` Line margin ${sl.line_margin_ft} ft.`;
    if (sl.basis) txt += ` ${sl.basis}`;
    notes.push({ title: 'Serve landing note', text: txt, open: true });
  }

  if (Array.isArray(details.review_notes) && details.review_notes.length) {
    notes.push({ title: 'Review notes', text: details.review_notes.join(' · '), open: !confirmed });
  }

  for (const note of notes) {
    const det = el('details', '', 'rally-evidence');
    det.open = note.open;
    det.append(el('summary', note.title), el('p', note.text));
    card.append(det);
  }

  if (!item.winner_team && Array.isArray(details.hypotheses) && details.hypotheses.length) {
    for (const suggestion of details.hypotheses) {
      const box = el('div', '', 'rally-suggestion');
      let txt = `Suggestion · Frame ${suggestion.frame_idx} · ${teamLabelFn(suggestion.winner_team)} · ${reasonText(suggestion.reason)}.`;
      if (suggestion.basis) txt += ` ${suggestion.basis}`;
      box.append(el('span', txt));
      if (suggestion.actionable !== false) {
        box.append(makeBtn('Use suggestion', () => {
          item.frame_idx = suggestion.frame_idx;
          item.winner_team = suggestion.winner_team;
          item.reason = suggestion.reason;
          item.low_signal = false;
          item.dirty = true;
          item.editing = true;
          boardDirty = true;
          openEditorFn(item);
        }, 'rally-tool-btn'));
      }
      card.append(box);
    }
  }
}

function renderBoard(autoSeek = false) {
  if (!timeline) {
    board.hidden = true;
    list.replaceChildren();
    return;
  }

  const calls = new Map((timeline.calls || []).map((c) => [c.frame_idx, c]));
  const visibleItems = draftItems;

  // Group a pending serve review and its linked provisional ending into one rally card.
  const pendingFrames = new Set(visibleItems.filter((e) => !e.winner_team && e.state !== 'RALLY_SUPERSEDED_BY_REVIEW').map((e) => e.frame_idx));
  const linkedByReview = new Map();
  const groupedEndings = new Set();
  for (const item of visibleItems) {
    if (Number.isInteger(item.same_rally_review_frame) && pendingFrames.has(item.same_rally_review_frame)) {
      linkedByReview.set(item.same_rally_review_frame, item);
      groupedEndings.add(item.id);
    }
  }
  const rallyEntries = visibleItems.filter((item) => !groupedEndings.has(item.id));
  const activeEntries = rallyEntries.filter((item) => item.state !== 'RALLY_SUPERSEDED_BY_REVIEW');
  const needsReview = (item) => {
    if (item.isNew || item.dirty) return true;
    const call = calls.get(item.original_frame_idx ?? item.frame_idx);
    return item.source !== 'reviewed' || !call;
  };
  const remaining = activeEntries.filter(needsReview);
  const active = remaining[0] || null;

  headingEl.textContent = !activeEntries.length
    ? 'No rallies recorded'
    : active
      ? 'Check & edit rallies'
      : 'All rallies confirmed';
  progressEl.textContent = activeEntries.length
    ? `${activeEntries.length - remaining.length} of ${activeEntries.length} confirmed`
    : 'Add a rally or adjust the starting score';

  syncOpeningInputs();
  if (autoSeek && active) {
    const linked = linkedByReview.get(active.frame_idx);
    jumpToCall(linked?.frame_idx ?? active.frame_idx);
  }

  list.replaceChildren();

  if (!rallyEntries.length) {
    const empty = el('div', '', 'rally-empty-state');
    empty.append(
      el('strong', 'No rally calls detected yet.'),
      el('span', 'Use "+ Add rally" above to record an outcome at the current video frame, or adjust the starting score.'),
    );
    list.append(empty);
  }

  let rallyNumber = 0;
  for (const item of rallyEntries) {
    const isSuperseded = item.state === 'RALLY_SUPERSEDED_BY_REVIEW';
    if (!isSuperseded) rallyNumber += 1;

    const linkedEnding = linkedByReview.get(item.frame_idx) || null;
    const call = calls.get(item.original_frame_idx ?? item.frame_idx);
    const linkedCall = linkedEnding ? calls.get(linkedEnding.original_frame_idx ?? linkedEnding.frame_idx) : null;
    const confirmed = !item.isNew && !item.dirty && item.source === 'reviewed' && Boolean(call) && !linkedEnding;

    const card = el('article', '', 'rally-item');
    if (item === active && !boardDirty) card.setAttribute('aria-current', 'step');
    if (confirmed) card.classList.add('is-confirmed');
    if (isSuperseded) card.classList.add('is-superseded');
    if (item.dirty || item.isNew) card.classList.add('is-edited');
    card.setAttribute('aria-label', isSuperseded ? 'Superseded rally' : `Rally ${rallyNumber}`);

    const rallyWindow = (Number.isInteger(item.window_start) && Number.isInteger(item.window_end))
      ? [item.window_start, item.window_end]
      : (timeline.rally_windows?.[linkedEnding?.original_frame_idx ?? item.original_frame_idx ?? item.frame_idx] || null);
    const details = timeline.details?.[item.original_frame_idx ?? item.frame_idx] || {};

    // 1. Header strip
    const head = el('div', '', 'rally-item-head');
    const meta = el('div', '', 'rally-item-meta');

    const numTag = el('span', isSuperseded ? 'SUPERSEDED' : `RALLY ${String(rallyNumber).padStart(2, '0')}`, 'rally-num');
    const statusLabel = isSuperseded ? 'Superseded'
      : (item.dirty || item.isNew) ? 'Edited'
      : linkedEnding ? 'Serve check'
      : confirmed ? 'Confirmed'
      : call ? 'Predicted'
      : 'Needs call';
    const statusTone = isSuperseded ? 'muted'
      : (item.dirty || item.isNew) ? 'edited'
      : confirmed ? 'confirmed'
      : (linkedEnding || !call) ? 'pending'
      : 'predicted';
    const badge = el('span', statusLabel, `rally-status ${statusTone}`);

    meta.append(numTag, badge);

    if (linkedEnding) {
      const fBtn = makeBtn(
        `Serve f${item.frame_idx} (${timeAt(item.frame_idx).toFixed(2)}s) · End f${linkedEnding.frame_idx} (${timeAt(linkedEnding.frame_idx).toFixed(2)}s)`,
        () => jumpToCall(linkedEnding.frame_idx),
        'rally-time-link',
      );
      meta.append(fBtn);
    } else if (Number.isInteger(item.frame_idx)) {
      const fBtn = makeBtn(
        `Frame ${item.frame_idx} · ${timeAt(item.frame_idx).toFixed(2)}s`,
        () => jumpToCall(item.frame_idx),
        'rally-time-link',
      );
      meta.append(fBtn);
    }

    head.append(meta);

    const scoreBox = el('div', '', 'rally-item-score');
    if (linkedEnding && linkedCall) {
      scoreBox.append(el('strong', `${linkedCall.before} → ${linkedCall.after}`), el('small', 'provisional'));
    } else if (call && !item.dirty) {
      scoreBox.append(el('strong', `${call.before} → ${call.after}`));
      if (call.provisional) scoreBox.append(el('small', 'provisional'));
    } else if (item.dirty || item.isNew) {
      scoreBox.append(el('small', 'Pending save'));
    } else {
      scoreBox.append(el('small', 'Score held'));
    }
    head.append(scoreBox);
    card.append(head);

    // 2. Main outcome body
    const body = el('div', '', 'rally-item-body');
    if (linkedEnding) {
      body.append(
        el('h4', 'Serve review pending · Linked provisional ending'),
        el('p', (item.reason?.replace(/^REVIEW:\s*/i, '') || 'Possible serve fault near the service line.')
          + ' Confirming a serve fault supersedes the provisional rally ending below.'),
      );
      const endingReason = reasonText(linkedCall?.fault_type || linkedEnding.reason);
      body.append(el('p',
        `If serve was legal: ${teamLabelFn(linkedEnding.winner_team)} wins${endingReason ? ' · ' + endingReason : ''} (Frame ${linkedEnding.frame_idx})`,
        'rally-subline'));
    } else if (call && call.state === 'RALLY_REPLAY_LET' && !item.dirty) {
      body.append(
        el('h4', 'Re-serve · No score change'),
        el('p', item.reason || 'Same service box repeated on next serve.', 'rally-subline'),
      );
    } else if (item.winner_team) {
      const resultKind = call && !item.dirty
        ? { RALLY_ENDED_POINT: 'Point', RALLY_ENDED_SIDE_OUT: 'Side-out', RALLY_ENDED_SECOND_SERVER: 'Second server' }[call.state]
        : '';
      const serveVerified = Boolean(!item.dirty && (call?.inferred_from_next_serve || item.inferred_from_next_serve));
      const faultReason = reasonText((!item.dirty && call?.fault_type) || (serveVerified ? '' : item.reason));
      const headlineDetail = faultReason || (serveVerified ? resultKind : '');
      body.append(el('h4', `${teamLabelFn(item.winner_team)} wins${headlineDetail ? ' · ' + headlineDetail : ''}`));
      if (call && !item.dirty) {
        const sub = `${resultKind ? resultKind + ' · ' : ''}${teamLabelFn(call.serving_team)} serving${call.provisional ? ' · Earlier call unresolved' : ''}`;
        body.append(el('p', sub, 'rally-subline'));
      }
    } else {
      body.append(
        el('h4', 'Who won this rally?'),
        el('p', item.reason?.replace(/^REVIEW:\s*/i, '') || 'Choose a winner and reason, or dismiss if no point occurred.', 'rally-subline'),
      );
    }
    card.append(body);

    // Evidence & advisories
    if (linkedEnding?.prediction_basis) {
      const det = el('details', '', 'rally-evidence');
      det.open = true;
      det.append(el('summary', 'Why this provisional ending?'), el('p', linkedEnding.prediction_basis));
      card.append(det);
    } else {
      renderEvidenceBlock(card, item, call, confirmed, details, () => renderBoard(false));
    }

    // 3. Action bar + Replay chips (hidden while inline editor is open for this card)
    const editingTarget = item.editing ? item : (linkedEnding?.editing ? linkedEnding : null);
    if (!editingTarget) {
      const footer = el('div', '', 'rally-item-controls');
      const primaryActions = el('div', '', 'rally-decision-group');
      const replayActions = el('div', '', 'rally-replay-group');

      if (linkedEnding) {
        if (linkedCall) {
          primaryActions.append(makeBtn('Confirm serve & ending', () => {
            if (!boardDirty && boardHandlers.onConfirmCall) {
              boardHandlers.onConfirmCall(linkedEnding, { confirm: true }, item.frame_idx);
            } else {
              draftItems = draftItems.filter((x) => x.id !== item.id);
              linkedEnding.confirm = true;
              boardDirty = true;
              renderBoard(false);
            }
          }, 'clip-submit rally-primary-btn'));
        }
        primaryActions.append(makeBtn('Serve legal (keep ending)', () => {
          if (!boardDirty && boardHandlers.onConfirmCall) {
            boardHandlers.onConfirmCall(item, null);
          } else {
            draftItems = draftItems.filter((x) => x.id !== item.id);
            boardDirty = true;
            renderBoard(false);
          }
        }, linkedCall ? 'rally-tool-btn' : 'clip-submit rally-primary-btn'));
        primaryActions.append(makeBtn('Edit serve', () => {
          jumpToCall(item.frame_idx);
          item.editing = true;
          renderBoard(false);
        }, 'rally-tool-btn'));
        primaryActions.append(makeBtn('Edit ending', () => {
          jumpToCall(linkedEnding.frame_idx);
          linkedEnding.editing = true;
          renderBoard(false);
        }, 'rally-tool-btn'));
        replayActions.append(
          makeBtn(`View serve · f${item.frame_idx}`, () => jumpToCall(item.frame_idx), 'rally-chip'),
          makeBtn(`View ending · f${linkedEnding.frame_idx}`, () => jumpToCall(linkedEnding.frame_idx), 'rally-chip'),
        );
        addReplayChips(replayActions, linkedEnding, false, rallyWindow);
      } else {
        if (call && !confirmed && !item.dirty && !isSuperseded) {
          primaryActions.append(makeBtn('Confirm', () => {
            if (!boardDirty && boardHandlers.onConfirmCall) {
              boardHandlers.onConfirmCall(item, { confirm: true });
            } else {
              item.confirm = true;
              item.source = 'reviewed';
              boardDirty = true;
              renderBoard(false);
            }
          }, 'clip-submit rally-primary-btn'));
        }
        const editLabel = !item.winner_team ? 'Set winner' : confirmed ? 'Edit call' : 'Edit';
        primaryActions.append(makeBtn(editLabel, () => {
          if (Number.isInteger(item.frame_idx)) jumpToCall(item.frame_idx);
          item.editing = true;
          renderBoard(false);
        }, !item.winner_team ? 'clip-submit rally-primary-btn' : 'rally-tool-btn'));

        if (!item.winner_team) {
          primaryActions.append(makeBtn('Dismiss', () => {
            if (!boardDirty && boardHandlers.onConfirmCall) {
              boardHandlers.onConfirmCall(item, null);
            } else {
              draftItems = draftItems.filter((x) => x.id !== item.id);
              boardDirty = true;
              renderBoard(false);
            }
          }, 'rally-tool-btn subtle'));
        }
        addReplayChips(replayActions, item, confirmed, rallyWindow);
      }

      footer.append(primaryActions);
      if (replayActions.children.length) footer.append(replayActions);
      card.append(footer);
    } else {
      const targetCall = editingTarget === linkedEnding ? linkedCall : call;
      card.append(buildInlineEditor(editingTarget, targetCall, () => renderBoard(false)));
    }

    list.append(card);
  }

  board.hidden = false;
  updateToolbarAndSaveBar();
}

function hydrateDraft(review) {
  const st = review.starting_state || {};
  draftOpening = {
    starting_score: Array.isArray(st.starting_score) ? [...st.starting_score] : [null, null],
    starting_serving_team: st.starting_serving_team || '',
    starting_server_number: st.starting_server_number ?? null,
    score_format: st.score_format || 'doubles',
  };
  draftItems = (review.events || []).map((ev) => {
    const bounds = review.rally_windows?.[ev.frame_idx];
    const details = review.details?.[ev.frame_idx] || {};
    return {
      ...ev,
      id: nextDraftId++,
      original_frame_idx: ev.frame_idx,
      orig_winner_team: ev.winner_team || null,
      orig_reason: ev.reason || null,
      winner_team: ev.winner_team || '',
      reason: ev.reason || '',
      window_start: bounds?.[0] ?? null,
      window_end: bounds?.[1] ?? null,
      orig_window_start: bounds?.[0] ?? null,
      orig_window_end: bounds?.[1] ?? null,
      low_signal: Boolean(details.low_signal),
      confirm: false,
      dirty: false,
      editing: false,
      isNew: false,
    };
  });
  boardDirty = false;
}

// Wire board-level controls once
toggleOpeningBtn.addEventListener('click', () => {
  setOpeningExpanded(openingPanel.hidden);
});

for (const inputEl of [openingA, openingB, openingServing, openingServer, openingFormat]) {
  inputEl.addEventListener('input', () => {
    if (!draftOpening) return;
    draftOpening.starting_score = [parseIntOrNull(openingA.value), parseIntOrNull(openingB.value)];
    draftOpening.starting_serving_team = openingServing.value;
    draftOpening.score_format = openingFormat.value;
    draftOpening.starting_server_number = draftOpening.score_format === 'doubles'
      ? parseIntOrNull(openingServer.value)
      : null;
    boardDirty = true;
    syncOpeningInputs();
    updateToolbarAndSaveBar();
  });
  inputEl.addEventListener('change', () => {
    if (!draftOpening) return;
    draftOpening.score_format = openingFormat.value;
    draftOpening.starting_server_number = draftOpening.score_format === 'doubles'
      ? parseIntOrNull(openingServer.value)
      : null;
    boardDirty = true;
    syncOpeningInputs();
    updateToolbarAndSaveBar();
  });
}

addBtn.addEventListener('click', () => {
  if (!timeline) return;
  const f = video.readyState ? frameAtPlayhead() : timeline.first_frame;
  const newItem = {
    id: nextDraftId++,
    frame_idx: f,
    original_frame_idx: null,
    orig_winner_team: null,
    orig_reason: null,
    winner_team: '',
    reason: '',
    source: 'reviewed',
    window_start: null,
    window_end: null,
    orig_window_start: null,
    orig_window_end: null,
    low_signal: false,
    confirm: false,
    dirty: true,
    editing: true,
    isNew: true,
  };
  draftItems.push(newItem);
  boardDirty = true;
  renderBoard(false);
});

dismissLowBtn.addEventListener('click', () => {
  const before = draftItems.length;
  draftItems = draftItems.filter((item) => !(!item.winner_team && item.low_signal));
  if (draftItems.length !== before) {
    boardDirty = true;
    renderBoard(false);
  }
});

discardBtn.addEventListener('click', () => {
  if (!timeline) return;
  hydrateDraft(timeline);
  statusEl.textContent = '';
  setOpeningExpanded(!openingComplete(draftOpening));
  renderBoard(false);
});

saveAllBtn.addEventListener('click', async () => {
  if (!timeline) return;
  const built = buildPayloadFromDraft();
  if (built.error) {
    statusEl.textContent = built.error;
    return;
  }
  if (boardHandlers.onSaveBoard) {
    await boardHandlers.onSaveBoard(built.payload, {});
  }
});

export function setBoardInert(isInert) {
  board.inert = Boolean(isInert);
}

export function showRallyCalls(review, teamName, handlers = {}) {
  cancelReplay();
  timeline = review || null;
  if (typeof teamName === 'function') teamLabelFn = teamName;
  boardHandlers = typeof handlers === 'function' ? { onConfirmCall: handlers } : (handlers || {});
  pendingFrame = null;
  updateReadout();
  if (!timeline) {
    draftItems = [];
    draftOpening = null;
    boardDirty = false;
    list.replaceChildren();
    board.hidden = true;
    return;
  }
  hydrateDraft(timeline);
  const needsOpening = !openingComplete(draftOpening);
  setOpeningExpanded(needsOpening);
  finalScoreEl.textContent = timeline.calls?.length ? timeline.calls.at(-1).after : spokenStartingScore(draftOpening);
  renderBoard(true);
}
