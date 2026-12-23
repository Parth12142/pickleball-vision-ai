// Frame numbers match the zero-based tracking stream, including variable-rate WebM uploads.
const video = document.getElementById('clip-output');
const back = document.getElementById('clip-step-back');
const next = document.getElementById('clip-step-next');
const readout = document.getElementById('clip-frame-readout');
const list = document.getElementById('clip-calls');
let timeline;
let pendingFrame = null;
let replayEnd = null;
let replayCallback = null;

function timeAt(frame) {
  return timeline.frame_timestamps?.[frame] ?? frame / timeline.fps;
}

function cancelReplay() {
  replayEnd = null;
  if (replayCallback !== null) video.cancelVideoFrameCallback(replayCallback);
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

video.addEventListener('timeupdate', () => {
  if (!video.requestVideoFrameCallback) checkReplayEnd(video.currentTime);
});
video.addEventListener('ended', cancelReplay);
video.addEventListener('emptied', cancelReplay);

function frameAtPlayhead() {
  let lo = timeline.first_frame;
  let hi = timeline.last_frame;
  while (lo < hi) {
    const mid = Math.ceil((lo + hi) / 2);
    if (timeAt(mid) <= video.currentTime + 0.0005) lo = mid;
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

function element(tag, text, className) {
  const el = document.createElement(tag);
  if (text) el.textContent = text;
  if (className) el.className = className;
  return el;
}

function button(text, action, primary = false) {
  const el = element('button', text, primary ? 'clip-submit' : 'clip-secondary');
  el.type = 'button';
  el.addEventListener('click', action);
  return el;
}

function field(label, input) {
  const el = element('label', label);
  el.append(input);
  return el;
}

function reasonText(reason) {
  if (!reason) return '';
  if (!/^[A-Z_]+$/.test(reason)) return reason;
  const text = reason.replaceAll('_', ' ').toLowerCase();
  return text[0].toUpperCase() + text.slice(1);
}

function correctionForm(event, call, onSave, cancel) {
  const form = element('form', '', 'clip-score-grid');
  const winner = element('select');
  winner.append(new Option('Select the winner', ''), new Option('Team A (Near)', 'A'),
    new Option('Team B (Far)', 'B'), new Option('No rally at this frame', 'none'));
  winner.value = event.winner_team || '';
  winner.required = true;
  const reason = element('select');
  reason.append(new Option('Select reason', ''));
  for (const name of timeline.reasons) reason.append(new Option(reasonText(name), name));
  reason.value = call?.fault_type || (timeline.reasons.includes(event.reason) ? event.reason : '');
  reason.required = true;
  const frame = element('input');
  frame.type = 'number';
  frame.min = timeline.first_frame;
  frame.max = timeline.last_frame;
  frame.step = 1;
  frame.required = true;
  frame.value = event.frame_idx;
  frame.addEventListener('change', () => jumpToCall(frame.valueAsNumber));
  winner.addEventListener('change', () => {
    frame.disabled = reason.disabled = winner.value === 'none';
  });
  const actions = element('div', '', 'clip-call-actions');
  const save = element('button', 'Update scoreboard', 'clip-submit');
  save.type = 'submit';
  actions.append(save, button('Use current frame', () => {
    if (!frame.disabled && video.readyState) frame.value = frameAtPlayhead();
  }),
    button('Cancel', cancel));
  const warning = element('p');
  warning.setAttribute('role', 'alert');
  form.append(field('Who won this rally?', winner), field('Reason', reason), field('Decision frame', frame),
    actions, warning);
  form.addEventListener('submit', e => {
    e.preventDefault();
    if (winner.value === 'none') return onSave(event, null);
    if (winner.value === event.winner_team && frame.valueAsNumber === event.frame_idx
        && reason.value === (call?.fault_type || event.reason)) {
      warning.textContent = 'Choose a different winner, reason or frame to make a correction.';
      return;
    }
    onSave(event, {frame_idx: frame.valueAsNumber, winner_team: winner.value, reason: reason.value});
  });
  return form;
}

export function showRallyCalls(review, teamName, onSave) {
  cancelReplay();
  timeline = review;
  pendingFrame = null;
  updateReadout();
  list.replaceChildren();
  list.hidden = true;
  if (!review?.calls || !review.starting_state.starting_score || !review.starting_state.starting_serving_team) return;
  const calls = new Map(review.calls.map(c => [c.frame_idx, c]));
  const events = review.events.filter(e => e.state !== 'RALLY_SUPERSEDED_BY_REVIEW');
  // Group a pending serve review and its linked provisional ending into one rally card.
  const pendingFrames = new Set(events.filter(e => !e.winner_team).map(e => e.frame_idx));
  const linkedByReview = new Map();
  const groupedEndings = new Set();
  for (const event of events) {
    if (Number.isInteger(event.same_rally_review_frame) && pendingFrames.has(event.same_rally_review_frame)) {
      linkedByReview.set(event.same_rally_review_frame, event);
      groupedEndings.add(event.frame_idx);
    }
  }
  const rallyEntries = events.filter(e => !groupedEndings.has(e.frame_idx));
  if (!rallyEntries.length) return;
  const needsReview = event => event.source !== 'reviewed' || !calls.has(event.frame_idx);
  const remaining = rallyEntries.filter(needsReview);
  const active = remaining[0];
  const progress = element('div', '', 'clip-review-progress');
  progress.setAttribute('role', 'status');
  progress.append(element('strong', active ? 'Check each rally' : 'All rallies reviewed'),
    element('span', (rallyEntries.length - remaining.length) + ' of ' + rallyEntries.length + ' reviewed'));
  list.append(progress);
  if (active) jumpToCall(linkedByReview.get(active.frame_idx)?.frame_idx ?? active.frame_idx);
  const completed = [];
  for (const [index, event] of rallyEntries.entries()) {
    const linkedEnding = linkedByReview.get(event.frame_idx) || null;
    const call = calls.get(event.frame_idx);
    const linkedCall = linkedEnding ? calls.get(linkedEnding.frame_idx) : null;
    const confirmed = event.source === 'reviewed' && call;
    const card = element('article', '', 'clip-call');
    if (event === active) card.setAttribute('aria-current', 'step');
    card.setAttribute('aria-label', 'Rally ' + (index + 1));
    const head = element('div', '', 'clip-call-head');
    const rallyWindow = review.rally_windows?.[linkedEnding?.frame_idx ?? event.frame_idx]
      ?? review.rally_windows?.[event.frame_idx];
    function addRallyReplay(actions) {
      const proof = review.details?.[event.frame_idx]?.review_replay;
      if (proof && !confirmed) {
        for (const [field, label] of [['departure_frame', 'Shot'], ['tape_approach_frame', 'Shot'],
          ['net_drop_frame', 'Net drop'], ['second_rebound_frame', 'Second bounce'], ['low_turn_frame', 'Low contact'],
          ['exit_frame', 'Ball exit']]) {
          const f = proof[field];
          if (Number.isInteger(f)) actions.append(button(label + ' · Frame ' + f, () => jumpToCall(f)));
        }
      }
      const replay = review.details?.[event.frame_idx]?.contact_replay;
      if (replay?.kind === 'passing_drive') {
        for (const [i, landing] of replay.landings.entries()) {
          const f = landing.frame_idx;
          actions.append(button('Bounce ' + (i + 1) + ' · Frame ' + f + ' · ' + timeAt(f).toFixed(2) + ' s',
            () => jumpToCall(f)));
        }
      }
      const netFrame = review.details?.[event.frame_idx]?.net_replay?.impact_frame;
      if (Number.isInteger(netFrame)) {
        actions.append(button('Net contact · Frame ' + netFrame + ' · ' + timeAt(netFrame).toFixed(2) + ' s',
          () => jumpToCall(netFrame)));
      }
      const nextServe = event.next_serve?.frame_idx;
      if (Number.isInteger(nextServe)) {
        actions.append(button('Next serve · Frame ' + nextServe, () => jumpToCall(nextServe)));
      }
      if (!rallyWindow || rallyWindow[1] <= rallyWindow[0]) return;
      const [start, end] = rallyWindow;
      const range = timeAt(start).toFixed(2) + '–' + timeAt(end).toFixed(2) + ' s';
      actions.append(button('Play rally · ' + range, () => playRally(start, end)));
    }
    const time = timeAt(event.frame_idx).toFixed(2);
    if (linkedEnding) {
      const endTime = timeAt(linkedEnding.frame_idx).toFixed(2);
      head.append(element('span',
        'Linked rally · Rally ' + (index + 1) + ' · Serve Frame ' + event.frame_idx + ' (' + time + ' s)'
        + ' + Ending Frame ' + linkedEnding.frame_idx + ' (' + endTime + ' s)'));
      if (linkedCall) head.append(element('strong', linkedCall.before + ' → ' + linkedCall.after + ' (provisional)'));
      card.append(head);
      card.append(
        element('h3', 'Serve review pending · Linked provisional ending'),
        element('p', (event.reason?.replace(/^REVIEW: /, '') || 'Possible serve fault near the service line.')
          + ' Confirming a serve fault supersedes the provisional rally ending below.')
      );
      const endingReason = reasonText(linkedCall?.fault_type || linkedEnding.reason);
      const endingSummary = teamName(linkedEnding.winner_team) + ' wins'
        + (endingReason ? ' · ' + endingReason : '') + ' (Frame ' + linkedEnding.frame_idx + ')';
      card.append(element('p', 'Provisional ending if serve was legal: ' + endingSummary));
      if (linkedEnding.prediction_basis) {
        const evidence = element('details');
        evidence.open = true;
        evidence.append(element('summary', 'Why this provisional ending?'), element('p', linkedEnding.prediction_basis));
        card.append(evidence);
      }
      const actions = element('div', '', 'clip-call-actions');
      const openEditor = (targetEvent, targetCall, trigger) => {
        jumpToCall(targetEvent.frame_idx);
        const otherCards = [...list.children].filter(el => el !== card);
        for (const other of otherCards) other.inert = true;
        const form = correctionForm(targetEvent, targetCall, onSave, () => {
          for (const other of otherCards) other.inert = false;
          form.remove();
          actions.hidden = false;
          trigger.focus();
        });
        actions.hidden = true;
        card.append(form);
        form.querySelector('select').focus({preventScroll: true});
      };
      if (linkedCall) {
        card.append(element('p', 'Was the serve legal and the rally result correct?'));
        actions.append(button('Yes, correct', () => onSave(linkedEnding, {confirm: true}, event.frame_idx), true));
      }
      actions.append(button('Serve legal (keep ending)', () => onSave(event, null), !linkedCall));
      const editServe = button('Resolve serve', () => openEditor(event, call, editServe));
      const editEnding = button('Fix ending', () => openEditor(linkedEnding, linkedCall, editEnding));
      actions.append(
        editServe,
        editEnding,
        button('View serve', () => jumpToCall(event.frame_idx)),
        button('View ending', () => jumpToCall(linkedEnding.frame_idx)),
        button('Replay ending', () => {
          cancelReplay();
          pendingFrame = null;
          video.currentTime = Math.max(0, timeAt(linkedEnding.frame_idx) - 1.6);
          video.play().catch(() => video.pause());
        })
      );
      addRallyReplay(actions);
      card.append(actions);
      list.append(card);
      continue;
    }
    const status = confirmed ? 'Confirmed' : call ? 'Predicted' : 'Unresolved';
    head.append(element('span', status + ' · Rally ' + (index + 1) + ' · Frame ' + event.frame_idx + ' · ' + time + ' s'));
    if (call) head.append(element('strong', call.before + ' → ' + call.after));
    card.append(head);
    if (call && call.state === 'RALLY_REPLAY_LET') {
      card.append(element('h3', 'Re-serve · No score change'));
      card.append(element('p', event.reason || 'Same service box repeated on next serve.'));
    } else if (call) {
      const result = {RALLY_ENDED_POINT:'Point', RALLY_ENDED_SIDE_OUT:'Side-out',
        RALLY_ENDED_SECOND_SERVER:'Second server'}[call.state];
      const serveVerified = Boolean(call.inferred_from_next_serve || event.inferred_from_next_serve);
      const faultReason = reasonText(call.fault_type || (serveVerified ? '' : event.reason));
      const headlineDetail = faultReason || (serveVerified ? result : '');
      card.append(element('h3', teamName(event.winner_team) + ' wins' + (headlineDetail ? ' · ' + headlineDetail : '')));
      const summary = (result ? result + ' · ' : '') + teamName(call.serving_team) + ' serving';
      card.append(element('p', summary + (call.provisional ? ' · Earlier call unresolved' : '')));
      if (serveVerified && event.reason) {
        const evidence = element('details');
        if (!confirmed) evidence.open = true;
        evidence.append(element('summary', 'Verified from next serve formation'), element('p', event.reason));
        card.append(evidence);
      } else if (event.prediction_basis) {
        const evidence = element('details');
        if (!confirmed) evidence.open = true;
        evidence.append(element('summary', 'Why this call?'), element('p', event.prediction_basis));
        card.append(evidence);
      }
      if (!confirmed) {
        card.append(element('p', 'Scoreboard updated at frame ' + event.frame_idx
          + '. Is this rally result correct?', 'clip-call-question'));
      }
    } else {
      card.append(element('h3', 'Who won this rally?'), element('p', event.reason?.replace(/^REVIEW: /, '')),
        element('p', 'Score held until you choose a winner.'));
    }
    const actions = element('div', '', 'clip-call-actions');
    if (call && !confirmed) {
      actions.append(button('Yes, correct', () => onSave(event, {confirm: true}), true));
    }
    const edit = button(!call ? 'Choose winner' : confirmed ? 'Change call' : 'No, fix call', () => {
      jumpToCall(event.frame_idx);
      // Saving one rally refreshes the full timeline. Keep other actions
      // disabled while the user has a correction open.
      const otherCards = [...list.children].filter(el => el !== card);
      for (const other of otherCards) other.inert = true;
      const form = correctionForm(event, call, onSave, () => {
        for (const other of otherCards) other.inert = false;
        form.remove();
        actions.hidden = false;
        edit.focus();
      });
      actions.hidden = true;
      card.append(form);
      form.querySelector('select').focus({preventScroll: true});
    });
    actions.append(edit, button('View frame', () => jumpToCall(event.frame_idx)), button('Replay ending', () => {
      cancelReplay();
      pendingFrame = null;
      video.currentTime = Math.max(0, timeAt(event.frame_idx) - 1.6);
      video.play().catch(() => video.pause());
    }));
    addRallyReplay(actions);
    card.append(actions);
    if (confirmed) completed.push(card);
    else list.append(card);
  }
  list.append(...completed);
  list.hidden = false;
}
