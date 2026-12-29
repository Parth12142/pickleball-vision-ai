"use strict";

const $ = id => document.getElementById(id);
const picker = $("clip");
const video = $("video");
const frameInput = $("frame");
const rallies = $("rallies");
const status = $("status");
let choices, clip, entry, revision, times = [];
let currentFrame = 0;
let rallyStart = null;
let dirty = false;
let saving = false;

function message(text, error = false) {
  status.textContent = text;
  status.dataset.error = error;
}

async function request(url, options) {
  const response = await fetch(url, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "Request failed.");
  return data;
}

function fillSelect(select, values, selected = null, label = value => value) {
  select.replaceChildren(new Option("Unknown", ""), ...values.map(value => new Option(label(value), value)));
  select.value = selected ?? "";
}

function teamLabel(team) {
  return team === "A" ? "A · Near" : "B · Far";
}

function markDirty() {
  dirty = true;
  $("save").disabled = saving;
  message("Unsaved changes");
}

function numberOrNull(input) {
  return input.value === "" ? null : input.valueAsNumber;
}

function makeInput(tag, label, value) {
  const wrapper = document.createElement("label");
  wrapper.textContent = label;
  const input = document.createElement(tag);
  if (value != null) input.value = value;
  wrapper.append(input);
  return [wrapper, input];
}

function button(text, action) {
  const element = document.createElement("button");
  element.type = "button";
  element.textContent = text;
  element.addEventListener("click", action);
  return element;
}

function renderRallies() {
  rallies.replaceChildren();
  $("empty").hidden = entry.rallies.length > 0;
  for (const [index, rally] of entry.rallies.entries()) {
    const card = document.createElement("article");
    const top = document.createElement("div");
    top.className = "row";
    const title = document.createElement("strong");
    title.textContent = `Rally ${index + 1}`;
    const [verifiedLabel, verified] = makeInput("input", "Verified");
    verifiedLabel.className = "check";
    verifiedLabel.prepend(verified);
    verified.type = "checkbox";
    verified.checked = rally.verified;
    verified.addEventListener("change", () => { rally.verified = verified.checked; });
    top.append(title, verifiedLabel, button("Delete", () => {
      entry.rallies.splice(index, 1);
      renderRallies();
      markDirty();
    }));

    const grid = document.createElement("div");
    grid.className = "grid";
    for (const [key, label] of [["start_frame", "Start frame"], ["end_frame", "End frame"]]) {
      const [wrapper, input] = makeInput("input", label);
      input.type = "number";
      input.min = 0;
      input.max = times.length - 1;
      input.step = 1;
      input.required = true;
      input.value = rally[key] ?? "";
      input.addEventListener("input", () => { rally[key] = numberOrNull(input); });
      const cell = document.createElement("div");
      const controls = document.createElement("div");
      controls.className = "endpoint-buttons";
      const jump = button("Jump", () => seek(numberOrNull(input)));
      jump.setAttribute("aria-label", `Jump to rally ${index + 1} ${label.toLowerCase()}`);
      const use = button("Use current", () => {
        rally[key] = currentFrame;
        input.value = currentFrame;
        markDirty();
      });
      use.setAttribute("aria-label", `Use current frame for rally ${index + 1} ${label.toLowerCase()}`);
      controls.append(jump, use);
      cell.append(wrapper, controls);
      grid.append(cell);
    }
    for (const [key, label, values, display] of [
      ["winner_team", "Winner", choices.teams, teamLabel],
      ["reason", "Reason", choices.reasons, value => value.replaceAll("_", " ")],
    ]) {
      const [wrapper, select] = makeInput("select", label);
      fillSelect(select, values, rally[key], display);
      select.addEventListener("change", () => { rally[key] = select.value || null; });
      grid.append(wrapper);
    }
    card.append(top, grid);
    rallies.append(card);
  }
}

function frameAt(time) {
  let first = 0, last = times.length;
  while (first < last) {
    const middle = Math.floor((first + last) / 2);
    if (times[middle] <= time + 0.0001) first = middle + 1;
    else last = middle;
  }
  return Math.max(0, first - 1);
}

function displayFrame(index) {
  currentFrame = index;
  if (document.activeElement !== frameInput) frameInput.value = index;
  $("progress").textContent = `Frame ${index} of ${times.length - 1}`;
}

function seek(index) {
  if (video.readyState < 1 || !Number.isInteger(index)) return;
  index = Math.min(times.length - 1, Math.max(0, index));
  video.pause();
  const interval = times[index + 1] - times[index];
  // Seek inside the frame so container rounding cannot land on the previous image.
  video.currentTime = times[index] + (Number.isFinite(interval) ? Math.min(0.012, interval / 2) : 0.001);
  frameInput.value = index;
  displayFrame(index);
}

function syncFrame() {
  if (times.length && !video.seeking) displayFrame(frameAt(video.currentTime));
}

function setTransport(enabled) {
  for (const id of ["prev", "next", "frame", "go"]) $(id).disabled = !enabled;
  updateCapture();
}

function updateCapture() {
  const ready = !$("go").disabled && !picker.disabled;
  $("mark-start").disabled = !ready;
  $("mark-end").disabled = !ready || rallyStart === null;
  $("capture-status").textContent = rallyStart === null ? "" : `Start frame ${rallyStart}`;
}

function markStart() {
  if ($("mark-start").disabled) return;
  video.pause();
  rallyStart = currentFrame;
  updateCapture();
}

function markEnd() {
  if ($("mark-end").disabled) return;
  video.pause();
  if (currentFrame <= rallyStart) {
    message("Choose an end frame after the marked start.", true);
    return;
  }
  if (entry.rallies.some(rally => rally.start_frame <= currentFrame && rallyStart <= rally.end_frame)) {
    message("This range overlaps a saved or draft rally.", true);
    return;
  }
  addRally(rallyStart, currentFrame);
  entry.rallies.sort((first, second) => first.start_frame - second.start_frame);
  rallyStart = null;
  updateCapture();
  renderRallies();
  markDirty();
}

video.addEventListener("seeked", syncFrame);
if ("requestVideoFrameCallback" in video) {
  const onFrame = (_, metadata) => {
    if (times.length && !video.seeking) displayFrame(frameAt(metadata.mediaTime));
    video.requestVideoFrameCallback(onFrame);
  };
  video.requestVideoFrameCallback(onFrame);
} else {
  video.addEventListener("timeupdate", syncFrame);
}
video.addEventListener("loadedmetadata", () => {
  setTransport(true);
  syncFrame();
});
video.addEventListener("error", () => {
  setTransport(false);
  message("The labeling video could not be loaded.", true);
});
$("prev").addEventListener("click", () => seek(currentFrame - 1));
$("next").addEventListener("click", () => seek(currentFrame + 1));
$("go").addEventListener("click", () => seek(numberOrNull(frameInput)));
$("mark-start").addEventListener("click", markStart);
$("mark-end").addEventListener("click", markEnd);
frameInput.addEventListener("keydown", event => {
  if (event.key === "Enter") seek(numberOrNull(frameInput));
});
document.addEventListener("keydown", event => {
  if (event.altKey || event.ctrlKey || event.metaKey ||
      event.target.closest("input, select, textarea, [contenteditable]")) return;
  if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
    if ($("go").disabled || picker.disabled) return;
    event.preventDefault();
    const direction = event.key === "ArrowLeft" ? -1 : 1;
    seek(event.shiftKey ? frameAt(times[currentFrame] + direction * 5) : currentFrame + direction);
  } else if (!event.shiftKey && !event.repeat && event.key.toLowerCase() === "s") {
    markStart();
  } else if (!event.shiftKey && !event.repeat && event.key.toLowerCase() === "e") {
    markEnd();
  }
}, true);

async function openClip(name) {
  picker.disabled = true;
  updateCapture();
  $("fields").disabled = true;
  $("add").disabled = true;
  $("save").disabled = true;
  rallies.inert = true;
  video.pause();
  message("Loading clip…");
  try {
    const query = new URLSearchParams({clip: name});
    const data = await request(`/api/clip?${query}`);
    clip = name;
    $("blind").hidden = !data.source;
    if (data.source) {
      $("game-id").value = data.source.game_id;
      $("conditions").replaceChildren(...data.tags.map(tag => {
        const label = document.createElement("label");
        const box = document.createElement("input");
        box.type = "checkbox";
        box.value = tag;
        box.checked = data.source.conditions.includes(tag);
        label.className = "check";
        label.append(box, document.createTextNode(tag.replaceAll("_", " ")));
        return label;
      }));
    }
    entry = data.entry;
    entry.rallies ??= [];
    revision = data.revision;
    times = data.times;
    dirty = false;
    rallyStart = null;
    setTransport(false);
    video.src = `/video?${query}`;
    frameInput.max = times.length - 1;
    displayFrame(0);
    fillSelect($("format"), choices.formats, entry.score_format);
    fillSelect($("serving"), choices.teams, entry.starting_serving_team, teamLabel);
    fillSelect($("server"), [1, 2], entry.starting_server_number);
    $("score-a").value = entry.starting_score?.[0] ?? "";
    $("score-b").value = entry.starting_score?.[1] ?? "";
    $("clip-verified").checked = entry.verified;
    renderRallies();
    message("");
  } catch (error) {
    if (clip) picker.value = clip;
    message(error.message, true);
  } finally {
    picker.disabled = false;
    updateCapture();
    $("fields").disabled = !entry;
    $("add").disabled = !entry;
    $("save").disabled = !dirty;
    rallies.inert = false;
  }
}

picker.addEventListener("change", () => {
  if (dirty && !window.confirm("Discard unsaved changes to this clip?")) {
    picker.value = clip;
    return;
  }
  openClip(picker.value);
});
$("editor").addEventListener("input", markDirty);
$("editor").addEventListener("change", markDirty);
function addRally(start, end) {
  entry.rallies.push({start_frame: start, end_frame: end, winner_team: null, reason: null, verified: false});
}

$("add").addEventListener("click", () => {
  addRally(currentFrame, currentFrame);
  renderRallies();
  markDirty();
});
$("editor").addEventListener("submit", async event => {
  event.preventDefault();
  if (saving || !dirty) return;
  const score = [numberOrNull($("score-a")), numberOrNull($("score-b"))];
  if (score.includes(null) && score.some(value => value !== null)) {
    message("Enter both starting scores, or leave both blank.", true);
    return;
  }
  entry.score_format = $("format").value || null;
  entry.starting_score = score.every(value => value === null) ? null : score;
  entry.starting_serving_team = $("serving").value || null;
  entry.starting_server_number = Number($("server").value) || null;
  entry.verified = $("clip-verified").checked;
  saving = true;
  $("save").disabled = true;
  picker.disabled = true;
  updateCapture();
  $("fields").disabled = true;
  $("add").disabled = true;
  rallies.inert = true;
  message("Saving…");
  try {
    const data = await request("/api/clip", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({clip, entry, revision, game_id: $("game-id").value,
        conditions: [...$("conditions").querySelectorAll("input:checked")].map(box => box.value)}),
    });
    entry = data.entry;
    revision = data.revision;
    dirty = false;
    renderRallies();
    message($("blind").hidden ? "Saved to tests/ground_truth.json" : "Saved blind labels.");
  } catch (error) {
    message(error.message, true);
  } finally {
    saving = false;
    picker.disabled = false;
    updateCapture();
    $("fields").disabled = false;
    $("add").disabled = false;
    rallies.inert = false;
    $("save").disabled = !dirty;
  }
});
window.addEventListener("beforeunload", event => {
  if (dirty) {
    event.preventDefault();
    event.returnValue = true;
  }
});

async function init() {
  try {
    choices = await request("/api/clips");
    picker.replaceChildren(...choices.clips.map(name => new Option(name, name)));
    if (choices.clips.length) await openClip(choices.clips[0]);
    else message("No clips in the selected manifest.", true);
  } catch (error) {
    message(error.message, true);
  }
}

init();
