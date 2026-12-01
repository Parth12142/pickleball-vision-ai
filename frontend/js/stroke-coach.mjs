const input = document.querySelector("#clip"),
  drop = document.querySelector("#drop"),
  video = document.querySelector("#video"),
  status = document.querySelector("#status"),
  button = document.querySelector("#analyze");
let selected = null,
  url = null,
  report = null;

function choose(file) {
  if (!file) return;
  if (!/\.(mp4|webm)$/i.test(file.name)) {
    status.textContent = "Please choose an MP4 or WEBM file.";
    return;
  }
  selected = file;
  document.querySelector("#filename").textContent = file.name;
  if (url) URL.revokeObjectURL(url);
  url = URL.createObjectURL(file);
  video.src = url;
  video.hidden = false;
  document.querySelector("#results").hidden = true;
  status.textContent = "Clip ready. Choose your settings, then analyze.";
}

input.addEventListener("change", () => choose(input.files[0]));
for (const name of ["dragenter", "dragover"])
  drop.addEventListener(name, (e) => {
    e.preventDefault();
    drop.classList.add("drag");
  });
for (const name of ["dragleave", "drop"])
  drop.addEventListener(name, (e) => {
    e.preventDefault();
    drop.classList.remove("drag");
  });
drop.addEventListener("drop", (e) => choose(e.dataTransfer.files[0]));

button.addEventListener("click", async () => {
  if (!selected) {
    status.textContent = "Choose a clip to get started.";
    return;
  }
  if (selected.size > 100000000) {
    status.textContent = "Choose a video smaller than 100 MB.";
    return;
  }
  button.disabled = true;
  status.textContent = "Analyzing your clip locally with RTMPose + 1€ Filter…";
  document.querySelector("#results").hidden = true;
  try {
    const res = await fetch("/api/coach/analyze", {
      method: "POST",
      headers: {
        "Content-Type": "application/octet-stream",
        "X-Stroke": document.querySelector("#stroke").value.toLowerCase(),
        "X-View": document.querySelector("#view").value,
        "X-Hand": document.querySelector("#hand").value,
        "X-Filename": encodeURIComponent(selected.name),
      },
      body: selected,
    });
    const data = await res.json();
    if (!res.ok) throw Error(data.error || "Analysis failed.");
    report = data.report;
    if (data.preview_url) {
      video.src = `${data.preview_url}?t=${Date.now()}`;
      video.hidden = false;
      video.load();
    }
    render(report);
    status.textContent = "Analysis complete. Review the annotated skeleton video and biomechanical breakdown.";
  } catch (e) {
    status.textContent =
      e.message === "Failed to fetch"
        ? "Cannot reach the local coach server. Start frontend/serve.py and reload."
        : e.message;
  } finally {
    button.disabled = false;
  }
});

function render(r) {
  const contactTime = r.contact?.timestamp_s ?? r.contact_detection?.contact_time_s ?? 0;
  document.querySelector("#contact").textContent = `${Number(contactTime).toFixed(2)} s`;
  const grid = document.querySelector("#metrics");
  grid.replaceChildren();
  const unreliable = r.unreliable_metrics || r.metrics?.unreliable_metrics || [];
  const entries = [
    ["Hitting elbow", "elbow_hitting_deg", "°"],
    ["Lead knee", "knee_lead_deg", "°"],
    ["Trunk separation", "trunk_turn_deg", "°"],
    ["Contact height", "contact_height_ratio", " ×"],
    ["Stance width", "stance_width_ratio", " ×"],
    ["Hip shift", "hip_shift_ratio", " ×"],
  ];
  for (const [name, key, unit] of entries) {
    const node = document.createElement("div");
    node.className = "metric";
    const label = document.createElement("small");
    label.textContent = name;
    const value = document.createElement("strong");
    value.textContent =
      r.metrics[key] == null ? "—" : `${Number(r.metrics[key]).toFixed(unit === "°" ? 1 : 2)}${unit}`;
    const note = document.createElement("span");
    note.textContent = unreliable.some((x) => x.metric === key)
      ? "Review with caution"
      : "Relative to body scale";
    node.append(label, value, note);
    grid.append(node);
  }
  const list = document.querySelector("#feedback");
  list.replaceChildren();
  for (const item of r.feedback || []) {
    const node = document.createElement("div");
    node.className = "feedback";
    const title = document.createElement("b");
    title.textContent =
      item.status === "warning"
        ? "Visibility & perspective"
        : item.status === "good"
        ? "Within reference range"
        : "Review this position";
    const text = document.createElement("span");
    text.textContent = item.message;
    node.append(title, text);
    list.append(node);
  }
  document.querySelector("#results").hidden = false;
  document.querySelector("#results").scrollIntoView({ behavior: "smooth", block: "start" });
}

document.querySelector("#download").addEventListener("click", () => {
  if (!report) return;
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(report, null, 2)], { type: "application/json" }));
  a.download = "stroke-coach-report.json";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
});
