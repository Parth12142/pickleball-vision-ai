// AI Biomechanical Coach — Single-Stroke Biomechanics Lab + Live Pose & Court Position Lab

const VIEW_RELIABILITY_MATRIX = {
  side: {
    label: "SIDE VIEW (90°)",
    items: [
      { name: "Elbow Angle", ok: true, tag: "VALID" },
      { name: "Lead Knee", ok: true, tag: "VALID" },
      { name: "Contact Height", ok: true, tag: "VALID" },
      { name: "Hip Drive", ok: true, tag: "VALID" },
      { name: "Trunk Turn (2D)", ok: false, tag: "FORESHORTENED" },
      { name: "Stance Width", ok: false, tag: "LATERAL DEPTH" },
    ],
  },
  front45: {
    label: "45° FRONT VIEW",
    items: [
      { name: "Elbow Angle", ok: true, tag: "VALID" },
      { name: "Lead Knee", ok: true, tag: "VALID" },
      { name: "Trunk Turn", ok: true, tag: "VALID" },
      { name: "Contact Height", ok: true, tag: "VALID" },
      { name: "Stance Width", ok: true, tag: "VALID" },
      { name: "Hip Drive", ok: false, tag: "COMPRESSED" },
    ],
  },
  back: {
    label: "BACK VIEW",
    items: [
      { name: "Elbow Angle", ok: true, tag: "VALID" },
      { name: "Trunk Turn", ok: true, tag: "VALID" },
      { name: "Stance Width", ok: true, tag: "VALID" },
      { name: "Lead Knee", ok: false, tag: "OCCLUDED" },
      { name: "Contact Height", ok: false, tag: "DEPTH AXIS" },
      { name: "Hip Drive", ok: false, tag: "OCCLUDED" },
    ],
  },
};

const STROKE_TARGETS = {
  forehand: { elbow: [120, 165], knee: [120, 155], trunk: 25, height: [0.70, 1.05], hip: 0.08, stance: [0.35, 0.75] },
  backhand: { elbow: [130, 175], knee: [120, 155], trunk: 20, height: [0.70, 1.05], hip: 0.08, stance: [0.35, 0.75] },
  serve:    { elbow: [140, 175], knee: [130, 170], trunk: 20, height: [0.55, 0.90], hip: 0.10, stance: [0.40, 0.80] },
  volley:   { elbow: [100, 145], knee: [110, 145], trunk: 15, height: [0.80, 1.20], hip: 0.05, stance: [0.35, 0.75] },
  dink:     { elbow: [110, 155], knee: [100, 140], trunk: 10, height: [0.50, 0.85], hip: 0.04, stance: [0.35, 0.75] },
  overhead: { elbow: [155, 180], knee: [140, 175], trunk: 25, height: [1.35, 1.95], hip: 0.06, stance: [0.35, 0.80] },
};

// ============================================================================
// 1. COURT-POSITION TELEMETRY REVIEWER
// ============================================================================

export function analyzeCoach(data, slot) {
  if (!data || !Array.isArray(data.telemetry_stream) || !data.telemetry_stream.length)
    throw new Error("This file has no telemetry frames. Choose a pipeline telemetry JSON file.");
  if (data.court?.calibrated !== true && data.court_calibrated !== true)
    throw new Error("The court is not calibrated. Calibrate the clip and run the pipeline first.");
  const frames = data.telemetry_stream;
  let observed = 0, nearLine = 0, deep = 0;
  for (const frame of frames) {
    if (!Array.isArray(frame?.players)) continue;
    const player = frame.players.find((p) => p?.slot === slot);
    if (!player || player.is_coasting || !["near", "far"].includes(player.side)) continue;
    const point = player.court_ft;
    if (!Array.isArray(point) || point.length < 2 || !point.slice(0, 2).every(Number.isFinite)) continue;
    const [x, y] = point;
    if (x < 0 || x > 20 || y < 0 || y > 44 || (player.side === "near" ? y < 22 : y > 22)) continue;
    observed++;
    const distanceFromNet = Math.abs(y - 22);
    if (distanceFromNet <= 10) nearLine++;
    if (distanceFromNet > 15) deep++;
  }
  if (!observed) throw new Error(`No usable calibrated observations for ${slot}. Choose another player or clip.`);
  const coverage = observed / frames.length;
  const linePct = Math.round((100 * nearLine) / observed);
  const deepPct = Math.round((100 * deep) / observed);
  let focus;
  if (coverage < 0.5) focus = "Tracking coverage is limited. Review the video and improve calibration or visibility before drawing conclusions.";
  else if (linePct < 25) focus = "This clip shows relatively little time near the kitchen line. Review whether there were safe chances to move forward after your shot.";
  else focus = "This clip includes time near the kitchen line. Review how you recover to a balanced position after each shot.";
  return { observed, total: frames.length, coverage: Math.round(coverage * 100), linePct, deepPct, focus };
}

// ============================================================================
// 2. SINGLE-STROKE BIOMECHANICS LAB CONTROLLER
// ============================================================================

function initStrokeBiomechanicsLab() {
  const dropzone = document.getElementById("sc-dropzone");
  const fileInput = document.getElementById("sc-file-input");
  const fileLabel = document.getElementById("sc-file-label");
  const fileSub = document.getElementById("sc-file-sub");
  const rawWrap = document.getElementById("sc-raw-preview-wrap");
  const rawVideo = document.getElementById("sc-raw-video");

  const strokeSel = document.getElementById("sc-stroke-select");
  const viewSel = document.getElementById("sc-view-select");
  const handSel = document.getElementById("sc-hand-select");
  const analyzeBtn = document.getElementById("sc-analyze-btn");
  const analyzeBtnLabel = document.getElementById("sc-analyze-btn-label");
  const sampleBtn = document.getElementById("sc-load-sample-btn");
  const statusBar = document.getElementById("sc-status-bar");
  const statusText = document.getElementById("sc-status-text");

  const viewPill = document.getElementById("sc-view-pill");
  const camMarker = document.getElementById("sc-cam-marker");
  const viewMatrix = document.getElementById("sc-view-matrix");

  const resultsSec = document.getElementById("sc-results-section");
  const previewVideo = document.getElementById("sc-preview-video");
  const speedCanvas = document.getElementById("sc-speed-canvas");
  const metricsGrid = document.getElementById("sc-metrics-grid");
  const feedbackList = document.getElementById("sc-feedback-list");

  if (!analyzeBtn || !viewSel) return;

  let selectedFile = null;
  let rawObjectUrl = null;
  let activeReport = null;
  let requestSeq = 0;

  function escapeHtml(value) {
    return String(value ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  // Sub-tab switching (Single-Stroke Lab vs Live Lab)
  document.querySelectorAll("[data-coach-tab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.coachTab;
      document.querySelectorAll("[data-coach-tab]").forEach((b) => b.classList.toggle("active", b === btn));
      document.getElementById("aicoach-panel-stroke")?.classList.toggle("hidden", target !== "stroke-lab");
      document.getElementById("aicoach-panel-live")?.classList.toggle("hidden", target !== "live-lab");
      if (target === "stroke-lab" && activeReport) {
        requestAnimationFrame(() => drawWristVelocityChart());
      }
    });
  });

  function setStatus(msg, mode = "normal") {
    if (!statusText || !statusBar) return;
    statusText.textContent = msg;
    statusBar.classList.toggle("error", mode === "error");
    statusBar.classList.toggle("busy", mode === "busy");
  }

  function updateViewGuide() {
    const view = viewSel.value || "side";
    const info = VIEW_RELIABILITY_MATRIX[view] || VIEW_RELIABILITY_MATRIX.side;
    if (viewPill) viewPill.textContent = info.label;
    if (camMarker) {
      camMarker.className = `acd-camera view-${view}`;
    }
    if (viewMatrix) {
      viewMatrix.innerHTML = info.items
        .map(
          (item) => `
          <div class="aicoach-vm-chip ${item.ok ? "valid" : "caution"}">
            <span>${item.name}</span>
            <b>${item.ok ? "✓" : "⚠"} ${item.tag}</b>
          </div>`
        )
        .join("");
    }
  }

  viewSel.addEventListener("change", updateViewGuide);
  updateViewGuide();

  // File Selection & Drag-and-Drop
  function handleFileChosen(file) {
    if (!file) return;
    if (!/\.(mp4|webm)$/i.test(file.name)) {
      setStatus("Please choose an .mp4 or .webm video clip.", "error");
      return;
    }
    if (file.size > 100_000_000) {
      setStatus("Video exceeds 100 MB limit. Trim to a single stroke (≤ 15s).", "error");
      return;
    }
    selectedFile = file;
    if (fileLabel) fileLabel.textContent = `Selected: ${file.name}`;
    if (fileSub) fileSub.textContent = `${(file.size / (1024 * 1024)).toFixed(2)} MB · Ready for RTMPose + 1€ biomechanical analysis`;
    if (rawObjectUrl) URL.revokeObjectURL(rawObjectUrl);
    rawObjectUrl = URL.createObjectURL(file);
    if (rawVideo && rawWrap) {
      rawVideo.src = rawObjectUrl;
      rawWrap.hidden = false;
    }
    setStatus(`"${file.name}" staged. Confirm stroke, camera view, and hitting hand, then click Analyze.`);
  }

  fileInput?.addEventListener("change", () => {
    handleFileChosen(fileInput.files?.[0]);
    fileInput.value = "";
  });
  if (dropzone) {
    ["dragenter", "dragover"].forEach((ev) =>
      dropzone.addEventListener(ev, (e) => {
        e.preventDefault();
        dropzone.classList.add("dragging");
      })
    );
    ["dragleave", "drop"].forEach((ev) =>
      dropzone.addEventListener(ev, (e) => {
        e.preventDefault();
        dropzone.classList.remove("dragging");
      })
    );
    dropzone.addEventListener("drop", (e) => handleFileChosen(e.dataTransfer?.files?.[0]));
  }

  // Load Sample Forehand
  async function loadSample(forceReanalyze = false) {
    const seq = ++requestSeq;
    selectedFile = null;
    if (rawWrap) rawWrap.hidden = true;
    if (fileLabel) fileLabel.textContent = "Using Sample Clip: clips/forehand1.mp4 (Drop your own clip anytime)";
    if (fileSub) fileSub.textContent = "60 frames @ 30.0 FPS (2.00s) · Single-player forehand clip";

    analyzeBtn.disabled = true;
    setStatus("Loading AI Coach biomechanical telemetry…", "busy");
    try {
      let res;
      if (forceReanalyze) {
        res = await fetch("/api/coach/analyze-sample", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            stroke: strokeSel.value,
            view: viewSel.value,
            hand: handSel.value,
          }),
        });
      } else {
        res = await fetch("/api/coach/sample");
        if (res.status === 404) {
          const ct = res.headers.get("Content-Type") || "";
          if (!ct.includes("application/json")) {
            const staticRes = await fetch(`/outputs/forehand1_coach_report.json?t=${Date.now()}`);
            if (staticRes.ok && seq === requestSeq) {
              const staticReport = await staticRes.json();
              renderBiomechanicsReport(staticReport, "/outputs/forehand1_coach_preview.mp4");
              setStatus("Sample stroke loaded. (Restart `python3 frontend/serve.py` to analyze new uploaded clips.)");
              return;
            }
          }
        }
      }
      const data = await res.json().catch(() => null);
      if (seq !== requestSeq) return;
      if (!res.ok || !data?.report) {
        if (res.status === 404 && !data?.error) {
          throw new Error("Restart `python3 frontend/serve.py` in your terminal to enable live stroke analysis.");
        }
        throw new Error(data?.error || "Could not load sample report.");
      }
      renderBiomechanicsReport(data.report, data.preview_url);
      setStatus("Sample stroke analyzed. Scrub the wrist velocity curve or upload your own stroke clip above.");
    } catch (err) {
      if (seq === requestSeq) setStatus(err.message || "Failed to load sample clip.", "error");
    } finally {
      if (seq === requestSeq) analyzeBtn.disabled = false;
    }
  }

  sampleBtn?.addEventListener("click", () => {
    strokeSel.value = "forehand";
    viewSel.value = "side";
    handSel.value = "right";
    updateViewGuide();
    loadSample(false);
  });

  // Primary Analyze Button
  analyzeBtn.addEventListener("click", async () => {
    if (!selectedFile) {
      await loadSample(true);
      return;
    }

    const seq = ++requestSeq;
    analyzeBtn.disabled = true;
    if (analyzeBtnLabel) analyzeBtnLabel.textContent = "Analyzing 17-Joint Kinematics…";
    setStatus("Running RTMPose + 1€ Filter + Wrist Speed Peak Detection + Skeleton HUD…", "busy");

    try {
      const res = await fetch("/api/coach/analyze", {
        method: "POST",
        headers: {
          "Content-Type": "application/octet-stream",
          "X-Stroke": strokeSel.value,
          "X-View": viewSel.value,
          "X-Hand": handSel.value,
          "X-Filename": encodeURIComponent(selectedFile.name),
        },
        body: selectedFile,
      });
      const data = await res.json().catch(() => null);
      if (seq !== requestSeq) return;
      if (!res.ok || !data?.report) {
        if (res.status === 404 && !data?.error) {
          throw new Error("Please restart `python3 frontend/serve.py` in your terminal to activate `/api/coach/analyze`.");
        }
        throw new Error(data?.error || "Stroke analysis failed.");
      }
      renderBiomechanicsReport(data.report, data.preview_url);
      setStatus("Biomechanical analysis complete! Review your skeleton HUD, wrist speed curve, and prescriptions below.");
      resultsSec?.scrollIntoView({ behavior: "smooth", block: "start" });
    } catch (err) {
      if (seq === requestSeq) setStatus(err.message || "Analysis failed.", "error");
    } finally {
      if (seq === requestSeq) {
        analyzeBtn.disabled = false;
        if (analyzeBtnLabel) analyzeBtnLabel.textContent = "Analyze Stroke Biomechanics";
      }
    }
  });

  // Normalize Schema v1.2.0 fields (handles both `contact` and legacy `contact_detection`)
  function getContactInfo(r) {
    if (r.contact) {
      return {
        frame: r.contact.frame_idx,
        timeS: r.contact.timestamp_s,
        conf: r.contact.confidence,
        method: r.contact.method,
        curve: r.contact.wrist_speed_curve || [],
      };
    }
    const cd = r.contact_detection || {};
    return {
      frame: cd.contact_frame ?? 0,
      timeS: cd.contact_time_s ?? 0,
      conf: cd.confidence ?? 0.8,
      method: cd.method || "wrist_speed_peak",
      curve: cd.wrist_speed_curve || [],
    };
  }

  function renderBiomechanicsReport(r, previewUrl) {
    activeReport = r;
    if (resultsSec) resultsSec.hidden = false;

    const stroke = (r.stroke || r.clip_metadata?.stroke || strokeSel.value || "forehand").toLowerCase();
    const view = (r.camera_view || r.clip_metadata?.view || viewSel.value || "side").toLowerCase();
    const hand = (r.hand || r.clip_metadata?.hand || handSel.value || "right").toLowerCase();
    const fps = r.fps || r.clip_metadata?.fps || 30.0;
    const totalFrames = r.total_frames || r.clip_metadata?.total_frames || 60;
    const contact = getContactInfo(r);
    const bs = r.body_scale || {};
    const m = r.metrics || {};
    const unreliableList = r.unreliable_metrics || m.unreliable_metrics || [];
    const unreliableMap = Object.fromEntries(unreliableList.map((u) => [u.metric, u.reason]));

    const titleCap = stroke.charAt(0).toUpperCase() + stroke.slice(1);
    const reportHeading = document.getElementById("sc-report-heading");
    if (reportHeading) {
      reportHeading.textContent = `${titleCap} Biomechanical Breakdown (${hand.toUpperCase()}-Handed · ${view.toUpperCase()})`;
    }

    const metaBadge = document.getElementById("sc-video-meta-badge");
    if (metaBadge) metaBadge.textContent = `${Number(fps).toFixed(1)} FPS · ${totalFrames} Frames`;

    const lifterBadge = document.getElementById("sc-lifter-badge");
    if (lifterBadge) {
      lifterBadge.textContent =
        r.lifting?.mode === "3d"
          ? "3D MotionBERT Lifter Active"
          : `2D Projection (${r.lifting?.model || "MotionBERT"} Fallback)`;
    }

    if (previewVideo && previewUrl) {
      previewVideo.src = `${previewUrl}?t=${Date.now()}`;
      previewVideo.playbackRate = 1.0;
      previewVideo.load();
      previewVideo.play().catch(() => {});
      document.querySelectorAll("[data-sc-speed]").forEach((b) => {
        b.classList.toggle("active", Number(b.dataset.scSpeed) === 1);
      });
    }

    // Provenance tiles
    const setTxt = (id, val) => {
      const el = document.getElementById(id);
      if (el) el.textContent = val;
    };
    setTxt("sc-prov-contact", `Frame ${contact.frame} (${Number(contact.timeS).toFixed(2)}s)`);
    setTxt("sc-prov-method", `${contact.method} · ${Math.round((contact.conf || 0.5) * 100)}% conf`);
    setTxt("sc-prov-scale", bs.reference_scale_px ? `${Number(bs.reference_scale_px).toFixed(1)} px` : "—");
    setTxt("sc-prov-scale-type", `${bs.scale_type || "ready_stance"} (${Math.round((bs.confidence || 0) * 100)}% conf)`);

    if (bs.scale_change_warning) {
      const pct = bs.scale_change_ratio ? `${(bs.scale_change_ratio * 100).toFixed(1)}% shift` : ">15% shift";
      setTxt("sc-prov-stability", `⚠ ${pct}`);
      setTxt("sc-prov-stability-sub", "Depth lunge/zoom detected");
    } else {
      const pct = bs.scale_change_ratio != null ? `Δ ${(bs.scale_change_ratio * 100).toFixed(1)}%` : "Stable";
      setTxt("sc-prov-stability", `✓ ${pct}`);
      setTxt("sc-prov-stability-sub", "Within ≤15% scale tolerance");
    }

    setTxt("sc-prov-recovery", m.recovery_time_s != null ? `${Number(m.recovery_time_s).toFixed(2)} s` : "Not Settled");
    setTxt("sc-prov-trunk-src", `Trunk axis: ${(m.trunk_turn_source || "2d").toUpperCase()}`);

    // Render 6 Core Biomechanical Metric Cards
    const tCfg = STROKE_TARGETS[stroke] || STROKE_TARGETS.forehand;
    const cardSpecs = [
      {
        key: "elbow_hitting_deg",
        label: "Hitting Elbow Angle",
        val: m.elbow_hitting_deg,
        unit: "°",
        decimals: 1,
        target: tCfg.elbow,
        scaleMax: 180,
        note: m.elbow_non_hitting_deg != null ? `Non-hitting arm: ${m.elbow_non_hitting_deg.toFixed(1)}°` : "Scale-invariant 3-point joint angle",
      },
      {
        key: "knee_lead_deg",
        label: "Lead Knee Flexion",
        val: m.knee_lead_deg,
        unit: "°",
        decimals: 1,
        target: tCfg.knee,
        scaleMax: 180,
        allowLower: true,
        note: m.knee_trail_deg != null ? `Trail knee angle: ${m.knee_trail_deg.toFixed(1)}°` : "Athletic lower-body bend at impact",
      },
      {
        key: "trunk_turn_deg",
        label: "Trunk Turn Separation",
        val: m.trunk_turn_deg,
        unit: "°",
        decimals: 1,
        target: tCfg.trunk,
        scaleMax: 90,
        note: `Shoulder vs. hip separation (${(m.trunk_turn_source || "2d").toUpperCase()})`,
      },
      {
        key: "contact_height_ratio",
        label: "Contact Height Ratio",
        val: m.contact_height_ratio,
        unit: " ×",
        decimals: 2,
        target: tCfg.height,
        scaleMax: 2.0,
        note: "Wrist height above ankles ÷ L_ref",
      },
      {
        key: "hip_shift_ratio",
        label: "Hip Drive Shift",
        val: m.hip_shift_ratio,
        unit: " ×",
        decimals: 2,
        target: tCfg.hip,
        scaleMax: 0.35,
        note: "Prep-to-contact hip displacement ÷ L_ref",
      },
      {
        key: "stance_width_ratio",
        label: "Stance Width Ratio",
        val: m.stance_width_ratio,
        unit: " ×",
        decimals: 2,
        target: tCfg.stance,
        scaleMax: 1.2,
        note: "Inter-ankle base width ÷ L_ref",
      },
    ];

    if (metricsGrid) {
      metricsGrid.innerHTML = cardSpecs
        .map((spec) => {
          const cautionReason = unreliableMap[spec.key];
          let status = "good";
          let badgeText = "IN RANGE";
          if (spec.val == null) {
            status = "warning";
            badgeText = "OCCLUDED";
          } else if (cautionReason) {
            status = "warning";
            badgeText = "VIEW CAUTION";
          } else if (Array.isArray(spec.target)) {
            const [lo, hi] = spec.target;
            if (spec.val > hi || (!spec.allowLower && spec.val < lo)) {
              status = "needs_work";
              badgeText = "REVIEW";
            }
          } else if (spec.val < spec.target) {
            status = "needs_work";
            badgeText = "REVIEW";
          }

          const targetStr = Array.isArray(spec.target)
            ? `Reference: ${spec.target[0]}${spec.unit.trim()}–${spec.target[1]}${spec.unit.trim()}`
            : `Reference: ≥ ${spec.target}${spec.unit.trim()}`;
          const valStr = spec.val == null ? "—" : `${Number(spec.val).toFixed(spec.decimals)}${spec.unit}`;
          const pct = spec.val == null ? 0 : Math.max(6, Math.min(100, Math.round((spec.val / spec.scaleMax) * 100)));
          const subText = escapeHtml(cautionReason || spec.note);

          return `
            <article class="aicoach-metric-card status-${status}">
              <div class="aicoach-mc-top">
                <span class="aicoach-mc-label">${escapeHtml(spec.label)}</span>
                <span class="aicoach-mc-badge ${status}">${badgeText}</span>
              </div>
              <div>
                <div class="aicoach-mc-val">${escapeHtml(valStr)}</div>
                <div class="aicoach-mc-target">${escapeHtml(targetStr)}</div>
              </div>
              <div class="aicoach-mc-bar">
                <div class="aicoach-mc-bar-fill ${status}" style="width:${pct}%"></div>
              </div>
              <div class="aicoach-mc-sub">${subText}</div>
            </article>
          `;
        })
        .join("");
    }

    // Render Coaching Feedback Cards
    if (feedbackList) {
      const items = r.feedback || [];
      feedbackList.innerHTML = items
        .map((fb) => {
          const st = fb.status === "good" ? "good" : fb.status === "warning" ? "warning" : "needs_work";
          const icon = st === "good" ? "✅" : st === "warning" ? "⚠️" : "🎯";
          const title = escapeHtml((fb.aspect || "biomechanics").replace(/_/g, " "));
          return `
            <div class="aicoach-fb-item">
              <div class="aicoach-fb-icon ${st}">${icon}</div>
              <div class="aicoach-fb-body">
                <strong>${title}</strong>
                <p>${escapeHtml(fb.message)}</p>
              </div>
            </div>
          `;
        })
        .join("");
    }

    requestAnimationFrame(() => drawWristVelocityChart());
  }

  // Interactive Wrist Speed Canvas Chart + Live Playhead Scrubbing
  function drawWristVelocityChart() {
    if (!speedCanvas || !activeReport) return;
    const rect = speedCanvas.parentElement?.getBoundingClientRect();
    if (!rect || rect.width < 40) return;

    const dpr = window.devicePixelRatio || 1;
    const w = Math.floor(rect.width - 32);
    const h = Math.floor(rect.height - 18);
    speedCanvas.width = w * dpr;
    speedCanvas.height = h * dpr;
    const ctx = speedCanvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const contact = getContactInfo(activeReport);
    const curve = contact.curve;
    if (!curve || curve.length < 3) {
      ctx.fillStyle = "#94A3B8";
      ctx.font = "600 13px 'JetBrains Mono', monospace";
      ctx.textAlign = "center";
      ctx.fillText("Wrist velocity curve unavailable for this report", w / 2, h / 2);
      ctx.textAlign = "start";
      return;
    }

    const padL = 42, padR = 16, padT = 18, padB = 26;
    const cw = Math.max(40, w - padL - padR);
    const ch = Math.max(40, h - padT - padB);
    const maxV = Math.max(0.05, ...curve.filter(Number.isFinite)) * 1.18;
    const N = curve.length;

    const xOf = (idx) => padL + (idx / Math.max(1, N - 1)) * cw;
    const yOf = (val) => padT + ch - (Math.max(0, val || 0) / maxV) * ch;

    // 1. Ready Stance Shaded Window (first 10 frames)
    const readyEnd = Math.min(10, N - 1);
    ctx.fillStyle = "rgba(82, 196, 160, 0.08)";
    ctx.fillRect(padL, padT, xOf(readyEnd) - padL, ch);
    ctx.fillStyle = "rgba(141, 224, 196, 0.65)";
    ctx.font = "600 9.5px 'JetBrains Mono', monospace";
    ctx.fillText("L_ref READY", padL + 4, padT + 12);

    // 2. Horizontal Gridlines
    ctx.strokeStyle = "rgba(148, 163, 184, 0.14)";
    ctx.lineWidth = 1;
    for (let g = 0; g <= 3; g++) {
      const gy = padT + (g / 3) * ch;
      ctx.beginPath();
      ctx.moveTo(padL, gy);
      ctx.lineTo(padL + cw, gy);
      ctx.stroke();

      const labelVal = ((1 - g / 3) * maxV).toFixed(2);
      ctx.fillStyle = "#64748B";
      ctx.font = "500 10px 'JetBrains Mono', monospace";
      ctx.fillText(labelVal, 4, gy + 3);
    }

    // 3. Area Gradient under Speed Curve
    const grad = ctx.createLinearGradient(0, padT, 0, padT + ch);
    grad.addColorStop(0, "rgba(82, 196, 160, 0.42)");
    grad.addColorStop(1, "rgba(82, 196, 160, 0.01)");

    ctx.beginPath();
    ctx.moveTo(xOf(0), padT + ch);
    curve.forEach((v, i) => ctx.lineTo(xOf(i), yOf(v)));
    ctx.lineTo(xOf(N - 1), padT + ch);
    ctx.closePath();
    ctx.fillStyle = grad;
    ctx.fill();

    // 4. Smooth Speed Line
    ctx.beginPath();
    curve.forEach((v, i) => {
      if (i === 0) ctx.moveTo(xOf(i), yOf(v));
      else ctx.lineTo(xOf(i), yOf(v));
    });
    ctx.strokeStyle = "#52C4A0";
    ctx.lineWidth = 2.4;
    ctx.stroke();

    // 5. Contact Impact Peak Vertical Line & Marker
    const cf = Math.max(0, Math.min(N - 1, contact.frame));
    const cx = xOf(cf);
    const cy = yOf(curve[cf]);

    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = "#F97316";
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(cx, padT);
    ctx.lineTo(cx, padT + ch);
    ctx.stroke();
    ctx.restore();

    ctx.beginPath();
    ctx.arc(cx, cy, 5.5, 0, Math.PI * 2);
    ctx.fillStyle = "#F97316";
    ctx.fill();
    ctx.lineWidth = 2;
    ctx.strokeStyle = "#FFFFFF";
    ctx.stroke();

    ctx.fillStyle = "#FDBA74";
    ctx.font = "700 10px 'JetBrains Mono', monospace";
    const peakTag = `IMPACT F${cf}`;
    const tagX = Math.min(w - padR - 68, Math.max(padL + 4, cx - 28));
    ctx.fillText(peakTag, tagX, Math.max(padT + 11, cy - 10));

    // 6. Live Video Playhead Cursor
    if (previewVideo && previewVideo.duration > 0) {
      const curFrame = Math.min(N - 1, Math.round((previewVideo.currentTime / previewVideo.duration) * (N - 1)));
      const px = xOf(curFrame);
      ctx.strokeStyle = "rgba(255, 255, 255, 0.75)";
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.moveTo(px, padT);
      ctx.lineTo(px, padT + ch);
      ctx.stroke();

      const readout = document.getElementById("sc-live-frame-readout");
      if (readout) {
        readout.textContent = `Frame ${curFrame} / ${N - 1} (${previewVideo.currentTime.toFixed(2)}s)`;
      }
    }

    // X-axis frame labels
    ctx.fillStyle = "#64748B";
    ctx.font = "500 10px 'JetBrains Mono', monospace";
    ctx.fillText("Frame 0", padL, h - 6);
    ctx.fillText(`Frame ${N - 1}`, w - padR - 58, h - 6);
  }

  // Scrub video on chart click
  speedCanvas?.addEventListener("click", (e) => {
    if (!activeReport || !previewVideo || !previewVideo.duration) return;
    const rect = speedCanvas.getBoundingClientRect();
    const padL = 42, padR = 16;
    const cw = Math.max(40, rect.width - padL - padR);
    const frac = Math.max(0, Math.min(1, (e.clientX - rect.left - padL) / cw));
    previewVideo.pause();
    previewVideo.currentTime = frac * previewVideo.duration;
    drawWristVelocityChart();
  });

  previewVideo?.addEventListener("timeupdate", drawWristVelocityChart);
  window.addEventListener("resize", () => {
    if (activeReport && !document.getElementById("page-ai-coach")?.classList.contains("hidden")) {
      drawWristVelocityChart();
    }
  });

  // Playback Speed & Jump-to-Contact Controls
  document.getElementById("sc-jump-contact-btn")?.addEventListener("click", () => {
    if (!activeReport || !previewVideo) return;
    const contact = getContactInfo(activeReport);
    previewVideo.pause();
    previewVideo.currentTime = contact.timeS;
    drawWristVelocityChart();
  });

  document.querySelectorAll("[data-sc-speed]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const spd = Number(btn.dataset.scSpeed || 1);
      if (previewVideo) {
        previewVideo.playbackRate = spd;
        previewVideo.play().catch(() => {});
      }
      document.querySelectorAll("[data-sc-speed]").forEach((b) => b.classList.toggle("active", b === btn));
    });
  });

  // Download JSON Report (Schema v1.2.0)
  document.getElementById("sc-download-json-btn")?.addEventListener("click", () => {
    if (!activeReport) return;
    const stroke = activeReport.stroke || "stroke";
    const blob = new Blob([JSON.stringify(activeReport, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `${stroke}_coach_report_v1.2.0.json`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  });

  // Auto-load sample forehand report so AI Coach opens ready to explore
  loadSample(false);

  // Redraw chart when AI Coach navbar button is clicked
  document.querySelectorAll('[data-page="ai-coach"]').forEach((btn) => {
    btn.addEventListener("click", () => {
      setTimeout(() => drawWristVelocityChart(), 320);
    });
  });
}

export function initCoach() {
  initStrokeBiomechanicsLab();

  const form = document.getElementById("coach-form");
  if (!form) return;
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const status = document.getElementById("coach-status");
    const result = document.getElementById("coach-result");
    result.hidden = true;
    status.textContent = "";
    try {
      const file = document.getElementById("coach-file").files[0];
      if (!file) throw new Error("Choose a telemetry JSON file first.");
      const data = JSON.parse(await file.text());
      const slot = document.getElementById("coach-player").value;
      const report = analyzeCoach(data, slot);
      document.getElementById("coach-summary").textContent = `${slot} · ${report.observed} of ${report.total} frames (${report.coverage}%) contain usable positions`;
      document.getElementById("coach-line").textContent = `${report.linePct}%`;
      document.getElementById("coach-deep").textContent = `${report.deepPct}%`;
      document.getElementById("coach-focus").textContent = report.focus;
      result.hidden = false;
    } catch (error) {
      status.textContent = error instanceof SyntaxError ? "Could not read this JSON file. Choose a valid telemetry file." : error.message;
    }
  });
}

// ============================================================================
// 3. LIVE WEBCAM & FRAME-BY-FRAME POSE TRACKER
// ============================================================================

export function jointAngle(points, a, vertex, b, threshold = 0.35) {
  const p = [points[a], points[vertex], points[b]];
  if (p.some((point) => !point || !point.every(Number.isFinite) || point[2] < threshold)) return null;
  const u = [p[0][0] - p[1][0], p[0][1] - p[1][1]];
  const v = [p[2][0] - p[1][0], p[2][1] - p[1][1]];
  const lengths = Math.hypot(...u) * Math.hypot(...v);
  if (lengths < 1e-6) return null;
  return Math.round((Math.acos(Math.max(-1, Math.min(1, (u[0] * v[0] + u[1] * v[1]) / lengths))) * 180) / Math.PI);
}

export function poseMeasurements(points, hand = "right") {
  const angle = (a, b, c) => jointAngle(points, a, b, c);
  const nose = points[0];
  const wrists = [points[9], points[10]].filter((p) => p && p.every(Number.isFinite) && p[2] >= 0.35);
  const reach =
    !nose || !nose.every(Number.isFinite) || nose[2] < 0.35 || !wrists.length
      ? "Not visible"
      : wrists.some((p) => p[1] < nose[1])
      ? "Wrist above nose"
      : "Wrists below nose";
  const good = (p) => p && p.length >= 3 && p.every(Number.isFinite) && p[2] >= 0.35;
  const shoulders = [points[5], points[6]],
    ankles = [points[15], points[16]];
  const wrist = points[hand === "left" ? 9 : 10];
  let relativeReach = null;
  if ([...shoulders, ...ankles, wrist].every(good)) {
    const mid = (pair) => [(pair[0][0] + pair[1][0]) / 2, (pair[0][1] + pair[1][1]) / 2];
    const shoulder = mid(shoulders),
      ankle = mid(ankles);
    const scale = Math.hypot(shoulder[0] - ankle[0], shoulder[1] - ankle[1]);
    if (scale >= 10) relativeReach = (ankle[1] - wrist[1]) / scale;
  }
  return { leftElbow: angle(5, 7, 9), rightElbow: angle(6, 8, 10), leftKnee: angle(11, 13, 15), rightKnee: angle(12, 14, 16), reach, relativeReach };
}

export function initLiveCoach() {
  const video = document.getElementById("coach-video");
  const canvas = document.getElementById("coach-pose-canvas");
  const status = document.getElementById("coach-live-status");
  const measurements = document.getElementById("coach-measurements");
  const fileInput = document.getElementById("coach-video-file");
  if (!video || !canvas) return;
  const preview = canvas.parentElement;
  const ctx = canvas.getContext("2d");
  const snapshot = document.createElement("canvas");
  const snapshotCtx = snapshot.getContext("2d");
  const handInput = document.getElementById("coach-hand");
  const edges = [
    [5, 6], [5, 7], [7, 9], [6, 8], [8, 10],
    [5, 11], [6, 12], [11, 12], [11, 13], [13, 15],
    [12, 14], [14, 16], [0, 1], [0, 2], [1, 3], [2, 4], [0, 5], [0, 6],
  ];
  const cameraFrameSize = 512;
  const cameraFrameInterval = 50;
  const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
  let stream = null,
    objectUrl = null,
    cameraSession = null,
    overlayTimeout = null,
    generation = 0;

  function clearPose() {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    measurements.replaceChildren();
  }

  function stop() {
    generation++;
    cameraSession?.abort();
    cameraSession = null;
    clearTimeout(overlayTimeout);
    if (stream) stream.getTracks().forEach((track) => track.stop());
    stream = null;
    video.pause();
    video.srcObject = null;
    video.removeAttribute("src");
    video.load();
    if (objectUrl) URL.revokeObjectURL(objectUrl);
    objectUrl = null;
    video.hidden = true;
    video.controls = true;
    preview.classList.remove("is-camera");
    clearPose();
  }

  async function requestPose(body, contentType, signal) {
    const response = await fetch("/api/coach/pose", {
      method: "POST",
      headers: { "Content-Type": contentType },
      body,
      signal,
    });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.error || "Pose service unavailable.");
    return data;
  }

  function poseError(error) {
    return error.message === "Failed to fetch" ? "Cannot reach the pose server." : error.message || "Unable to analyze frame.";
  }

  function drawPose(data, live = false) {
    const hand = handInput?.value || "right";
    const hittingArm = hand === "left" ? [5, 7, 9] : [6, 8, 10];
    ctx.lineWidth = Math.max(2, data.width / 400);
    measurements.replaceChildren();
    for (const [index, points] of data.people.entries()) {
      if (live) {
        ctx.lineWidth = 3;
        ctx.lineCap = "round";
      }
      for (const [a, b] of edges) {
        if (!points[a] || !points[b] || points[a][2] < 0.35 || points[b][2] < 0.35) continue;
        ctx.strokeStyle = live && hittingArm.includes(a) && hittingArm.includes(b) ? "#FFD700" : "#52C4A0";
        ctx.beginPath();
        ctx.moveTo(points[a][0], points[a][1]);
        ctx.lineTo(points[b][0], points[b][1]);
        ctx.stroke();
      }
      const metrics = poseMeasurements(points, hand);
      const visible = points.filter((p) => p && p[2] >= 0.35);
      const label = `Player ${index + 1}`;
      if (visible.length) {
        const x = Math.max(0, Math.min(...visible.map((p) => p[0])));
        const y = Math.max(18, Math.min(...visible.map((p) => p[1])) - 8);
        ctx.font = `bold ${Math.max(14, Math.round(data.width / 60))}px sans-serif`;
        ctx.lineWidth = 3;
        ctx.strokeStyle = "#0E1116";
        ctx.fillStyle = "#fff";
        ctx.strokeText(label, x, y);
        ctx.fillText(label, x, y);
      }
      const card = document.createElement("div");
      const degrees = (value) => (value === null ? "—" : `${value}°`);
      const heading = document.createElement("strong");
      heading.textContent = label;
      const detail = document.createElement("p");
      detail.textContent = `Elbows L/R: ${degrees(metrics.leftElbow)} / ${degrees(metrics.rightElbow)} · Knees L/R: ${degrees(metrics.leftKnee)} / ${degrees(metrics.rightKnee)} · ${metrics.reach} · Wrist reach: ${
        metrics.relativeReach === null ? "—" : metrics.relativeReach.toFixed(2) + " × L_ref"
      }`;
      card.append(heading, detail);
      measurements.append(card);
      const hittingWrist = points[hittingArm[2]];
      for (const point of visible) {
        const [x, y] = point;
        const highlight = live && point === hittingWrist;
        ctx.fillStyle = highlight ? "#FFD700" : live ? "#286EFF" : "#fff";
        ctx.beginPath();
        ctx.arc(x, y, highlight ? 5 : Math.max(3, data.width / 250), 0, Math.PI * 2);
        ctx.fill();
      }
    }
    const message = `${data.people.length} ${data.people.length === 1 ? "person" : "people"} tracked in frame.`;
    if (status.textContent !== message) status.textContent = message;
  }

  async function runCamera(signal) {
    let lastFrameTime = -1;
    try {
      while (!signal.aborted) {
        if (video.readyState < 2 || video.paused || video.currentTime === lastFrameTime) {
          await wait(cameraFrameInterval);
          continue;
        }
        const started = performance.now();
        lastFrameTime = video.currentTime;
        const scale = Math.min(1, cameraFrameSize / Math.max(video.videoWidth, video.videoHeight));
        const width = Math.round(video.videoWidth * scale);
        const height = Math.round(video.videoHeight * scale);
        if (snapshot.width !== width || snapshot.height !== height) {
          snapshot.width = width;
          snapshot.height = height;
        }
        snapshotCtx.drawImage(video, 0, 0, width, height);
        const frame = await new Promise((resolve) => snapshot.toBlob(resolve, "image/jpeg", 0.7));
        if (signal.aborted) return;
        if (!frame) throw new Error("Unable to capture a camera frame.");
        const data = await requestPose(frame, "image/jpeg", signal);
        if (signal.aborted) return;
        if (canvas.width !== data.width || canvas.height !== data.height) {
          canvas.width = data.width;
          canvas.height = data.height;
        }
        clearTimeout(overlayTimeout);
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        drawPose(data, true);
        overlayTimeout = setTimeout(clearPose, 500);
        const remaining = cameraFrameInterval - (performance.now() - started);
        if (remaining > 0) await wait(remaining);
      }
    } catch (error) {
      if (signal.aborted) return;
      clearTimeout(overlayTimeout);
      clearPose();
      status.textContent = poseError(error);
    }
  }

  async function runClip(token) {
    while (token === generation) {
      if (video.readyState < 2 || video.paused || video.ended) {
        if (video.ended) {
          status.textContent = "Video finished. Press play to review it again.";
        }
        await wait(100);
        continue;
      }
      video.pause();
      const scale = Math.min(1, 960 / video.videoWidth);
      snapshot.width = Math.round(video.videoWidth * scale);
      snapshot.height = Math.round(video.videoHeight * scale);
      snapshotCtx.drawImage(video, 0, 0, snapshot.width, snapshot.height);
      const frame = snapshot.toDataURL("image/jpeg", 0.8);
      canvas.width = snapshot.width;
      canvas.height = snapshot.height;
      ctx.drawImage(snapshot, 0, 0);
      status.textContent = "Analyzing frame…";
      try {
        const data = await requestPose(JSON.stringify({ image: frame.split(",")[1] }), "application/json");
        if (token !== generation) return;
        const image = new Image();
        image.src = frame;
        await image.decode();
        if (token !== generation) return;
        canvas.width = data.width;
        canvas.height = data.height;
        ctx.drawImage(image, 0, 0);
        drawPose(data);
        await video.play();
        await wait(100);
      } catch (error) {
        if (token === generation) status.textContent = poseError(error);
        return;
      }
    }
  }

  document.getElementById("coach-camera")?.addEventListener("click", async () => {
    stop();
    const token = generation;
    try {
      const selected = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
      if (token !== generation) {
        selected.getTracks().forEach((track) => track.stop());
        return;
      }
      stream = selected;
      video.srcObject = stream;
      preview.classList.add("is-camera");
      video.controls = false;
      video.hidden = false;
      await video.play();
      if (token !== generation) return;
      status.textContent = "Starting pose detection…";
      cameraSession = new AbortController();
      runCamera(cameraSession.signal);
    } catch (error) {
      if (token === generation) {
        stop();
        status.textContent = `Camera unavailable: ${error.message}`;
      }
    }
  });

  fileInput?.addEventListener("change", async () => {
    const file = fileInput.files[0];
    stop();
    if (!file) return;
    const token = generation;
    objectUrl = URL.createObjectURL(file);
    video.src = objectUrl;
    video.hidden = false;
    try {
      await video.play();
      status.textContent = "Starting pose detection…";
      runClip(token);
    } catch (error) {
      status.textContent = `Could not play video: ${error.message}`;
    }
  });

  document.getElementById("coach-stop")?.addEventListener("click", () => {
    stop();
    if (fileInput) fileInput.value = "";
    status.textContent = "Tracking stopped.";
  });

  document.addEventListener("visibilitychange", () => {
    if (document.hidden && stream) {
      stop();
      status.textContent = "Camera stopped while the page was hidden.";
    }
  });

  return stop;
}
