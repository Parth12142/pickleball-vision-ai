# Pickviz (`pickleball-vision-ai`) — Master Project Context

> Complete technical reference covering architecture, every implemented feature, performance optimizations (implemented and recommended), data schemas, API routes, CLI tools, and test coverage.

---

## 1. Project Identity & Core Philosophy

**Pickviz** (`pickleball-vision-ai`) is a full-stack computer vision, officiating/scoring, broadcast rendering, and biomechanical stroke coaching platform built for **USA Pickleball (USAP)** matches and training clips.

### Architectural Principle: Strict Layer Separation
1. **Zero-Rule Perception Core (`pbbase/pipeline.py`, `pbbase/tracking/`, `pbbase/court/`, `pbbase/models/`)**:
   Extracts pure spatial/kinematic telemetry (court homography, 3D camera pose, 4-player tracks, ball trajectory, ground bounces, 3D ballistic arcs, paddle contacts) with **zero scoring or referee rules** baked in.
2. **Offline Multi-Pass Rules & Officiating Engine (`pbbase/rules/`)**:
   Consumes saved telemetry + optional targeted video crops to segment rallies, classify faults, run physical verification, and generate USAP doubles/singles/rally score timelines.
3. **Human-in-the-Loop Broadcast Studio (`frontend/`)**:
   Provides interactive 4-corner court pinning, a unified Rally & Scoring Board for confirming/correcting calls, zero-YOLO scoreboard re-rendering, per-feature processing-time diagnostics, and automatic feedback-based classifier learning.
4. **AI Biomechanical Stroke Coach (`pbbase/coach/`, `run_coach.py`)**:
   Independent single-stroke phone-video analyzer (17-keypoint skeletal mechanics, body-scaled ratios, camera-angle honesty) plus live webcam/video joint tracking.

---

## 2. End-to-End Pipeline & Data Flow

```text
User Clip (.mp4 / .mov / .webm)
   │
   ▼
[Stage 0] Ingest & Pre-flight (pbbase/video_ingest.py, frontend/serve.py)
   ├─ WebM VFR inspection → CFR H.264 MP4 normalization (or 1 kHz timebase w/ freeze warning)
   ├─ Frame 0 extraction & suggested 4-corner court geometry + painted-line refinement
   └─ <100 ms framing check (camera steadiness via phaseCorrelate, corner bounds, resolution)
   │
   ▼
[Stage 1] Model Init & Court Calibration (pbbase/pipeline.py, pbbase/court/)
   ├─ Loads YOLO26 player & ball models (PyTorch auto CUDA/CPU, or OpenVINO CPU backend)
   └─ 20×44 ft USAP Homography + solvePnP 3D camera pose + painted-line alignment
   │
   ▼
[Stage 2] Pass 1 Perception & 3D Reconstruction (pbbase/pipeline.py)
   ├─ Broadcast scene-cut monitor & per-frame handheld camera stabilizer
   ├─ Player Detection (YOLO26) + Canonical P1–P4 Hungarian Tracker + Strided Pose (stride=3)
   ├─ Ball Detection (YOLO26) + Conditional Far/Net Tiling + ROI Patch Search + Stray Filter
   ├─ Kinematic Bounce Detection + Ghost/Coast Scrubbing + Bidirectional Track Continuity
   ├─ Zoomed Turn-Pose Enrichment + Savitzky-Golay Bounce Analysis + Bounce Replay Recovery
   ├─ Contact Timeline + 3D Ballistic Ray-Height Reconstruction + 3D Airborne Bounce Veto
   └─ Writes: output-JSON/<stem>_base_telemetry.json
   │
   ▼
[Stage 3] Multi-Pass Rally & Scoring Engine (pbbase/rules/)
   ├─ MatchScoreTracker + Telemetry Verification/Refinement (mesh stalls, etc.)
   ├─ 6-Pass MultiPassRallyAnalyzer (with bounded LRU ReplayFrameCache)
   ├─ Dead-Ball Watchdog, Serve Landing, Net/Baseline/Sideline/Lob/Double-Bounce Recovery
   ├─ USAP Score Timeline (Doubles / Singles / Rally) + Two-Bounce Sync + 12-State Lifecycle
   └─ Writes: output-JSON/<stem>_score_review.json (includes processing_timing)
   │
   ▼
[Stage 4] Broadcast Render & Run Indexing (pbbase/court/broadcast_fx.py, frontend/clip_score_review.py)
   ├─ Draws Broadcast Scoreboard HUD, Court-Space 2D Minimap, Ball Ribbon, Bounce Shockwaves
   ├─ Encodes web-playable H.264/yuv420p MP4 (+faststart, VFR timestamp preservation when needed)
   ├─ Symlinks artifacts into website-runs/<timestamp>__<label>__<id>/ (+ latest shortcuts)
   └─ Outputs: outputs/<stem>.mp4
   │
   ▼
[Interactive Review Loop] Clip Lab Unified Rally & Scoring Board
   ├─ Confirm / edit rallies, adjust starting score/serve, add/dismiss calls, adjust windows
   ├─ Live final-score preview (/api/score-review-preview)
   ├─ Re-renders broadcast video from saved telemetry WITHOUT re-running YOLO
   └─ Exports correction frames & feeds .score-feedback/ for CPU classifier learning
```

---

## 3. Complete Feature Inventory

### 3.1 Court Geometry, Camera Stability & Broadcast Graphics (`pbbase/court/`)
- **USAP Planar Homography & 3D Camera Pose** (`homography.py`): Maps 4 outer baseline corners (`P1` Far-Left `(0,0)`, `P2` Far-Right `(20,0)`, `P3` Near-Right `(20,44)`, `P4` Near-Left `(0,44)` ft) to pixels with sub-millimeter precision; solves 3D camera position via `cv2.solvePnP`; persists per-clip calibrations in `court_calibrations.json`.
- **Painted-Line Auto-Refinement & Opening Court Recovery** (`painted_lines.py`): Snaps initial corners to painted court lines (baselines, sidelines, kitchen lines, centerlines) and scans forward if Frame 0 is obscured.
- **Per-Frame Handheld Camera Stabilization** (`camera_stabilizer.py`): Tracks background court landmarks (masking out player boxes) to dynamically adapt homography on slight pans/shake.
- **Broadcast Scene-Cut Gating** (`scene_cut.py`): Detects replays, close-ups, and camera cuts; pauses/resets stateful trackers when the main court view disappears.
- **Broadcast Video Compositor & 2D Minimap** (`broadcast_fx.py`, `broadcast_minimap.py`, `minimap.py`):
  - Top broadcast scoreboard HUD (supports predicted `EST.` vs confirmed calls, `POINT!`, `SIDE-OUT!`, `2ND SERVER`, `REVIEW PENDING`, `No rally`, two-bounce indicator).
  - Court-space 2D orthographic minimap (`BroadcastMinimap`) with dead-ball idle suppression, parallax-free ball trail, bounce anchors, and adaptive portrait/landscape placement.
  - Speed-colored ball trajectory ribbon and animated ground-bounce shockwave rings (`IN` vs `OUT`).

### 3.2 Object Detection, Multi-Player & Micro-Ball Tracking (`pbbase/models/`, `pbbase/tracking/`)
- **Canonical 4-Player Tracking** (`player_tracker.py`): YOLO26 person detection (`yolo26n.pt` / `player_yolo26_best.pt`) with court-polygon gating (filters referees & spectators), Hungarian optimal assignment preventing partner ID swaps (`P1–P4`), ground-foot projection, and metric speed/distance calculation.
- **Lightweight Multi-Player Pose Cues** (`pose_state.py`): Runs `yolo26n-pose.pt` at `stride=3` for ankles, wrists, and `facing_net` orientation; runs frame-exact zoomed pose enrichment (`bounce_classifier.py`) around candidate ball turning points.
- **High-Resolution Micro-Ball Detection & Tracking** (`detector.py`, `ball_trajectory.py`):
  - Dedicated ball YOLO26 models (`ball_yolo26_tuned.pt` → `ball_yolo26_best.pt` → `ball_colab_dukcv.pt`) at `1312px` for HD/portrait clips and `640px` for SD clips.
  - Kinematic momentum gating, bounded parabolic coasting (`max_coast=3`), and coast-tail/orphan-ghost scrubbing (`_scrub_unconfirmed_coast_tails`, `_prune_ghost_ball_tracks`).
  - Adjacent-court stray ball filtering (`stray_ball_filter.py`).
- **Court-Calibrated Far/Net Tiling & Bidirectional Gap Search** (`tiled_gap_search.py`, `ball_continuity.py`):
  - Projects overlapping zoom tiles over far-left, far-right, and net corridors using homography.
  - Temporal median background subtraction cancels static white net tape, fences, and painted lines.
  - Bidirectional forward+backward ballistic corridor search recovers hidden bounce/net vertices and occluded track tails without writing unverified hallucinations.
- **Savitzky-Golay Bounce Detection, Contact Timeline & 3D Ballistics** (`bounce_detector.py`, `bounce_replay.py`, `contacts.py`, `ball_3d_tracker.py`, `physics_3d.py`):
  - Sub-frame parabolic bounce localization (`vertical_accel`, `speed_mph`, `is_ground_bounce`).
  - Targeted crop replay (`bounce_replay.py`) recovers missed ground bounces & far rebounds.
  - 3D ray-height trajectory reconstruction (`Ball3DReconstructor`) + post-3D sanity check (`verify_ground_contact_vs_airborne_3d`) demotes airborne paddle hits falsely flagged as ground bounces (`height >= 2.2 ft` near a player).

### 3.3 Multi-Pass Rally Segmentation, Rules & Scoring (`pbbase/rules/`)
- **6-Pass Offline Rally Analyzer** (`multipass_analyzer.py`):
  1. Reuse Pass-1 perception telemetry
  2. Uncertainty & candidate rally-window scan
  3. Targeted high-res ROI replay on uncertain regions (LRU cached frames)
  4. Forward/backward parabolic trajectory physics validation
  5. Multi-evidence arbitration (`decision_arbitrator.py`: trajectory, bounce, contact, geometry, continuation, player relaxation)
  6. Final rally timeline + 12-state lifecycle (`rally_state_machine.py`: live play, `DEAD_BALL`, `BALL_COLLECTION`, `WAITING_FOR_SERVE`, `SERVE_PREPARATION`, `NEXT_RALLY_PREPARATION`, etc.)
- **Specialized Fault & Ending Modules**:
  - **Out-of-Bounds & Line Margins**: `general_scoring.py`, `baseline_recovery.py`, `sideline_recovery.py`, `out_touch.py`, `terminal_flights.py`.
  - **Net Faults & Mesh Stalls**: `net_recovery.py`, `net_motion.py`, `net_dead_ball.py`, `mesh_stall.py`.
  - **Double Bounce & Passing Drives**: `double_bounce.py`, `drive_replay.py`, `contact_replay.py`, `volley_replay.py`, `shot_replay.py`, `exchange_replay.py`, `lob_recovery.py`, `near_pass.py`.
  - **Dead-Ball Watchdog & Last-Hit Resolver** (`dead_ball_watchdog.py`): Combines adaptive rally shot rhythm, image-space net-side confinement & energy decay, player disengagement cues (`player_state.py`), and look-ahead live-play veto to detect genuine dead-ball transitions and resolve terminal outcomes.
  - **Serve & Multi-Rally Splits**: `serve_landing.py`, `service_sequence.py`, `player_serve_scoring.py`, `rally_boundaries.py`, `rally_restart.py`, `anti_split.py`, `two_bounce.py`, `nvz_detector.py`, `match_consistency.py`.
- **USAP Score Formats & Timeline** (`score_timeline.py`, `scoring_fsm.py`, `match_tracker.py`):
  - Supports **Doubles (side-out)** (`serving-receiving-server#`), **Singles (side-out)**, and **Rally scoring**.
  - Handles provisional scoring when an earlier rally is unresolved (`REVIEW`), superseded linked endings (pending serve fault + later provisional ending grouped as one rally), and re-serve lets (`RALLY_REPLAY_LET`).
- **Continuous Human-Feedback Learning** (`feedback_store.py`, `clip_corrections.py`, `rally_feedback.py`, `train_rally_feedback.py`):
  - Saves reviewed labels in `.score-feedback/reviews/` and exports cropped correction frames to `datasets/clip_lab_corrections/`.
  - Automatically refits a gated CPU classifier for net faults and out landings once ≥5 distinct positive and ≥5 contrasting videos exist (enforcing 0 false positives and ≥75% recall on held-out videos, excluding byte-identical duplicates of the target clip).

### 3.4 AI Biomechanical Stroke Coach (`pbbase/coach/`, `run_coach.py`)
- **Single-Stroke Biomechanics** (6 strokes: `forehand`, `backhand`, `serve`, `volley`, `dink`, `overhead`; 3 views: `side`, `front45`, `back`; left/right hand):
  - `pose2d.py`: RTMPose via `rtmlib` (with seamless YOLO-Pose fallback) + **One-Euro filter** temporal smoothing (`min_cutoff=1.0`, `beta=0.007`, `max_gap_frames=2`).
  - `lift3d.py`: Optional MotionBERT 3D skeletal lifting (`weights/motionbert.pt`) with transparent 2D fallback.
  - `body_scale.py`: Computes ready-stance `L_ref` (shoulder-to-ankle scale over first 10 frames) + depth-variance stability check (`scale_change_tolerance=0.15`) so all spatial metrics are **unit-free body ratios** (zero fabricated mph/cm).
  - `hit_detection.py`: Detects impact frame from normalized hitting-wrist speed peak (`v_wrist / L_ref`) + post-impact recovery time.
  - `metrics.py`, `feedback.py`, `report.py`: Measures elbow angle, lead knee flexion, trunk separation, contact height ratio, stance width ratio, and hip shift against stroke-specific reference ranges in `config.yaml`, with explicit camera-angle reliability warnings (`view invariance`).
- **Live Camera & Tactical Position Lab** (`frontend/js/coach.mjs`, `pbbase/models/pose_coach.py`):
  - Real-time webcam or local clip frame-by-frame pose streaming (`/api/coach/pose`).
  - Match telemetry JSON uploader to audit a player's (`P1–P4`) Kitchen NVZ control (`≤10 ft` from net) vs deep baseline lingering (`>15 ft`).

### 3.5 Web Platform, Clip Lab & UI (`frontend/`)
- **Multi-View SaaS Shell** (`index.html`, `style.css`, `app.js`):
  - **Day Court (light)** & **Night Arena (dark)** theme system (auto-detected by local time of day + manual toggle).
  - **Home Page**: Hero showcase, live 60 FPS pickleball background canvas, Cinema Theater Mode, interactive 4-point Court Pinning Workbench (`court_pinning.js`), 2D court twin (`court_canvas.js`), player telemetry table, and live processing-time metrics synced to real telemetry.
  - **Clip Lab (`clip-lab.js`, `rally-calls.js`, `score-setup.js`)**:
    - **Step 01 — Upload / Library**: Drag-and-drop MP4/MOV/WebM (up to 100 MB) or reopen any saved clip review from `output-JSON/`.
    - **Step 02 — Court Setup & Opening Score**: Interactive P1–P4 corner dragging with live projected USAP lines (net, NVZ kitchen, centerlines), pre-flight framing/steadiness banner, required starting score & serving setup, and optional frame limit.
    - **Analysis Progress**: Live stage status, progress bar, queue position, and ticking elapsed timer (`Elapsed M:SS`).
    - **Step 03 — Broadcast Scoreboard & Results**:
      - H.264 broadcast video player with frame-accurate `−1 frame` / `+1 frame` stepping (VFR-aware via `frame_timestamps`).
      - 5-stat Broadcast Strip (`SCORE CALL`, `GROUND BOUNCES`, `FRAMES ANALYZED`, `BALL DETECTED`, `OUTPUT TIME`).
      - **Processing Time Breakdown Panel**: Total output time, clip-length/FPS/device context, completion timestamp, last re-render time, proportional segmented bar, and per-feature breakdown rows (`Ball detection & tracking`, `Player detection & tracking`, `Bounce & 3D trajectory`, `Rally scoring & rules`, `Broadcast video render`, `Court calibration`, `Model initialization`, `Video decode & track recovery`) with exact durations, `ms/f`, and `%` share.
      - **Unified Rally & Scoring Board**: Merges rally confirmation and scoring detail editing into one cohesive board — `START → FINAL` score strip, collapsible Starting Score & Serve editor, `+ Add rally` at current playhead, `Dismiss low-signal`, grouped linked serve+ending cards, 1-click `Confirm`, expandable evidence/notes/`Use suggestion`, deduplicated video replay & proof-frame chips (`Play rally`, `Replay ending`, `Serve`, `Net contact`, `Bounce 1/2`, `Next serve`), inline edit drawer (winner, reason, decision frame + `Use playhead`, rally start/end window, delete), and a batch Save Bar with live `/api/score-review-preview` final score.
      - Artifact downloads: broadcast MP4, telemetry JSON, score review JSON.
  - **Accounts & Subscriptions** (`serve.py`, `schema.sql`): PBKDF2-SHA256 auth + HMAC tokens, SQLAlchemy ORM (PostgreSQL primary, SQLite fallback at `frontend/pickleball_ai.db`), 3 subscription tiers (`Paddle Free`, `Paddle Pro`, `Paddle Premium`).

---

## 4. Performance & Engineering Optimizations (Implemented)

### Perception & ML Inference
1. **Auto-Device & Optional OpenVINO CPU Backend** (`pbbase/models/detector.py`):
   - `inference_device("auto")` selects `cuda:0` when PyTorch CUDA is available and fails explicitly if a requested GPU is unavailable (never silently falling back when explicitly requested).
   - Supports an `openvino` CPU detection backend via `_detector_predictor()` keyed on checkpoint `(mtime_ns, size)`.
2. **Resolution-Adaptive Ball Inference (`clip_lab_model_options`)** (`pbbase/pipeline.py`):
   - Uses long-edge sizing so portrait HD videos (`720×1280`, `1080×1920`) keep full `1312px` ball resolution while SD clips (`≤800px` long edge) automatically drop to `640px` (~4× faster inference).
3. **Conditional Far/Net Tiling & ROI Patch Search** (`pbbase/pipeline.py`, `pbbase/tracking/tiled_gap_search.py`):
   - Tiling only triggers on uncertain frames via `should_run_court_tiles()` and automatically skips tiles that cover `≥88%` of the frame (where tiling adds no zoom).
   - Predicted ROI patch search (`detect_patch`) only runs when the primary + tiled passes fail to produce a gated candidate near the ball's kinematic prediction.
4. **Strided Pose + Targeted Turn-Frame Enrichment** (`pbbase/tracking/pose_state.py`, `pbbase/tracking/bounce_classifier.py`):
   - Runs full-frame `yolo26n-pose.pt` only every **3rd frame** (`stride=3`) during Pass 1, then runs zoomed pose crops **only** on `±2` frame windows around Savitzky-Golay candidate turning points — preserving frame-exact impact keypoints at a fraction of the CPU cost.
5. **Bounded LRU Frame Cache for Multi-Pass Replay** (`pbbase/rules/multipass_analyzer.py`):
   - `ReplayFrameCache(max_frames=180)` prevents repeated `cv2.VideoCapture` seeks across Passes 2–5 when inspecting the same uncertain rally windows.
6. **Pre-Pass Memory & Resolution Guards in Stroke Coach** (`run_coach.py`):
   - Caps decode at `MAX_DECODE_FRAMES=900` and downscales frames above `MAX_FRAME_DIM=1280` on read; caches loaded `Pose2DExtractor` instances across requests (`_EXTRACTOR_CACHE`).

### Web Server, Storage & Review Workflow
7. **Zero-YOLO Scoreboard Re-Rendering** (`frontend/clip_score_review.py`):
   - Confirming/correcting rally winners, frames, windows, or starting scores **never re-runs YOLO or 3D perception** — it replays saved telemetry through `BroadcastAnimator` + FFmpeg H.264 in seconds.
8. **Byte-Exact Reviewed Clip Reuse** (`pbbase/review_reuse.py`):
   - Fast file-size pre-filter followed by streaming SHA-256 `file_digest` matches re-uploaded identical clips with the same starting score/serve, restoring completed artifacts in ~0.1s while copying per-upload files atomically.
9. **Atomic Staging & File Replacement** (`frontend/serve.py`, `frontend/clip_score_review.py`):
   - Writes videos, telemetry JSON, and score review JSON into same-directory `TemporaryDirectory` staging paths and swaps with `os.replace()` so partial files are never served or indexed.
10. **Smart WebM-to-MP4 Ingest Normalization** (`pbbase/video_ingest.py`):
    - Probes actual PTS timing on WebM uploads; smooth recordings are normalized to clean CFR (`24/25/30/50/60 fps`), while freeze-heavy screen recordings preserve true timing in a 1 kHz timebase (avoiding fake freeze plateaus and broken browser seeking).
11. **Multi-User FIFO Job Queue & Concurrency Guards** (`frontend/serve.py`):
    - Single FIFO worker (`MAX_QUEUED_JOBS=16`) serializes heavy pipeline/render jobs with isolated per-clip status polling (`PIPELINE_RESULTS`, bounded to 100 entries); `COACH_ANALYZE_SEMAPHORE(1)` prevents concurrent coach memory spikes.
12. **HTTP Byte-Range Video Streaming (`206 Partial Content`)** (`frontend/serve.py`):
    - Enables instant frame-accurate browser seeking and `requestVideoFrameCallback` rally replay without downloading full video files first.
13. **Fast Pre-Flight Framing Check (`<100 ms`)** (`frontend/serve.py`):
    - Samples 4 downscaled (`160px` wide) grayscale frames via `cv2.phaseCorrelate` before the user commits to a long analysis run.
14. **End-to-End Per-Feature Timing Instrumentation** (`pbbase/pipeline.py`, `frontend/serve.py`, `frontend/clip_score_review.py`):
    - Measures wall-clock duration of every stage (`model_init`, `court`, `players`, `ball`, `continuity`, `bounce_3d`, `scoring`, `render`, `last_rerender`) and persists `processing_timing` in `score_review.json` with automatic fallback reconstruction from `benchmark_summary` for legacy runs.

---

## 5. Measured Bottlenecks & Recommended Next Optimizations

### Real Observed CPU Profile (Example: 994 frames / 41.4s @ 24 fps, `1342×750`, CPU)
From `output-JSON/upload_9b99f40d514c9e4948e50f58_base_telemetry.json`:
| Feature / Stage | Total Time | Per-Frame Avg | Share |
|---|---:|---:|---:|
| **Ball detection & tracking** (incl. 898 tiled frames) | `466.58s` | `469.4 ms/f` | **61.3%** |
| **Player detection & tracking** (incl. stride-3 pose) | `221.56s` | `222.9 ms/f` | **29.1%** |
| **Video decode & track continuity recovery** | `39.18s` | — | **5.2%** |
| **Bounce & 3D trajectory reconstruction** | `33.23s` | — | **4.4%** |
| **Court calibration** | `0.07s` | `0.1 ms/f` | **0.0%** |
| **Total perception** | **`760.63s`** (`1.31 fps`) | — | **100%** |

### Highest-Impact Optimizations to Prioritize Next
1. **GPU Inference (`PICKVIZ_DEVICE=cuda`) or OpenVINO FP16/INT8 Export on CPU**:
   - Moving YOLO26 ball (`1312px`) and player (`1280px`) inference to CUDA cuts perception time by **10–25×** (~30–60s instead of ~760s).
   - On CPU-only deployments, wiring `backend="openvino"` into `clip_lab_model_options()` and exporting `ball_yolo26_tuned.pt` / `yolo26n.pt` to OpenVINO IR yields **2–4×** faster CPU inference.
2. **Cache `BasePerceptionPipeline` Model Instances Across Jobs in `serve.py`**:
   - Currently `run_pipeline_worker()` instantiates a fresh `BasePerceptionPipeline(...)` (reloading YOLO player, ball, and pose weights from disk) on every job. Caching loaded detector weights by `(weights_path, imgsz, device)` eliminates repeated `model_init_s` overhead and memory churn.
3. **Tighten Far/Net Tiling Trigger Rate (`should_run_court_tiles`)**:
   - In the 994-frame run above, tiling fired on **898 / 994 frames (90.3%)**, making ball detection 61% of total runtime. Skipping tiling when the full-frame pass already finds a high-confidence gated ball candidate (or during confirmed dead-ball intervals) can cut ball inference time by **40–60%**.
4. **Batch Far/Net Tiles in One YOLO Forward Pass**:
   - Running all 2–3 tiles in a single batched `model.predict([tile1, tile2, tile3])` call improves CPU/GPU utilization over sequential tile calls.
5. **Strided Player Detection (`stride=2`) with Kinematic Interpolation**:
   - Players move slowly (`~2–10 px/frame`) compared to the ball; running `PlayerDetector` every 2nd frame with Kalman/linear box prediction on odd frames (and full detection near net/serve transitions) can halve player inference (`~222 ms/f` → `~111 ms/f`) with negligible accuracy impact.
6. **Downscale Player Inference to `640` or `960` (vs `1280`)**:
   - Players are large targets compared to the 10px pickleball; testing `player_imgsz=960` or `640` on `evaluate_base.py` can significantly reduce the 29% player runtime share while preserving `P1–P4` lock.
7. **Parallelize Pass 1 Decode / Encode I/O**:
   - Pipelining `cv2.VideoCapture` frame decode in a small producer thread and piping raw BGR frames directly into `ffmpeg` stdin during broadcast rendering eliminates temporary `mp4v` disk writes and double-encoding overhead in `render_telemetry_video()`.

---

## 6. Repository Directory Map

```text
pickleball-vision-ai/
├── config.yaml                      # Master model, render, path, and Stroke Coach thresholds
├── court_calibrations.json          # Persisted per-clip 4-corner court calibrations
├── run_base.py                      # CLI runner for perception + scoring + broadcast render
├── run_coach.py                     # CLI & server orchestrator for Single-Stroke Coach
├── evaluate_base.py                 # Empirical perception accuracy benchmark suite
├── requirements.txt                 # Python dependencies
├── context.md                       # This full project context document
│
├── pbbase/                          # Core Python package
│   ├── pipeline.py                  # BasePerceptionPipeline + encode_h264 + timing
│   ├── video_ingest.py              # WebM VFR inspection & CFR MP4 normalization
│   ├── review_reuse.py              # SHA-256 identical-clip reviewed output reuse
│   ├── feedback_store.py            # .score-feedback/ store & auto-training bridge
│   ├── clip_corrections.py          # Correction frame exporter for dataset mining
│   ├── independent_eval.py          # Independent evaluation helpers
│   ├── court/                       # Homography, painted lines, stabilizer, scene cut, minimap, broadcast_fx
│   ├── models/                      # YOLO26 player/ball wrappers, pose_coach, training/mining
│   ├── tracking/                    # Player tracker, ball tracker, tiling, bounces, contacts, 3D physics
│   ├── rules/                       # 6-pass analyzer, dead-ball watchdog, fault recoveries, USAP scoring FSM
│   ├── coach/                       # RTMPose/One-Euro, MotionBERT 3D, body scale, hit detection, feedback
│   ├── data/                        # Schema & dataset builders
│   └── tests/                       # 81 pytest unit & regression test modules
│
├── frontend/                        # Zero-build web server & UI
│   ├── serve.py                     # HTTP server (port 3000), FIFO queue, SQLAlchemy auth/subs, APIs
│   ├── clip_score_review.py         # Review loading, prediction, zero-YOLO re-render, timing builder
│   ├── website_runs.py              # Symlinked upload run indexer (website-runs/)
│   ├── index.html                   # Single-shell multi-view UI (Home, Clip Lab, AI Coach, Plans, Auth)
│   ├── css/style.css                # Day Court & Night Arena design system
│   ├── js/
│   │   ├── app.js                   # Routing, theme, Home telemetry, auth & subscriptions
│   │   ├── clip-lab.js              # Clip Lab upload, pinning, progress clock, timing breakdown, API wiring
│   │   ├── rally-calls.js           # Unified Rally & Scoring Board (confirm, edit, replay, preview, batch save)
│   │   ├── score-setup.js           # Shared required opening score & serve validator
│   │   ├── court_pinning.js         # Home page 4-point calibration workbench
│   │   ├── court_canvas.js          # 2D court twin & animated pickleball canvases
│   │   ├── coach.mjs                # AI Stroke Coach UI + live webcam/position lab
│   │   └── mock_data.js             # Demo rally metadata for Home showcase
│   ├── schema.sql                   # PostgreSQL / SQLAlchemy schema reference
│   └── pickleball_ai.db             # Local SQLite fallback database
│
├── weights/                         # YOLO26 player, pose, and tuned ball checkpoints
├── scripts/                         # Benchmarking, evaluation, labeling UI, and audit CLIs
├── clips/                           # Source & uploaded videos
├── outputs/                         # Rendered H.264 broadcast & coach preview MP4s
├── output-JSON/                     # *_base_telemetry.json & *_score_review.json artifacts
├── website-runs/                    # Timestamped symlinked run folders (+ latest / latest-completed)
├── datasets/                        # Training, hard-frame mined, step4/6, and clip_lab_corrections
├── reports/                         # Validation logs, accuracy reports, CPU benchmarks
└── .score-feedback/                 # Saved manual review labels for feedback classifier training
```

---

## 7. Server API & Key Artifact Schemas

### REST API Endpoints (`frontend/serve.py`, default `http://localhost:3000`)
| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/clips` | List clips in `clips/` with metadata & calibration status |
| `POST` | `/api/clips/upload` | Stage MP4/MOV/WebM upload (auto-converts WebM, indexes in `website-runs/`) |
| `GET` | `/api/frame0?clip=...` | Extract/serve cached JPEG of Frame 0 for corner pinning |
| `GET` / `POST` | `/api/court-calibration` | Fetch suggested/saved corners + pre-flight check, or save human-pinned corners |
| `POST` | `/api/run-pipeline` | Validate opening score & enqueue full 4-stage perception/scoring/render job |
| `GET` | `/api/pipeline-status?clip=...` | Poll per-clip progress, queue position, and completed result payload |
| `GET` | `/api/score-review` | List saved clip reviews (no query) or load a specific clip's review & timing |
| `POST` | `/api/score-review-preview` | Fast dry-run of edited opening state & rally events → live final score call |
| `POST` | `/api/score-review` | Persist confirmed/edited rallies & enqueue zero-YOLO broadcast re-render |
| `GET` | `/api/coach/sample` | Load pre-analyzed sample forehand biomechanics report & video |
| `POST` | `/api/coach/analyze` | Upload and analyze a single-stroke clip (RTMPose/YOLO-Pose + 1€ + metrics) |
| `POST` | `/api/coach/analyze-sample` | Re-analyze sample forehand under custom stroke/view/hand settings |
| `POST` | `/api/coach/pose` | Single-frame live pose inference for webcam/video joint tracker |
| `POST` | `/api/auth/signup`, `/api/auth/login`, `GET /api/auth/me` | User authentication & session lookup |
| `POST` | `/api/subscriptions/select`, `GET /api/db-status` | Subscription tier switching & DB status |

### Key Output Schemas
- **`output-JSON/<stem>_base_telemetry.json`**:
  `schema_version`, `timestamp`, `total_frames_processed`, `fps`, `effective_fps`, `variable_frame_rate`, `resolution`, `elapsed_s`, `processing_fps`, `inference_device`, `court` (`corners_px`, `reprojection_rmse_ft`, `pose_calibrated`, `camera_pos_ft`, `paint_alignment`), `benchmark_summary` (`ball_detection_rate_pct`, `stage_latencies_ms`, `stage_totals_s`, `ball_3d_reconstruction_ms`, `tiled_frames_run`, `continuity_recovered_frames`), `bounces[]`, `contact_timeline[]`, `telemetry_stream[]`.
- **`output-JSON/<stem>_score_review.json`**:
  `video_path`, `score_format`, `starting_score`, `starting_serving_team`, `starting_server_number`, `score_source`, `score_review_version` (`2`), `events[]`, `suggested_outcomes[]`, `rally_contacts[]`, `rally_state_transitions[]`, `multipass_diagnostics`, `inference_device`, `processing_timing` (`total_s`, `completed_at`, `clip_duration_s`, `processing_fps`, `stages`, `ms_per_frame`, `last_rerender_s`, `last_rerender_at`).

---

## 8. Common Commands

```bash
# Start Pickviz Web Server (http://localhost:3000)
python3 frontend/serve.py

# Run perception + automatic scoring on a clip via CLI
python3 run_base.py --clip clips/match1.mp4 --out-dir score_ouptut

# Run with explicit starting score & serve (Team A near, Team B far)
python3 run_base.py --clip clips/clip1.mp4 --rally-score 0 0 --serving-team B --server-number 2 --score-format doubles

# Run Single-Stroke Biomechanical Coach via CLI
python3 run_coach.py --clip clips/forehand1.mp4 --stroke forehand --view side --hand right

# Inspect a specific fault frame without modifying saved outputs
python3 scripts/check_fault_frame.py clip1.mp4 247

# Run core Clip Lab, scoring, queue, and perception tests
python3 -m pytest -q pbbase/tests/test_clip_score_override.py pbbase/tests/test_generalization_regressions.py pbbase/tests/test_clip_lab_queue_and_preflight.py pbbase/tests/test_required_score_setup.py pbbase/tests/test_scoreboard_review.py pbbase/tests/test_base.py

# Run full test suite (81 test files)
python3 -m pytest -q pbbase/tests/
```

---

## 9. Current Working Tree Notes

- **Active branch**: `main` (head commit `367e3b6`).
- **Recently added / in-progress capabilities**:
  - Per-feature processing-time instrumentation across `pipeline.py`, `serve.py`, `clip_score_review.py`, and the Clip Lab + Home frontend panels.
  - Unified **Rally & Scoring Board** (`rally-calls.js`, `clip-lab.js`, `index.html`, `style.css`) merging "Check each rally" and "Edit scoring details".
  - `pbbase/rules/dead_ball_watchdog.py` (dead-ball stall detection & last-hit best-guess resolver) and `pbbase/court/broadcast_minimap.py` (refactored court-space broadcast minimap).
- **Known test note**: `pbbase/tests/test_week3.py::TestWeek3MinimapAndBounce::test_broadcast_minimap_green_ball_bounce_anchor_and_clipping` currently expects `MINIMAP_BALL_GREEN` exported from `pbbase/court/broadcast_fx.py` (after the minimap refactor into `broadcast_minimap.py`).
