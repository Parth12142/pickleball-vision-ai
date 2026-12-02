# Pickleball Vision AI — Knowledge Transfer (KT) Document

> **Living Document**: Update the [Changelog & Recent Updates](#10-changelog--recent-updates) section and affected feature tables whenever new features, rules, models, or pipeline changes are added.

---

## 1. Project Overview

`pickleball-vision-ai` is an end-to-end computer vision and sports analytics system for pickleball. It has two main workflows:
1. **Match Broadcast & Scoring Pipeline** ([run_base.py](file:///home/pce118/Desktop/pickleball-vision-ai/run_base.py), [frontend/serve.py](file:///home/pce118/Desktop/pickleball-vision-ai/frontend/serve.py)):
   - Tracks 4 players (`P1–P4`), 3D ball trajectory, and ground bounces on a calibrated 20×44 ft USAP court.
   - Evaluates rally outcomes (out-of-bounds, net faults, double-bounces, unreturned winners) and updates a live USAP scoreboard (`doubles`, `singles`, or `rally`).
   - Renders a broadcast MP4 with court wireframe, player foot rings, neon ball ribbon, 6-zone bounce ripples, bottom-left 2D minimap, and bottom-right scoreboard overlay.
2. **AI Stroke Coach Pipeline** ([run_coach.py](file:///home/pce118/Desktop/pickleball-vision-ai/run_coach.py), `pbbase/coach/`):
   - Analyzes single-player stroke clips (forehand, backhand, serve, volley, dink, overhead) using 2D/3D pose estimation (`motionbert.pt`, One-Euro smoothing) and biomechanical thresholds configured in [config.yaml](file:///home/pce118/Desktop/pickleball-vision-ai/config.yaml).

---

## 2. High-Level 4-Stage Match Pipeline

```text
Input Video (.mp4/.webm/.mov)
   │
   ▼
[Stage 1] Model & Court Init (run_base.py / frontend/serve.py)
   │  • Loads YOLO player & ball weights
   │  • Loads or auto-calibrates 4-point USAP 20×44 ft homography
   ▼
[Stage 2] Pass-1 Perception (pbbase/pipeline.py: BasePerceptionPipeline)
   │  • Tracks P1–P4 players, ball trajectory + 3-frame ballistic coasting
   │  • Pass-1 5-pt bounce detection -> ghost pruning -> Savitzky-Golay bounce refinement -> 3D reconstruction
   │  • Writes output-JSON/<stem>_base_telemetry.json
   ▼
[Stage 3] Rules, Self-Check & Score Timeline (pbbase/rules/)
   │  • verify_and_refine_telemetry() removes outlier detections / false bounces
   │  • MatchScoreTracker.analyze_clip_telemetry() + infer_rally_outcomes()
   │  • apply_score_timeline() computes per-frame scoreboard state
   │  • Writes output-JSON/<stem>_score_review.json
   ▼
[Stage 4] Broadcast Render (pbbase/court/broadcast_fx.py: BroadcastAnimator)
   │  • Renders court wireframe, player rings, ball trail, bounce FX, 2D minimap, HUD & scoreboard
   │  • Encodes H.264 MP4 -> outputs/<stem>.mp4
```

---

## 3. Feature-to-Module & Technology Map

| Feature | What It Does | Implementation & Key Files |
| :--- | :--- | :--- |
| **Court Calibration & Homography** | Maps 2D camera pixels `(u, v)` to USAP court feet `(X in [0,20], Y in [0,44])`, net at `Y=22.0`, Kitchen/NVZ at `Y in [15,29]`. | [homography.py](file:///home/pce118/Desktop/pickleball-vision-ai/pbbase/court/homography.py) (`CourtCalibrator`, `CourtGeometry`), [court_calibrations.json](file:///home/pce118/Desktop/pickleball-vision-ai/court_calibrations.json) |
| **Player Detection & Slot Tracking** | Detects up to 4 on-court players, filters spectators, assigns `P1/P2` (Team A Near, `Y >= 22`) and `P3/P4` (Team B Far, `Y < 22`). | [player_tracker.py](file:///home/pce118/Desktop/pickleball-vision-ai/pbbase/tracking/player_tracker.py), weights: `weights/player_yolo26_best.pt` (fallback `weights/yolo26n.pt`) |
| **Ball Tracking & 3D Flight** | Tracks pickleball with optional far-court multi-scale zoom, 3-frame ballistic coasting, ghost-track pruning, and 3D height/ground-shadow estimation. | [ball_trajectory.py](file:///home/pce118/Desktop/pickleball-vision-ai/pbbase/tracking/ball_trajectory.py), [ball_3d_tracker.py](file:///home/pce118/Desktop/pickleball-vision-ai/pbbase/tracking/ball_3d_tracker.py), weights: `weights/ball_yolo26_tuned.pt` |
| **Bounce Detection & Refinement** | Pass-1 5-point parabolic nadir detector + post-stream Savitzky-Golay second-derivative peak snapping, volley filtering, and piecewise arc smoothing. | [bounce_detector.py](file:///home/pce118/Desktop/pickleball-vision-ai/pbbase/tracking/bounce_detector.py) (`BallBounceDetector`, `SavitzkyGolayBounceAnalyzer`) — see [BOUNCE_TRACKING.md](file:///home/pce118/Desktop/pickleball-vision-ai/docs/BOUNCE_TRACKING.md) |
| **2D Orthographic Minimap** | Renders top-down 20×44 ft court in bottom-left corner with smoothed ball trail, player dots, and green/red bounce ripples. | [minimap.py](file:///home/pce118/Desktop/pickleball-vision-ai/pbbase/court/minimap.py) (`CourtMinimap`) — see [MINIMAP_SYSTEM.md](file:///home/pce118/Desktop/pickleball-vision-ai/docs/MINIMAP_SYSTEM.md) |
| **Rally Outcome Inference** | Keeps short observation gaps inside rally windows. Scores terminal candidates backed by observed evidence and flags gaps that may conceal a contact or landing. | [general_scoring.py](../pbbase/rules/general_scoring.py), [match_tracker.py](../pbbase/rules/match_tracker.py), [SCOREBOARD_SYSTEM.md](SCOREBOARD_SYSTEM.md) |
| **USAP Scoring & Timeline** | Advances doubles, singles, or rally scoring. An unresolved event or unknown opening state displays SCORE REVIEW and suspends automatic changes to points and service. | [score_timeline.py](../pbbase/rules/score_timeline.py), [scoring_fsm.py](../pbbase/rules/scoring_fsm.py) |
| **Verified Scoring Evaluation** | Compares rally windows, outcome, end-frame timing, and final score on verified ground-truth clips. Prints leave-one-clip-out results. | [eval_scoring.py](../scripts/eval_scoring.py), [baseline report](../reports/SCORING_BASELINE.md) |
| **Two-Bounce & Kitchen (NVZ)** | Tracks Rule 4 (Two-Bounce pips) and Rule 9 (7-ft NVZ occupancy). Informational on general clips (`enable_nvz_faults=False`). | [two_bounce.py](file:///home/pce118/Desktop/pickleball-vision-ai/pbbase/rules/two_bounce.py), [nvz_detector.py](file:///home/pce118/Desktop/pickleball-vision-ai/pbbase/rules/nvz_detector.py) |
| **Broadcast Video Overlay** | Draws court wireframe, foot rings, neon ball trail, 6-zone bounce FX, telemetry HUD, and bottom-right scoreboard. | [broadcast_fx.py](file:///home/pce118/Desktop/pickleball-vision-ai/pbbase/court/broadcast_fx.py) (`BroadcastAnimator`), [render_broadcast_animation.py](file:///home/pce118/Desktop/pickleball-vision-ai/scripts/render_broadcast_animation.py) |
| **Clip Lab Web UI & API** | Upload clips, pin/adjust 4 court corners on frame 0, set starting score/format, poll pipeline progress, review or correct rally outcomes, and re-render scores from saved telemetry. | [frontend/serve.py](file:///home/pce118/Desktop/pickleball-vision-ai/frontend/serve.py), [frontend/index.html](file:///home/pce118/Desktop/pickleball-vision-ai/frontend/index.html), [frontend/js/clip-lab.js](file:///home/pce118/Desktop/pickleball-vision-ai/frontend/js/clip-lab.js) |
| **AI Stroke Coach** | Single-player stroke biomechanics analysis with One-Euro smoothing and 3D pose lifting (`motionbert.pt`). | [run_coach.py](file:///home/pce118/Desktop/pickleball-vision-ai/run_coach.py), `pbbase/coach/` |

---

## 4. Court & Scoring Conventions (Quick Reference)

- **Court Dimensions**: `20.0 ft` wide (`X in [0, 20]`) × `44.0 ft` long (`Y in [0, 44]`).
- **Net**: `Y = 22.0 ft`.
- **Team A (Near court)**: `Y >= 22.0 ft` (`P1`, `P2`).
- **Team B (Far court)**: `Y < 22.0 ft` (`P3`, `P4`).
- **Kitchen / NVZ**: `Y in [15.0, 29.0] ft`.
- **Score Call Format**:
  - `doubles`: `<serving_score>-<receiving_score>-<server_number>` (e.g., `0-0-2`, `1-0-2`, `0-0-1`).
  - `singles` / `rally`: `<serving_score>-<receiving_score>` (e.g., `0-0`, `1-0`).

---

## 5. Models, Datasets & Training (What We Trained & Why)

### 5.1 Datasets & Leakage-Free Curation ([build_datasets.py](file:///home/pce118/Desktop/pickleball-vision-ai/pbbase/data/build_datasets.py))
- **Sources**:
  - `v13` (`pickleball.v13-bickleball_player`): `player` and `ball` labels (`512×512`).
  - `v1i` (`Pickleball bal detection v1i`): broadcast ball-only frames (remapped to single class `ball`; `objects` dropped).
  - `liberin` (`liberin-technologies/pickleball-vision/9` via [download_liberin_dataset.py](file:///home/pce118/Desktop/pickleball-vision-ai/scripts/download_liberin_dataset.py)): additional `ball` training data.
- **Leakage Control**:
  - Roboflow augmentation copies (`.rf.` stem), same-video `v1i` frames (`_mp4-` prefix), and near-duplicates via **64-bit perceptual dHash** (`Hamming <= 4`) are grouped together using union-find.
  - Groups are split deterministically **80 / 10 / 10** (`train / val / test`), keeping only **one copy per source** in `val` and `test` so evaluation metrics are never inflated by augmented duplicates.

### 5.2 Trained Models & How They Were Trained
1. **Ball Detector (`weights/ball_yolo26_tuned.pt`, `weights/ball_yolo26_best.pt`, `weights/ball_colab_dukcv.pt`)**:
   - **Base Architecture**: `yolo26n.pt` (YOLO26 Nano, NMS-Free End-to-End), single class `0 = ball`.
   - **How Trained**: Trained on Google Colab NVIDIA A100 ([train_ball_sweep_colab_a100.ipynb](file:///home/pce118/Desktop/pickleball-vision-ai/notebooks/train_ball_sweep_colab_a100.ipynb)) at **`imgsz=1312`**, `epochs=25`, `batch=16`, using a **3-trial AdamW hyperparameter sweep** (Baseline `lr0=0.001, weight_decay=0.0005, scale=0.5`, High-Recall Small Ball `lr0=0.0005, weight_decay=0.001, scale=0.7, hsv_s=0.8`, and Motion Blur/Rotation `lr0=0.0015, weight_decay=0.0003, scale=0.6, degrees=15.0`).
2. **Player Detector (`weights/player_yolo26_best.pt`, fallback `weights/yolo26n.pt`)**:
   - **Base Architecture**: `yolo26n.pt`, single class `0 = player`.
   - **How Trained**: Trained on Colab A100 ([train_players_colab_a100.ipynb](file:///home/pce118/Desktop/pickleball-vision-ai/notebooks/train_players_colab_a100.ipynb)) on `5,398` isolated player images (`4,988 train / 217 val / 193 test`) at `imgsz=640`, `epochs=40`, `patience=10`, `batch=64`, `AdamW (lr0=0.001, weight_decay=0.0005)`.
3. **AI Coach Pose Models (`weights/yolo26n-pose.pt` + `weights/motionbert.pt`)**:
   - Used in [run_coach.py](file:///home/pce118/Desktop/pickleball-vision-ai/run_coach.py) for 2D keypoint extraction, One-Euro temporal smoothing (`min_cutoff=1.0`, `beta=0.007`), and 3D skeleton lifting.

---

## 6. Architectural Decisions: Why This & Why Not Alternatives

| Decision | Why We Chose It | Why Not the Alternative |
| :--- | :--- | :--- |
| **Two separate detectors** (Ball @ `1312px` + Player @ `640px`) | A pickleball in 720p/1080p broadcast video is only ~8–15 px wide; high-res `1312` (or `640` on narrow clips) preserves far-court recall while keeping players fast at `640`. | A single joint `640px` model misses small/fast far-court balls; running both at `1312px` wastes inference time. |
| **YOLO26n (NMS-Free End-to-End)** | Fast single-stage inference without NMS threshold sensitivity or duplicate-box overhead. | Heavier two-stage or large backbones (`x`/`l`) are much slower on CPU/edge hardware without helping tiny-ball localization enough to justify the cost. |
| **4-Point Planar Homography** (`CourtCalibrator`) | Gives exact metric USAP coordinates (`20×44 ft`) with near-zero reprojection RMSE and lets Clip Lab users pin/correct 4 corners on frame 0. | Pure deep court-line segmentation can jitter frame-to-frame and fail when players or scorebugs occlude court lines. |
| **Physics / Savitzky-Golay Bounce Detection** | Sub-frame parabolic nadir + `d²y/dt²` peak snapping + player-box volley filtering needs zero bounce-specific neural training data and is deterministic/explainable. | End-to-end video action classifiers for bounces are opaque, hard to debug across frame rates (23–60 fps), and require large frame-accurate bounce datasets. |
| **Rule-Based Multi-Rally Scoring Engine** | Deterministic USAP `doubles`/`singles`/`rally` state machine + `score_review.json` audit trail lets users trust and inspect every point/side-out decision. | End-to-end VLM/video score prediction cannot guarantee USAP server-number/side-out rules or provide frame-exact explanations. |
| **Ball-only + OOB/Net/Double-Bounce focus on general clips** | `enable_nvz_faults=False` in `run_base.py` and `serve.py` avoids false kitchen foot-faults from 2D foot-box projection noise; `_infer_flight_oob_winner()` catches balls flying out without bouncing. | Enabling strict NVZ foot-faults on uncalibrated/monocular 2D boxes causes false side-outs when players merely stand near the kitchen line. |

---

## 7. How We Built & Tuned General Clip Scoring

Originally, general clips often left the scoreboard stuck on `SCORE REVIEW | ?-?` or returned no outcome because:
1. Clip Lab left starting score blank (`rally_score = None`), which locked `score_unverified = True`.
2. `MatchScoreTracker` only inspected a single terminal bounce at the end of the entire clip and missed balls that flew out of bounds without bouncing in-bounds or stalled near the net at clip end.
3. Multi-rally clips were capped at 1 automatic event.

To make general clips work reliably:
- **Multi-rally windowing**: `infer_rally_outcomes()` splits `telemetry_stream` on ball-absence gaps (`>= 0.65s`) and applies a `>= 1.0s` cooldown between rallies.
- **Flight OOB without bounce**: `_infer_flight_oob_winner()` detects shots crossing the net that exit court bounds (`>= 1.5 ft` outside with outward motion) without bouncing in-bounds on the receiving side.
- **General clip defaults**: `run_base.py` and `frontend/serve.py` pass `enable_nvz_faults=False`, feed all inferred events to `apply_score_timeline()`, and default to `[0, 0]` (`0-0-2`) when no starting score is given.

---

## 8. Running & Testing

- **Run full 4-stage pipeline (CLI)**:
  ```bash
  python3 run_base.py --clip clips/match2.mp4 --rally-score 0 0 --serving-team A --server-number 2 --score-format doubles
  ```
- **Re-render video from existing telemetry JSON (no YOLO re-run)**:
  ```bash
  python3 scripts/render_broadcast_animation.py --telemetry output-JSON/match2_base_telemetry.json --video clips/match2.mp4 --out outputs/match2.mp4
  ```
- **Run Web UI (Clip Lab)**:
  ```bash
  python3 frontend/serve.py
  ```
- **Run Unit Tests**:
  ```bash
  python3 -m pytest pbbase/tests/ -q
  ```

---

## 9. Deep-Dive Documentation

- [BOUNCE_TRACKING.md](file:///home/pce118/Desktop/pickleball-vision-ai/docs/BOUNCE_TRACKING.md) — 5-point parabolic & Savitzky-Golay bounce tracking.
- [MINIMAP_SYSTEM.md](file:///home/pce118/Desktop/pickleball-vision-ai/docs/MINIMAP_SYSTEM.md) — 2D orthographic court minimap rendering & smoothing.
- [SCOREBOARD_SYSTEM.md](file:///home/pce118/Desktop/pickleball-vision-ai/docs/SCOREBOARD_SYSTEM.md) — Multi-rally outcome inference, USAP scoring formats, and HUD overlay.

---

## 10. Changelog & Recent Updates

- **2026-12-02 — Score review override and ball-gap audit**
  - Clip Lab loads saved score reviews and allows adding, editing, and deleting rally outcomes. Changes re-render the broadcast from saved telemetry and keep the existing score review fields.
  - Audited four gaps near verified rally endings with raw detector overlays and compared threshold, crop, and short-horizon prediction recovery on visually confirmed ball frames. See the [ball-gap audit](../reports/BALL_GAP_AUDIT.md).

- **2026-12-02 — Verified general-clip scoring and review**
  - Added the verified-clip evaluator and recorded the baseline. Split F1 increased from 23.1% to 58.8% and incorrect emitted calls fell from five to zero. Outcome and final-score matches stayed at 2/9 and 1/5.
  - Added an evidence gate for automatic scoring, motion-supported rally windows, net recoil timing, and ball-loss review with frame spans. General clips retain `enable_nvz_faults=False`.
  - The serve-fault case at frame 25 and the HD out at frame 1414 still need additional evidence. See the [verified results and remaining failures](../reports/SCORING_BASELINE.md).

- **2026-12-01 — Multi-Rally & General Clip Scoreboard Update**:
  - Added `infer_rally_outcomes()`, `_segment_rally_windows()`, and `_infer_flight_oob_winner()` in [match_tracker.py](file:///home/pce118/Desktop/pickleball-vision-ai/pbbase/rules/match_tracker.py).
  - Added `enable_nvz_faults` flag (`False` in [run_base.py](file:///home/pce118/Desktop/pickleball-vision-ai/run_base.py) and [frontend/serve.py](file:///home/pce118/Desktop/pickleball-vision-ai/frontend/serve.py)) and multi-event timeline updates.
  - Defaulted Clip Lab starting score to `0-0` ([index.html](file:///home/pce118/Desktop/pickleball-vision-ai/frontend/index.html), [clip-lab.js](file:///home/pce118/Desktop/pickleball-vision-ai/frontend/js/clip-lab.js)).
  - Added [test_general_clip_scoring.py](file:///home/pce118/Desktop/pickleball-vision-ai/pbbase/tests/test_general_clip_scoring.py) (`136 passed, 2 skipped, 9 subtests passed`).
  - Verified full 4-stage pipeline on `clips/match2.mp4` (`0-0-2 -> 0-0-1`, `OUT_OF_BOUNDS` at f.276) and `clips/match_mlp.mp4` (`0-0-2 -> 0-0-1`, `NET_FAULT` at f.251).
