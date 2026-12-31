# Pickleball Vision AI (PickleViz) — Presentation & Demo Guide

- **Audience:** Mixed (stakeholders, product/design, ML & backend engineers)
- **Guide used for this presentation:** [project context](../../PROJECT_CONTEXT.md) (revision `fe7e354`, December 4, 2026)

---

## Pre-Presentation Checklist

1. Start the local web server so the homepage showcase, Clip Lab, and Stroke Lab are ready at `http://localhost:3000`:
   ```bash
   cd /home/pce118/Desktop/pickleball-vision-ai
   python frontend/serve.py
   ```
2. Open two browser tabs:
   - Tab 1: `http://localhost:3000` (Homepage Showcase + Clip Lab)
   - Tab 2: Pre-loaded verified output videos in [`output_perfect/`](../../../output_perfect/) (safe backup if live processing is slow):
     - `upload_bfa057dc7829017b255d78d3_net_fault_fixed.mp4` (latest net-fault fix)
     - `upload_79f7579517abd582583c1397.mp4`
     - `upload_03783d2afe03d9a648d03bd7.mp4`
3. Have a terminal ready at `/home/pce118/Desktop/pickleball-vision-ai` for the optional test/benchmark commands at the end.

---

## Presentation Agenda

1. **Opening & Big Picture** *(Everyone)*
2. **Live Product Demo & Visual Showcase** *(Everyone)*
3. **Project Evolution & Architecture Decisions** *(Everyone + Tech)*
4. **Data Engineering & Model Training** *(ML / Data / Tech)*
5. **Perception, Geometry & Scoring Engine** *(Engineering / Tech)*
6. **Real-World Bugs Solved & Honest Validation** *(Everyone)*
7. **Web App, Experimental R&D & Next Steps** *(Everyone)*
8. **Q&A + Cheat Sheet** *(Everyone)*

---

## Part 1: Opening & Big Picture

### Slide 1 — Title & Mission
- **Project:** PickleViz / Pickleball Vision AI
- **One-sentence pitch:** *Turn a single stationary behind-the-baseline pickleball video into tracked player/ball telemetry, a 2D court minimap, bounce detection, an audited scoreboard, and coaching insights.*
- **Key constraint (by design):** One stationary rear-baseline camera. No multi-camera rig, no wearable sensors, and no dependency on TV broadcast score graphics.

### Slide 2 — Input → Output (Plain English)
- **Inputs:** Raw match/rally video (MP4/WebM) + 4 court corner pins + optional opening score if the clip starts mid-game.
- **Outputs:**
  1. **Annotated H.264 Video** at the exact original playback speed, with player IDs (`P1`–`P4`), ball trail, bounces, and a **2D minimap**.
  2. **Per-frame Telemetry JSON** (positions, speeds, heights, bounce flags).
  3. **Score Audit JSON** (every score change, server #1/#2, reason, and whether it was automatic or flagged for human review).

> **Speaker Note:** Emphasize that *anything* uncertain is flagged for review rather than guessed silently. This is a core product principle.

---

## Part 2: Live Product Demo & Visual Showcase

*Show the working product before diving into code or math so everyone understands what we built.*

### Demo Step 1 — Homepage Broadcast Showcase (`http://localhost:3000`)
- Switch between the two featured tournament rallies on the homepage:
  - **Rally 1 · PPA Pro** (`upload_4080cb970764ace81f9c7810.mp4`)
  - **Rally 2 · Daytona Open** (`upload_c87c649ab83fc339d52839f4.mp4`)
- Point out:
  - Stable `P1`–`P4` player boxes and foot points.
  - Ball trajectory trail + bounce markers (`BOUNCE (OUT)`).
  - Synchronized **2D court minimap** showing where players and the ball are in real court coordinates (`20 × 44 ft`).
  - Scoreboard updating on confirmed events (`0-0-2` → `0-0-1` side-out).

### Demo Step 2 — Additional Verified Outputs & Clip Lab Workflow
- Play [`output_perfect/upload_bfa057dc7829017b255d78d3_net_fault_fixed.mp4`](../../../output_perfect/upload_bfa057dc7829017b255d78d3_net_fault_fixed.mp4) to show the latest net-fault recovery fix.
- In **Clip Lab**, show:
  - Uploading a clip, checking/adjusting the 4 court corners, and setting the starting score if the clip starts mid-game.
  - Opening a saved review JSON to inspect rally boundaries, why uncertain endings are flagged for review, and how a user can edit an outcome and **re-render the video from saved telemetry** without re-running the AI models.

### Demo Step 3 — Coaching Features
- Briefly show:
  - **Court-Position Coach:** Reads telemetry JSON to summarize `P1`–`P4` positioning.
  - **Live Pose Coach:** Browser frames → local server → 17 COCO keypoints (`yolo26n-pose.pt`) + 2D joint angles.
  - **Stroke Lab:** Single-player clip → wrist-speed contact detection + knee, elbow, trunk, and stance metrics.

---

## Part 3: Project Evolution & Architecture Decisions

### Slide 3 — How the Project Evolved (Oct → Dec 4, 2026)
1. **Oct 2026 Prototype (`archive/legacy_v0/`):** OpenCV + YOLO11n + ByteTrack + polygon spectator filter. Proved player tracking worked on short clips.
2. **Week 1 (Nov 2–4):** Built the **rules-free `pbbase` perception layer**, standardized datasets, metric court coordinates, and YOLO26 training scripts.
3. **Week 2 (Nov 4–6):** High-res (`1312p`) ball inference, far-court crops, short-gap parabolic interpolation, Hungarian player tracker (`P1`–`P4`), interactive 4-corner pinning, JSON schema.
4. **Week 3 (Nov 16):** 2D minimap, `solvePnP` 3D ball-height estimation, Savitzky-Golay kinematic bounce detection, broadcast effects.
5. **Week 4 (Nov 16–18):** Rules state machine (FSM), two-bounce check, non-volley-zone (kitchen) review aid, side-out scoring, decoy guards.
6. **Nov 24 – Dec 4 (`fe7e354`):** Clip Lab UI, human ground truth (`tests/ground_truth.json`), scoring evaluator, VFR playback timestamp preservation, and targeted crop net-fault recovery.

### Slide 4 — Core Architectural Guardrail: Separation of Concerns
```text
Uploaded video + timestamps + 4 court corners
  → Frame decoder + Court calibration (Homography + painted lines)
  → Person detector & P1–P4 tracker + Specialist ball detector
  → Ball/player tracks + 3D height & bounce candidates
  → Telemetry JSON + Post-pass verification
  → Rally windows + Rules FSM + Score Audit JSON
  → H.264 annotated video with 2D minimap
```
- **Why not an end-to-end "video-to-score" AI model?** With explicit perception + rules FSM, every error is traceable to a specific cause (missed ball, bad court pin, wrong rally split, or wrong starting score).
- **Why not read TV broadcast score graphics?** User uploads often have no scoreboard graphic; PickleViz scores directly from play.

---

## Part 4: Data Engineering & Model Training

### Slide 5 — The 4 Public Data Sources & Label Noise
- **Sources (CC BY 4.0):**
  1. PickleballEverything `pickleball-vision-dukcv` v1 (6,202 images, early YOLO11n tests)
  2. Hemel `pickleball-cedmo` v13 (`0 = Player`, `1 = ball`)
  3. `pickleball-bal-detection` v1 (`v1i`, 8 inconsistent raw class IDs remapped cleanly)
  4. Liberin Technologies `pickleball-vision` v9 (`0 = ball`, 5,390 raw images)
- **Key lesson:** We kept **v13 only** for the player dataset because ball-only datasets leave visible players unlabeled (which would teach the model to treat real players as background).

### Slide 6 — The Data Leakage Discovery & Zero-Leakage Pipeline
- **What the early audit found:** In the raw Roboflow split, **522 of 823 validation images** had an exact-hash duplicate in training (~97% near-duplicates!). Standard random splitting inflated validation metrics.
- **How [`pbbase/data/build_datasets.py`](../../../pbbase/data/build_datasets.py) solved it:**
  1. Grouped Roboflow augmentation siblings (`.rf.`) and video frame sequences (`_mp4-`).
  2. Computed 64-bit `dHash` fingerprints + union-find merging (Hamming distance ≤ 4).
  3. Deterministic MD5 group split (80/10/10), keeping **only 1 copy per source stem** in `val` and `test`.
- **Final curated dataset counts:**
  - **Merged Ball Set:** `25,274` train / `534` val / `493` test = **26,301 images** (25,764 labeled boxes)
  - **Player Set (v13):** `4,988` train / `217` val / `193` test = **5,398 images** (20,361 labeled boxes)

### Slide 7 — Cloud Training (Colab T4 / A100) & Active Checkpoints
- **Why `imgsz=1312` for ball vs `640` for players?** A far-court pickleball is only a few pixels wide; 1312 preserves micro-ball detail.
- **Active weights in Clip Lab (`weights/`):**
  - 1st choice ball: `ball_yolo26_tuned.pt` (YOLO11n fine-tuned on merged 3-source dataset, 20 epochs, `1312p` — val P `0.773`, R `0.546`, mAP50 `0.660`).
  - 2nd choice ball: `ball_yolo26_best.pt` (YOLO26n on Liberin v9, `1312p`, 46 epochs — val P `0.332`, R `0.686`, mAP50 `0.470`).
  - 3rd choice ball: `ball_colab_dukcv.pt` (earlier YOLO11n on v1).
  - Player & Pose: `yolo26n.pt` (person class) and `yolo26n-pose.pt` (17 keypoints).
- **Important nuance:** You cannot compare `mAP` across models trained/validated on different splits — we validate on real match clips instead.

---

## Part 5: Perception, Geometry & Scoring Engine

### Slide 8 — Court Calibration & 3D Height Problem
- **Standard USAP plane:** `20 ft` wide × `44 ft` long (`Y=0` far baseline, `Y=22` net, `Y=44` near baseline; kitchen at `Y=15` and `Y=29`).
- **Why 2D homography isn't enough for the ball:** Inverse homography assumes a point is on the floor. Works great for player feet, but an **airborne ball** projects several feet behind where it actually is.
- **Solution:** [`pbbase/court/painted_lines.py`](../../../pbbase/court/painted_lines.py) refines calibration against painted lines, and [`pbbase/tracking/ball_3d_tracker.py`](../../../pbbase/tracking/ball_3d_tracker.py) uses OpenCV `solvePnP` + camera rays + fitted ball arcs to estimate height and clean up the minimap.

### Slide 9 — Player Tracking (`P1`–`P4`) & Micro-Ball Trajectory
- **Players ([`player_tracker.py`](../../../pbbase/tracking/player_tracker.py)):**
  - Bottom-center of bounding box = estimated foot point; court envelope filters referees/spectators.
  - Hungarian bipartite matching (`scipy.optimize.linear_sum_assignment`) combining motion prediction, IoU, court position, HSV shirt color, and a net barrier (prevents IDs jumping across the net).
- **Ball ([`ball_trajectory.py`](../../../pbbase/tracking/ball_trajectory.py)):**
  - Velocity gating rejects false positives (white shoes, court lines, signs).
  - Parabolic interpolation bridges short occlusions (e.g., paddle/body blocks) and marks interpolated frames separately from raw detections so scoring knows what was directly observed.

### Slide 10 — Bounce Detection & The Rules FSM
- **Bounces ([`bounce_detector.py`](../../../pbbase/tracking/bounce_detector.py), [`bounce_replay.py`](../../../pbbase/tracking/bounce_replay.py)):**
  - Detects approach-to-floor + direction reversal, refined with Savitzky-Golay smoothing & acceleration.
  - Perspective-aware player proximity separates true bounces from paddle hits.
- **Scoring & Doubles Rules ([`pbbase/rules/`](../../../pbbase/rules/)):**
  - `Team A` = near side, `Team B` = far side; automatic doubles starts at `0-0-2` (or user-entered mid-game state).
  - `rally_restart.py` splits rallies by detecting serves without falsely splitting on baseline returns.
  - `general_scoring.py` & `score_timeline.py` evaluate net stops, clear out landings, unreturned bounces, and a narrow second-server side-out fallback.
  - **NVZ (Kitchen) Foot Faults:** Kept as a **review aid only** — a single projected shoe point cannot reliably prove line touch, both feet, and momentum.

---

## Part 6: Real-World Bugs Solved & Honest Validation

### Slide 11 — 4 Real Clip Failures We Fixed
1. **False "Out" Call (`upload_21041…` / `upload_ec972…`):** Slight pin differences made a deep shot project out even though the opponent returned it across the net. **Fix:** A supported cross-net return invalidates a projected out call.
2. **Clear Bounce Ignored (`upload_c92803…`):** Screen-space overlap made a player look on top of the ball at frame 51. **Fix:** Perspective-aware court proximity recovered the bounce and the later unreturned bounce (`0-0-1` for Team B).
3. **Video Playing Too Fast (`upload_9e19b…`):** Variable-frame-rate (VFR) 6.83s clip was packed into 5.21s. **Fix:** Preserved source presentation timestamps (PTS) in FFmpeg export and kept scoring thresholds on the intended tracking rate.
4. **Net-Tape Contrast Loss (`upload_bfa057…`):** Ball disappeared against the white net tape after frame 105, causing a false cross-net fit. **Fix (`net_recovery.py`):** Targeted crop replay recovers micro-detections inside the mesh and attributes the hitter from pre-tape motion → confirmed Team B net fault at frame 100 (`0-0-1` → `1-0-1`), matching 120 frames / 5.256s end-to-end.

### Slide 12 — Honest Validation & Current Limits
| Benchmark | Result | What It Means |
|---|---|---|
| **Week 2 `match1` rally** | 226/289 raw ball (78.2%) → **263/289 tracked (91.0%)**, **0 ID switches** | High continuity on a clean rally; raw vs. interpolated is tracked separately. |
| **Unit & Regression Suite** | **235 passed, 2 skipped** (`pbbase/tests`) | Covers scoring states, net recovery, bounce replay, VFR length, and edge guards. |
| **Clip Lab Replay (`fe7e354`)** | 8 clips, 11 verified rallies: **0 wrong emitted calls (100% precision)**, **1 automatic (9.1%)**, **10 sent to review** | Conservative by design: we never emit a bad score call if the deciding contact is hidden or ambiguous. |

> **Key takeaway for stakeholders:** The gap between today's verified system and fully hands-off scoring on arbitrary customer videos is **generalization across unseen venues, lighting, camera heights, and terminal-frame occlusion**. Human review bridges that gap cleanly today.

---

## Part 7: Web App, Experimental R&D & Next Steps

### Slide 13 — Web Stack & Secondary R&D Checkout
- **Web App (`frontend/`):** Vanilla HTML/CSS/JS + Python HTTP server (`frontend/serve.py`, port 3000) + SQLAlchemy (SQLite fallback or PostgreSQL via `DATABASE_URL`) + FFmpeg H.264 export.
- **Experimental R&D (`14d5947` in secondary checkout):**
  - 12-keypoint YOLO-Pose court/kitchen detector (`court_keypoints_yolo26.pt`).
  - Bounce-vs-volley dual-stream visual/kinematic classifier + Temporal Convolutional Network (`bounce_tcn.pt`) + audio onset experiments.
  - Joint ball/paddle/player & multi-frame ball models (`inapickle_yolo26.pt`, `paddle.pt`, `ball_mf.pt`).
- **Roadmap / Next Steps:**
  1. Expand held-out multi-venue evaluation clips with verified opening states.
  2. Increase automatic rally resolution rate (above 9.1%) while keeping false-call rate near 0%.
  3. Evaluate custom-trained player weights (`train_players.py`) on held-out matches vs. generic `yolo26n.pt`.

---

## Part 8: Live Verification & Q&A Cheat Sheet

### Optional Live Terminal Check
```bash
python -m pytest -q pbbase/tests
python scripts/eval_scoring.py --clip-lab --ground-truth tests/ground_truth.json
```

### Anticipated Questions & Crisp Answers
1. **"Why only 9.1% automatic scoring in the Clip Lab benchmark?"**
   - *Answer:* We deliberately set strict evidence thresholds so the system has **0% wrong calls** on that benchmark. When the deciding contact is occluded or ambiguous, it routes to the Review UI instead of guessing and corrupting the rest of the match score.
2. **"Why build custom Hungarian tracking + kinematics instead of standard ByteTrack?"**
   - *Answer:* Standard ByteTrack doesn't know pickleball has 4 fixed court slots (`P1`–`P4`), a net barrier, or court-plane distances. Our tracker uses HSV shirt appearance + court position + net constraint to prevent ID swaps.
3. **"Why train separate models for ball (`1312p`) and players (`640p`)?"**
   - *Answer:* A far-court ball is tiny and needs `1312p` resolution, while players are large (`640p` is fast and accurate). Also, ball-only datasets don't label players, so separating them prevents label noise.
4. **"How does this compare to PB Vision or SwingVision?"**
   - *Answer:* PB Vision relies heavily on server/serve-order signals; SwingVision supports final-score entry or Apple Watch logging. PickleViz works from a single stationary rear camera with explicit frame-level evidence, a 2D minimap, and an auditable review workflow.
