# Pickviz Single-Camera CPU Roadmap to 9.5 / 10 Reliability

**Project:** `/home/pce118/Desktop/pickleball-vision-ai`  
**Constraint:** Single-camera video only, **no audio**, CPU-only supported (optional GPU auto-detection without GPU dependency), accuracy prioritized over speed.  
[18 December validation](validation_1218/README.md) · [Slow-motion ending review](../outputs/endings_1218/index.html)

The 18 December replay matched 11/11 broader windows with 9/11 automatic outcomes. The double-bounce review identified the one labeled positive, which still needs human confirmation. Median scoring CPU time fell 29% on eight recordings.

**17 December 2026** — [Development validation and review video](PROJECT_VALIDATION.md). The Desktop suite passed 1,362 tests plus 9 subtests. The two outcome sets scored 18/18 and 9/11. No independent rating is available.

---

## Completed Foundation (Done)

- **Core Reliability Upgrade (Tasks 1–12):** Straight-on & far-side net fault detection, dead-ball/pickup trimming, 12-state rally FSM, 6-pass CPU `MultiPassRallyAnalyzer`, 5-axis confidence scoring, hard-frame miner (418 frames), and 200-rally independent evaluation harness.
- **Step 1 — Court-Calibrated Far/Net Tiling + Bidirectional Temporal Gap Search:** `pbbase/tracking/tiled_gap_search.py` + `BallDetector.detect_tiles()` + upgraded `ball_continuity.py` (open-ended tail recovery, temporal median net-mesh subtraction, 2× bicubic crop retry). Proved +16 pp ball coverage and automatic resolution of `upload_21041af2` (`REVIEW` → `A NET_FAULT`) and +66 recovered frames on `upload_a2b9a665`.
- **Step 2 — True 3D Gravity-Constrained Monocular Physics:** `pbbase/tracking/physics_3d.py` (fixed `g = 32.174 ft/s^2` + pickleball quadratic drag RK4 ray solver, USAP net clearance, 3D landing with Jacobian uncertainty, airborne-vs-ground contact verification, and Clip Lab airborne-parallax OOB veto).

---

## Roadmap status

```
[Step 3A] Pose/Paddle Swing Contact + Unified Soft-Scored Ending & Anti-Split Engine   <-- DONE
[Step 3B] Dynamic Camera Stabilization + Neighbor-Court Stray-Ball & Re-ID Filter      <-- DONE
[Step 4]  Ball Detector Fine-Tuning + Multi-Frame Temporal Ball Tracker (TrackNetV3)   <-- PILOT COMPLETE, ACTIVE WEIGHTS RETAINED
[Step 5]  Full Pickleball Rules (Double Bounce, Serve Box, NVZ Foot Faults)            <-- TESTED, REAL FAULT DATA LIMITED
[Step 6]  Blind 200-Rally Multi-Court Validation + Active-Learning Feedback Loop       <-- EXPORT TESTED, BLIND DATA PENDING
```

*(Steps 3A and 3B are pure software/CV engineering on CPU and execute immediately as Step 3; Steps 4, 5, and 6 follow sequentially.)*

---

## Step 3 (Done) — Structural Decision & Environment Generalization

**Goal:** Eliminate brittle clip-by-clip rule failures and make the pipeline generalize cleanly to shaky phones, unseen camera setups, mid-rally pauses, and messy real-world courts.  
**Expected Reliability After Step 3:** **~8.7–8.9 / 10** (~88–91% unseen broadcast accuracy; major lift on handheld/amateur courts).

### Part 3A — Pose/Wrist Swing Contact + Unified Soft-Scored Ending & Anti-Split Engine
1. **Pose-Driven Swing & Paddle Contact Fusion (`pbbase/tracking/pose_contact.py` + `pbbase/tracking/contacts.py`):**
   - Extract real wrist/elbow kinematics from `PlayerPoseEnricher` (already available in `pbbase/tracking/pose_state.py`) on every active player across rally frames—not just coarse bounding boxes.
   - Compute per-player **wrist velocity burst**, **extended-arm reach vector** (projected paddle sweet-spot zone beyond wrist), and **post-rally relaxation/celebration** (hands dropping, upright walking, partner paddle-tap).
   - Fuse **ball velocity inflection + 3D ray proximity to wrist/paddle reach + wrist swing energy** so hitter attribution (`last_touch`) distinguishes:
     - Active paddle strikes / quick kitchen volleys / defensive tips
     - Passive ground bounces near a player's feet
     - Net tape rebounds
2. **Anti-Split Rally Continuity Guard (`pbbase/rules/rally_boundaries.py` / `pbbase/rules/general_scoring.py`):**
   - Prevent a single continuous rally from being falsely split into two rallies when a brief dropout, defensive scramble, or unverified single-bounce exit occurs mid-point (like `upload_c44d5650`).
   - Verify whether a candidate split boundary actually shows **dead-ball termination OR serve-formation reset** before allowing a new rally to start; if active players remain in ready/rally stance and the ball stays live across the net, merge cleanly into one continuous rally!
3. **Unified Soft-Scored Ending Arbitrator (`pbbase/rules/decision_arbitrator.py` + `pbbase/rules/multipass_analyzer.py`):**
   - Instead of relying solely on isolated binary pass/fail rules (where failing 1 threshold by 1 frame returns `None`), score **all competing ending hypotheses** (`NET_FAULT`, `OUT_OF_BOUNDS`, `UNRETURNED_WINNER`, `DOUBLE_BOUNCE`, `STILL_LIVE`) in one unified evidence matrix combining:
     - 3D gravity physics (`physics_3d`, `net_crossing_3d`)
     - Pose/paddle contact attribution (`pose_contact`)
     - Dead-ball kinematics (`diminishing_rebounds`, `detect_rolling_ball`, `detect_post_rally_collection`)
     - Player behavior cues (ready vs. relaxed/celebrating — strictly supplementary)
   - Only promote an automatic call when the winning hypothesis clears both an absolute evidence floor AND a clear margin over the runner-up; otherwise keep `REVIEW` with explicit competing hypothesis scores.

### Part 3B — Dynamic Camera Stabilization + Neighbor-Court Stray-Ball & Appearance Re-ID
1. **Per-Frame Homography Stabilization (`pbbase/court/camera_stabilizer.py`):**
   - On handheld phones, wind-blown tripods, or slight camera pans, static frame-0 corners drift by 10–40 px (turning an in-bounds ball into a false OOB call!).
   - Track sparse court-floor & background landmark features frame-to-frame (Lucas-Kanade optical flow + RANSAC affine/homography update anchored back to frame 0 so drift never accumulates) to produce **stabilized per-frame court corners** when camera motion exceeds `1.5 px`!
   - Zero overhead when camera is locked (fast `<= 1.0 px` phase/feature check short-circuits cleanly).
2. **Active-Court Stray-Ball & Adjacent-Court Rejection (`pbbase/tracking/stray_ball_filter.py` + `pbbase/tracking/ball_trajectory.py`):**
   - On amateur multi-court facilities, a ball bouncing on the neighboring court frequently hijacks `BallTrajectoryTracker` and spawns bogus rallies!
   - Enforce calibrated **active-court envelope gating** (`x ∈ [-7, 27] ft`, `y ∈ [-12, 56] ft` with 3D height allowance for high lobs):
     - Never initialize a brand-new track from a ball moving exclusively in an adjacent court zone.
     - Reject abrupt candidate switches to balls outside the active court corridor when the active ball was last seen in play.
3. **Player Appearance Re-ID Guard (`pbbase/tracking/player_tracker.py`):**
   - Preserve jersey/shorts HSV color histogram signatures per canonical slot (`P1..P4`) so partners crossing/stacking on the same half don't silently swap team/player identities mid-rally.

---

## Step 4 — Ball Detector Fine-Tuning & Multi-Frame Temporal Ball Tracker

**Goal:** Push raw Pass-1 ball detection coverage from ~75–86% to **95–98%** across all courts, lighting conditions, fast smashes, net mesh, and ball colors.  
**Expected Reliability After Step 4:** **~9.1–9.3 / 10**.

The [Colab comparison](STEP4_RESULTS.md) favors the active detector. The [CPU motion review](PROJECT_VALIDATION.md) is available for inspecting gaps without changing calls.

### Exact Tasks in Step 4
1. **Verify & Label Hard Frames (`datasets/hard_frames_mined/`):**
   - Review the **418 mined hard frames** already exported with YOLO prelabels (`missed_ball_gap`, `low_confidence`, `net_contact_mesh`, `player_occlusion`, `distant_far_ball`, `fast_motion_blur`).
   - Add **500–1,000 hard frames from completely unseen amateur/phone courts** (orange, pink, white, optic-green balls; indoor gym hardwood with basketball lines; chain-link fences; sun shadows).
   - Include negative/background frames (white sneakers, logos, adjacent-court balls) to crush false positives.
2. **Fine-Tune `ball_yolo26_tuned.pt` → `ball_yolo26_v2.pt`:**
   - Train with small-object preservation (`imgsz=1280`, minimal mosaic scale-down, motion-blur & color jitter augmentation, no vertical flip) via `pbbase/models/train_ball.py` (GPU recommended—e.g. 20 min on Colab/T4, or overnight CPU).
   - Validate strictly on a **held-out court split** (mAP@0.5, recall on distant `<12px` balls, false positives per frame). Only promote if held-out recall improves without raising FP rate.
3. **Optional 3-Frame Temporal Difference Input / TrackNetV3 Head:**
   - Build a 3-frame temporal ball tracker (`[I_{t-1}, I_t, I_{t+1}]` + motion residual) specifically for Pass-1 far-court / net-mesh tracking where single-frame detection still struggles on tiny blurry balls.

---

## Step 5 — Complete Pickleball Rule Engine (Double Bounce, Serve Box & NVZ Foot Faults)

**Implementation update** — [Step 5 scoring and calibration](STEP5_RULES.md) includes the review queue and measured results. Kitchen calls remain review-only until validated.

**Goal:** Cover every real-match ending cleanly once Step 3 (pose + 3D + unified arbitration) and Step 4 (95%+ ball tracking) are in place.  
**Expected Reliability After Step 5:** **~9.3–9.5 / 10**.

### Exact Tasks in Step 5
1. **Real-Match Double-Bounce Calibration:**
   - Collect 25–30 visually verified real double-bounce clips (including hidden bounces near feet and failed lunges).
   - Fuse **3D gravity descent/rebound height** + **pose ankle/knee lunge** + **absence of wrist/paddle contact** to validate `detect_double_bounce()` precision ≥ 98% and recall ≥ 85%.
2. **Serve Fault & Two-Bounce Rule Validation:**
   - Use 3D landing `(X, Y, Z=0)` + uncertainty `±σ` to verify official diagonal service-box landings (fault if clearly in NVZ `Y ∈ [15, 29]`, wrong cross-court box, or long/wide by `> max(0.5 ft, 2σ)`).
   - Verify official two-bounce rule (serve must bounce, return must bounce before either team volleys).
3. **NVZ (Kitchen) Foot-Fault Detection:**
   - Using calibrated player ankle/toe keypoints from Step 3A at verified volley frames (`paddle_contact` with `height_ft > 0.5` and no prior bounce on receiver's side), accurately detect stepping on or inside the 7 ft kitchen line (`enable_nvz_faults=True` once validated with <1% false-positive rate).

---

## Step 6 — Blind 200-Rally Multi-Court Validation & Active-Learning Production Loop

**Goal:** Mathematically **prove** 9.5/10 reliability on unseen client footage and keep accuracy climbing after launch.  
**Expected Reliability After Step 6:** **Verified 9.4–9.6 / 10** (or exact honest measured score).

**Implementation update** — [Step 6 workflow and upload audit](STEP6_VALIDATION.md) covers the blind label editor, manifest lock, production gates and automatic local correction exports. The newest 15 distinct uploads are development footage. The independent evaluation has not run.

### Exact Tasks in Step 6
1. **Collect & Blind-Label ≥ 200 Independent Rallies Across ≥ 10 Unseen Games:**
   - Must span: pro broadcast, amateur outdoor tripod, fence-mounted phone (portrait + landscape), indoor gym, shadowed courts, variable frame rates (24/30/60 FPS), practice/no-rally segments, and long pauses between points.
   - Label starts, ends, winners, and fault types *before* running the pipeline (`tests/independent_eval_template.json` format).
2. **Run Locked Independent Benchmark:**
   ```bash
   python3 scripts/benchmark_rallies.py \
     --manifest datasets/step6/independent_200_rallies.json \
     --independent --min-rallies 200 \
     --out-json reports/independent_200_results.json
   ```
   - Target production gates for a true **9.5 / 10** sign-off:
     - Rally Split F1 (≤ 0.5 s): **≥ 96%**
     - Automatic Winner & Fault Precision: **≥ 97%** (wrong calls ≤ 3%)
     - Automatic Resolution Rate (Coverage): **≥ 90–94%** (genuinely occluded/off-camera calls safely routed to `REVIEW`)
     - Missed / Duplicated / Merged Rallies: **≤ 2%**
3. **Active-Learning Feedback Hook in Clip Lab:**
   - Whenever a user corrects a call or rally boundary in Clip Lab (`POST /api/score-review`), automatically export the disagreement window frames + predicted vs. corrected JSON into `datasets/clip_lab_corrections/` so future fine-tuning targets exact real-client failures automatically.

---

## Quick Status Tracker

| Step | Scope | Status | Depends On New Data / Training? |
| --- | --- | --- | --- |
| **Core (Tasks 1–12)** | Net faults, dead ball, 12-state FSM, 6-pass CPU pipeline, miner, 200-rally harness | **DONE** | No |
| **Step 1** | Court-calibrated far/net tiling + bidirectional temporal gap & tail search | **DONE** | No |
| **Step 2** | True 3D gravity-constrained monocular RK4 physics + parallax OOB veto | **DONE** | No |
| **Step 3 (3A + 3B)** | Pose/wrist contact + unified soft arbitrator + anti-split + camera stabilizer + stray-ball filter | **DONE** | No |
| **Step 4** | Fine-tune ball detector on 418+ hard frames (+ optional temporal tracker) | Pilot complete, candidate held back | Yes (additional labels and validation) |
| **Step 5** | Real-match double-bounce, serve-box & NVZ foot-fault calibration | Tests passed, 45 negatives clear, 1 positive missed | Yes (25–30 verified double-bounce clips and negatives) |
| **Step 6** | Blind 200-rally multi-court evaluation + Clip Lab active-learning export | Local export tested, development benchmarks run, blind data pending | Yes (200+ rallies, 10+ unseen games and no-rally negatives) |
