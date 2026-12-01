# Bounce Tracking System (`bounce_detector.py`)

This document explains how `pickleball-vision-ai` detects, refines, and classifies ball bounces frame-by-frame.

---

## 1. Key Files & Classes

- **[pbbase/tracking/bounce_detector.py](file:///home/pce118/Desktop/pickleball-vision-ai/pbbase/tracking/bounce_detector.py)**:
  - `BounceEvent`: Dataclass representing a validated impact (`frame_idx`, `timestamp_s`, `sub_frame_offset`, `pixel_xy`, `court_xy_ft`, `is_ground_bounce`, `confidence`, `vertical_accel`, `speed_mph`).
  - `BallBounceDetector`: Real-time 5-point sliding-window detector used during Pass 1 perception.
  - `SavitzkyGolayBounceAnalyzer`: Post-stream trajectory smoother and sub-pixel impact refiner run after Pass 1.
- **[pbbase/pipeline.py](file:///home/pce118/Desktop/pickleball-vision-ai/pbbase/pipeline.py)**: Orchestrates Pass 1 (`BallBounceDetector.update`), ghost-track pruning, Savitzky-Golay refinement (`SavitzkyGolayBounceAnalyzer.analyze_stream`), and 3D ballistic reconstruction (`Ball3DReconstructor.reconstruct_stream`).

---

## 2. Two-Stage Detection Pipeline

### Stage A — Pass-1 Real-Time 5-Point Detector (`BallBounceDetector`)
1. **Sliding 5-Frame Buffer**: Buffers consecutive ball observations (`t in {-2, -1, 0, 1, 2}`).
2. **Closed-Form Parabolic Fit**:
   - `fit_parabola_5pt(ys)` fits `y(t) = a*t^2 + b*t + c` in image Y coordinates (downward is `+Y`).
   - `fit_linear_5pt(xs)` fits `x(t) = m*t + c`.
   - Upward bounce acceleration corresponds to `a < 0` with `|2a| >= min_accel_thresh` (default `2.0 px/frame²`) and sub-frame nadir `t* = -b / (2a)` within `[-max_subframe_offset, +max_subframe_offset]` (`1.3` frames).
3. **Cooldown**: Enforces `min_frames_between_bounces = 6` to prevent duplicate triggers on the same bounce.
4. **Ground vs. Volley Disambiguation (`_is_paddle_volley`)**: Checks proximity to player bounding boxes and shoe/torso regions so airborne paddle hits are flagged `is_ground_bounce = False`.

### Stage B — Post-Pass Savitzky-Golay Refinement (`SavitzkyGolayBounceAnalyzer`)
1. **Telecine & Gap Cleaning**:
   - Collapses duplicate freeze-frame plateaus before differentiation.
   - Bridges short gaps (`<= max_gap_frames`) between matching `track_id` observations.
2. **Peak Detection & Exact Impact Snapping**:
   - Computes Savitzky-Golay smoothed vertical position (`ys_sg`) and second derivative (`ay_sg`).
   - Combines prominence peaks and vertical-acceleration peaks (`norm_accel >= min_accel_30fps`).
   - `_snap_to_exact_impact_frame()` snaps each SG peak within `[fi_sg - 3, fi_sg + 2]` to the physical impact frame using downward velocity arrest (`dy_prev >= 6.0` and `dy_next <= max(1.5, 0.25 * dy_prev)`) or local raw vertical nadir.
3. **Homography & Apron Bounds Filtering**:
   - Projects `(sub_x, sub_y)` via `CourtCalibrator.pixel_to_court_ft()` to USAP feet `(X, Y)`.
   - Rejects extreme backdrop outliers outside `X in [-6.0, 26.0] ft`, `Y in [-8.0, 52.0] ft`.
4. **Volley / Return-Stroke Filtering**:
   - `_is_airborne_volley()` and post-bounce return-stroke checks exclude mid-air paddle hits (including quick return strokes within `0.5 * fps` of a prior ground bounce when near a player box).
5. **Piecewise Trajectory Smoothing**:
   - Splits `savgol_filter` strictly at detected impact vertices (`arc_win = 7` for `<45 fps`, `11` for `>=45 fps`) so flight arcs are smooth while ground-bounce V-corners remain sharp and pinned to `ev.pixel_xy`.

---

## 3. Telemetry & Visual Output

- **JSON (`output-JSON/<stem>_base_telemetry.json`)**:
  - Top-level `bounces`: List of confirmed ground bounces (`is_ground_bounce: True`).
  - Per-frame `telemetry_stream[i]["bounce"]`: Bounce dict on the exact impact frame, or `None`.
- **Video Overlay ([pbbase/court/broadcast_fx.py](file:///home/pce118/Desktop/pickleball-vision-ai/pbbase/court/broadcast_fx.py))**:
  - Renders 6-zone bounce ripples on the court (In-bounds Green vs. Out-of-bounds Red) and forwards ground bounces to `CourtMinimap.add_bounce()`.
