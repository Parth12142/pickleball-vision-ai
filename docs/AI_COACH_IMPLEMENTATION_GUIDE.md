# 🎾 AI Coach: Complete Biomechanical Analysis System Specification & Implementation Guide

This document contains the complete blueprint, mathematical foundations, architectural designs, module implementations, configuration schemas, and test suites for building the **AI Coach** single-stroke biomechanics analysis engine.

---

## Table of Contents
1. [Core Design Philosophy & Objectives](#1-core-design-philosophy--objectives)
2. [System Architecture & Data Flow](#2-system-architecture--data-flow)
3. [Repository & Module Structure](#3-repository--module-structure)
4. [Mathematical Formulations](#4-mathematical-formulations)
   - [One-Euro (1€) Adaptive Temporal Filter](#one-euro-1-adaptive-temporal-filter)
   - [Scale-Invariant 3-Point Angle Calculation](#scale-invariant-3-point-angle-calculation)
   - [Self-Referential Baseline Body Scale ($L_{\text{ref}}$)](#self-referential-baseline-body-scale-l_textref)
   - [Kinematic Normalized Wrist Velocity & Contact Detection](#kinematic-normalized-wrist-velocity--contact-detection)
   - [Trunk Turn & Hip Drive Metrics](#trunk-turn--hip-drive-metrics)
   - [Camera View Invariance & Unreliability Filtering](#camera-view-invariance--unreliability-filtering)
5. [Module-by-Module Implementation Blueprint](#5-module-by-module-implementation-blueprint)
   - [1. `config.yaml` (Coach Block)](#1-configyaml-coach-block)
   - [2. `pbbase/coach/pose2d.py` (2D Pose & One-Euro Filter)](#2-pbbasecoachpose2dpy-2d-pose--one-euro-filter)
   - [3. `pbbase/coach/lift3d.py` (MotionBERT Lifter & Graceful Fallback)](#3-pbbasecoachlift3dpy-motionbert-lifter--graceful-fallback)
   - [4. `pbbase/coach/body_scale.py` (Reference Body Scaling)](#4-pbbasecoachbody_scalepy-reference-body-scaling)
   - [5. `pbbase/coach/hit_detection.py` (Contact Frame Kinematics)](#5-pbbasecoachhit_detectionpy-contact-frame-kinematics)
   - [6. `pbbase/coach/metrics.py` (Biomechanical Calculations)](#6-pbbasecoachmetricspy-biomechanical-calculations)
   - [7. `pbbase/coach/feedback.py` (Decoupled Coaching Engine)](#7-pbbasecoachfeedbackpy-decoupled-coaching-engine)
   - [8. `pbbase/coach/report.py` (JSON Schema v1.2.0 & Video HUD)](#8-pbbasecoachreportpy-json-schema-v120--video-hud)
   - [9. `run_coach.py` (CLI Orchestrator & Framing Validator)](#9-run_coachpy-cli-orchestrator--framing-validator)
   - [10. `pbbase/tests/test_coach.py` (Complete Test Suite)](#10-pbbaseteststest_coachpy-complete-test-suite)
6. [JSON Report Schema v1.2.0](#6-json-report-schema-v120)
7. [How to Run and Verify](#7-how-to-run-and-verify)

---

## 1. Core Design Philosophy & Objectives

Mobile sports vision applications frequently make the fundamental mistake of fabricating absolute physical units (e.g. claiming a swing speed is "48.2 mph" or contact height is "102 cm") from a single, uncalibrated smartphone camera with unknown focal lengths, variable lens distortions, and no ground-plane depth sensors.

The **AI Coach** adheres to three unbreakable engineering principles:
1. **Unit-Free Relative Metrics**: All linear measurements are expressed as dimensionless ratios normalized to the player's own detected **Reference Body Scale ($L_{\text{ref}}$)**. No fake inches, cm, or mph.
2. **True Geometric Invariance**: Angular biomechanics (elbow flexion, knee bend, trunk rotation) are computed in scale-invariant degrees ($^\circ$) with confidence masking.
3. **Graceful Degradation & View Honesty**:
   - If 3D lifter weights are missing, the system gracefully falls back to 2D projection metrics without crashing.
   - If a camera view cannot physically observe a metric (e.g. lateral stance width from a pure side angle, or forward reach from a flat frontal angle), that metric is explicitly flagged as **unreliable** rather than generating misleading advice.

---

## 2. System Architecture & Data Flow

```
Raw Smartphone Clip (.mp4, .webm)
         │
         ▼
[Step 1: Input & Framing Validation]
  ├── Frame rate ≥ 30 FPS, duration ≤ 15s
  ├── Single-player bounding box filter (rejects spectators/multi-person)
  └── Boundary truncation check (player must be fully in frame)
         │
         ▼
[Step 2: RTMPose 2D Extraction + One-Euro Filter]
  ├── 17 COCO skeletal keypoints per frame
  ├── Adaptive temporal smoothing (suppresses jitter without phase lag)
  └── Gap thresholding (no interpolation across gaps > 2 occluded frames)
         │
         ▼
[Step 3: 3D Kinematic Lifter with Graceful Fallback]
  ├── MotionBERT lifting to (x, y, z)
  └── Automatic fallback to 2D-only projection if weights are missing
         │
         ▼
[Step 4: Self-Referential Reference Body Scale]
  ├── Baseline $L_{ref}$ measured across first 10 "ready stance" frames
  ├── Distance: Shoulder Midpoint ──► Ankle Midpoint
  ├── Torso fallback (Shoulder ──► Hip) if lower legs are occluded
  └── Dynamic scale-change monitor (detects camera zoom or lunging)
         │
         ▼
[Step 5: Kinematic Impact / Contact Frame Detection]
  ├── Unit-free hitting-wrist speed curve ($v_{wrist} / L_{ref}$)
  ├── Peak kinetic deceleration / inflection analysis
  └── Optional micro-ball trajectory reversal confirmation
         │
         ▼
[Step 6: Biomechanical Metrics & View Unreliability Check]
  ├── Elbow & knee angles at contact
  ├── 3D/2D trunk rotation (shoulder vs. hip line)
  ├── Contact height & stance width relative to body scale
  └── View-angle filtering (flags unobservable metrics for side/front45/back views)
         │
         ▼
[Step 7: Configurable Rule-Based Feedback Engine]
  ├── Thresholds isolated in `config.yaml`
  └── Generates actionable cues (e.g., "Elbow tucked too tight", "Solid knee bend")
         │
         ▼
[Step 8: Output Delivery & Diagnostic Preview]
  ├── Standardized JSON Telemetry (`outputs/<clip>_coach_report.json`)
  └── Web-compatible H.264 preview video with live angle HUD
```

---

## 3. Repository & Module Structure

```
pbbase/
├── coach/
│   ├── __init__.py           # Package exports
│   ├── pose2d.py             # RTMPose wrapper + One-Euro filter + COCO constants
│   ├── lift3d.py             # Abstract Lifter + MotionBERT implementation + 2D fallback
│   ├── body_scale.py         # Self-referential baseline body scaling & scale-change detector
│   ├── hit_detection.py      # Normalized wrist speed peak & ball trajectory inflection
│   ├── metrics.py            # Biomechanical joint angles, trunk turn, body-relative ratios
│   ├── feedback.py           # Rule-based feedback engine decoupled from hard-coded values
│   └── report.py             # JSON report generator (v1.2.0) & OpenCV video HUD renderer
├── tests/
│   └── test_coach.py         # Complete unit tests (synthetic geometry, NaN resilience, schema)
run_coach.py                  # CLI runner, video validation & orchestrator
config.yaml                   # Global configuration & stroke feedback thresholds
```

---

## 4. Mathematical Formulations

### One-Euro (1€) Adaptive Temporal Filter

Standard Butterworth or moving-average filters introduce phase delay, distorting the exact timing of high-speed wrist impact. The One-Euro filter dynamically adjusts its smoothing cutoff frequency based on instantaneous signal speed:

For keypoint position $x_t$ at timestamp $t$:
$$\hat{x}_t = \alpha \, x_t + (1 - \alpha) \, \hat{x}_{t-1}$$

Where the smoothing factor $\alpha$ is derived from sampling rate $f_s = \frac{1}{\Delta t}$:
$$\alpha = \frac{1}{1 + \frac{\tau}{\Delta t}} = \frac{2 \pi f_c \Delta t}{2 \pi f_c \Delta t + 1}$$

The adaptive cutoff frequency $f_c$ depends on keypoint velocity $\dot{x}_t$:
$$f_c = f_{c,\text{min}} + \beta \, |\dot{x}_t|$$
$$\dot{x}_t = \frac{x_t - \hat{x}_{t-1}}{\Delta t}$$

- **At low speed** (holding paddle in ready stance): $f_c \to f_{c,\text{min}} = 1.0\text{ Hz}$ $\implies$ aggressive smoothing eliminates keypoint jitter.
- **At high speed** (rapid swing acceleration): $f_c$ increases linearly via $\beta = 0.007$ $\implies$ phase lag is eliminated, capturing peak speeds accurately.

### Scale-Invariant 3-Point Angle Calculation

Given three points $A$, $B$ (vertex), and $C$ in $\mathbb{R}^2$ or $\mathbb{R}^3$:
$$\vec{u} = A - B, \quad \vec{v} = C - B$$

The interior angle $\theta \in [0^\circ, 180^\circ]$ is given by:
$$\cos\theta = \frac{\vec{u} \cdot \vec{v}}{\|\vec{u}\|_2 \, \|\vec{v}\|_2}$$
$$\theta = \arccos\left(\text{clamp}\left(\frac{\vec{u} \cdot \vec{v}}{\|\vec{u}\|_2 \, \|\vec{v}\|_2}, -1.0, 1.0\right)\right) \times \frac{180}{\pi}$$

*Safeguard*: If $\|\vec{u}\| < 10^{-6}$ or $\|\vec{v}\| < 10^{-6}$, or if any coordinate is `NaN` / low-confidence ($< 0.35$), $\theta$ returns `None`.

### Self-Referential Baseline Body Scale ($L_{\text{ref}}$)

To avoid depending on uncalibrated pixels or arbitrary player height inputs:
1. Identify the first $K = 10$ preparation frames (player in ready stance).
2. Calculate the shoulder midpoint $M_{\text{sh}}$ and ankle midpoint $M_{\text{ank}}$:
   $$M_{\text{sh}} = \frac{P_{\text{L\_Shoulder}} + P_{\text{R\_Shoulder}}}{2}, \quad M_{\text{ank}} = \frac{P_{\text{L\_Ankle}} + P_{\text{R\_Ankle}}}{2}$$
3. Baseline body scale is the median Euclidean pixel distance over valid ready frames:
   $$L_{\text{ref}} = \text{median}_{t \in [1, K]} \|M_{\text{sh}}(t) - M_{\text{ank}}(t)\|_2$$
4. **Torso Fallback**: If ankles are obscured by grass or court boundary:
   $$M_{\text{hip}} = \frac{P_{\text{L\_Hip}} + P_{\text{R\_Hip}}}{2}, \quad L_{\text{torso}} = \|M_{\text{sh}} - M_{\text{hip}}\|_2, \quad L_{\text{ref}} = \frac{L_{\text{torso}}}{0.48}$$
5. **Scale Change Warning**:
   $$\Delta_{\text{scale}} = \frac{|L_{\text{contact}} - L_{\text{ref}}|}{L_{\text{ref}}}$$
   If $\Delta_{\text{scale}} > 0.15$ (player lunged forward or camera zoomed), raise `scale_change_warning = True` and flag contact height ratio as unreliable.

### Kinematic Normalized Wrist Velocity & Contact Detection

The hitting wrist velocity curve is computed without physical speed units:
$$v_{\text{wrist}}(t) = \frac{\|P_{\text{wrist}}(t+1) - P_{\text{wrist}}(t-1)\|_2}{2 \cdot \Delta t \cdot L_{\text{ref}}}$$

Contact frame $t_{\text{contact}}$ is detected as the local kinetic peak:
$$t_{\text{contact}} = \arg\max_{t} v_{\text{wrist}}(t)$$
Subject to a downward kinetic deceleration immediately following $t_{\text{contact}}$. When micro-ball detection is active, the frame where the ball reverses horizontal direction ($\Delta x_{\text{ball}} \times \Delta x_{\text{ball}}' < 0$) is used to cross-verify contact within $\pm 3$ frames.

### Trunk Turn & Hip Drive Metrics

- **Trunk Turn ($\theta_{\text{turn}}$)**:
  - In 3D: angle between the shoulder vector $\vec{v}_{\text{sh}} = P_{\text{R\_Sh}} - P_{\text{L\_Sh}}$ and hip vector $\vec{v}_{\text{hip}} = P_{\text{R\_Hip}} - P_{\text{L\_Hip}}$ projected onto the transverse ground plane.
  - In 2D: angular separation between the 2D projected axes.
- **Hip Drive Shift Ratio ($R_{\text{hip}}$)**:
  $$R_{\text{hip}} = \frac{\|M_{\text{hip}}(t_{\text{contact}}) - M_{\text{hip}}(t_{\text{ready}})\|_2}{L_{\text{ref}}}$$

### Camera View Invariance & Unreliability Filtering

| Metric | Side View (`side`) | 45° Front View (`front45`) | Back View (`back`) |
| :--- | :--- | :--- | :--- |
| **Elbow Angle** | ✅ Fully Valid | ✅ Fully Valid | ✅ Fully Valid |
| **Lead Knee Flexion** | ✅ Fully Valid | ✅ Fully Valid | ⚠️ Moderate Occlusion |
| **Trunk Turn (3D)** | ✅ Fully Valid | ✅ Fully Valid | ✅ Fully Valid |
| **Trunk Turn (2D Fallback)** | ⚠️ Unreliable (Foreshortened) | ✅ Valid | ✅ Valid |
| **Contact Height Ratio** | ✅ Fully Valid | ✅ Fully Valid | ⚠️ Depth Dependent |
| **Stance Width Ratio** | ⚠️ Unreliable (Lateral Depth) | ✅ Fully Valid | ✅ Fully Valid |
| **Hip Drive Ratio** | ✅ Fully Valid | ⚠️ Perspective Compression | ⚠️ Directionally Occluded |

---

## 5. Module-by-Module Implementation Blueprint

### 1. `config.yaml` (Coach Block)

```yaml
coach:
  device: "cpu"                  # 'cpu' or 'cuda'
  model_mode: "balanced"         # 'lightweight', 'balanced', 'performance'
  conf_threshold: 0.35           # Minimum joint confidence to avoid masking
  max_clip_seconds: 15.0         # Max allowed duration for single-stroke clip
  min_fps: 30.0                  # Minimum required camera frame rate
  ready_frames_count: 10         # First N ready frames to compute baseline scale
  scale_change_tolerance: 0.15   # Max allowable scale change before warning
  
  smoothing:
    min_cutoff: 1.0              # One-Euro filter min cutoff frequency (Hz)
    beta: 0.007                  # One-Euro filter speed coefficient
    d_cutoff: 1.0                # Derivative cutoff frequency (Hz)
    max_gap_frames: 2            # No interpolation across gaps longer than this

  lift3d:
    weights: "weights/motionbert.pt"
    enabled: true

  # Rule-based feedback thresholds per stroke (Unit-free relative body ratios)
  feedback_thresholds:
    forehand:
      elbow_angle_contact_deg: [120.0, 165.0]
      knee_flexion_contact_deg: [120.0, 155.0]
      trunk_turn_min_deg: 25.0
      contact_height_ratio: [0.70, 1.05]
      hip_shift_min_ratio: 0.08
      stance_width_ratio: [0.35, 0.75]
    backhand:
      elbow_angle_contact_deg: [130.0, 175.0]
      knee_flexion_contact_deg: [120.0, 155.0]
      trunk_turn_min_deg: 20.0
      contact_height_ratio: [0.70, 1.05]
      hip_shift_min_ratio: 0.08
      stance_width_ratio: [0.35, 0.75]
    serve:
      elbow_angle_contact_deg: [140.0, 175.0]
      knee_flexion_contact_deg: [130.0, 170.0]
      trunk_turn_min_deg: 20.0
      contact_height_ratio: [0.55, 0.90]
      hip_shift_min_ratio: 0.10
      stance_width_ratio: [0.40, 0.80]
    volley:
      elbow_angle_contact_deg: [100.0, 145.0]
      knee_flexion_contact_deg: [110.0, 145.0]
      trunk_turn_min_deg: 15.0
      contact_height_ratio: [0.80, 1.20]
      hip_shift_min_ratio: 0.05
      stance_width_ratio: [0.35, 0.75]
    dink:
      elbow_angle_contact_deg: [110.0, 155.0]
      knee_flexion_contact_deg: [100.0, 140.0]
      trunk_turn_min_deg: 10.0
      contact_height_ratio: [0.50, 0.85]
      hip_shift_min_ratio: 0.04
      stance_width_ratio: [0.35, 0.75]
    overhead:
      elbow_angle_contact_deg: [155.0, 180.0]
      knee_flexion_contact_deg: [140.0, 175.0]
      trunk_turn_min_deg: 25.0
      contact_height_ratio: [1.35, 1.95]
      hip_shift_min_ratio: 0.06
      stance_width_ratio: [0.35, 0.80]
```

---

### 2. `pbbase/coach/pose2d.py` (2D Pose & One-Euro Filter)

Extracts 17 COCO keypoints per frame, filters the single most prominent player, applies adaptive One-Euro smoothing, and masks occlusions.

Key classes and responsibilities:
- `COCO_*` constants: mapping 0 to 16 for nose, eyes, ears, shoulders, elbows, wrists, hips, knees, ankles.
- `OneEuroFilter`: Implements low-latency adaptive filtering for `(17, 2)` array shapes. NaNs pass through without corrupting filter state.
- `Pose2DSequence`: Dataclass holding `keypoints` $(T, 17, 2)$, `scores` $(T, 17)$, bounding `boxes`, and `prominent_areas_pct`.
- `Pose2DExtractor`: Runs `rtmlib.Body` (or simulated fallback), sorts candidate detections by bounding box area to lock onto the foreground player, and applies gap-limited temporal interpolation.

---

### 3. `pbbase/coach/lift3d.py` (MotionBERT Lifter & Graceful Fallback)

Provides 3D lifting from 2D pixel coordinates with seamless 2D fallback:
- Abstract `Lifter` base class requiring `lift(keypoints2d, scores, fps) -> Optional[np.ndarray]`.
- `MotionBERTLifter`: Searches for weights (`weights/motionbert.pt` or `weights/MB_ft_h36m_global_lite.bin`).
- If missing or unreadable, sets `is_available = False` with a human-readable `status_message`. The pipeline proceeds automatically using 2D metrics without exceptions.

---

### 4. `pbbase/coach/body_scale.py` (Reference Body Scaling)

Computes the self-referential scale factor $L_{\text{ref}}$:
- `BodyScaleResult`: Dataclass storing `reference_scale_px`, `scale_type`, `confidence`, `scale_change_ratio`, and `scale_change_warning`.
- `BodyScaleEstimator`:
  - `compute_frame_scale_2d()`: Computes distance from shoulder midpoint to ankle midpoint (or hip midpoint if `use_torso=True`).
  - `compute_reference_scale()`: Aggregates ready stance frames using median filtering, tests for scale stability at the contact frame, and sets `scale_change_warning` if variance exceeds 15%.

---

### 5. `pbbase/coach/hit_detection.py` (Contact Frame Kinematics)

Finds the moment of paddle-ball impact:
- `HitDetectionResult`: Stores `contact_frame`, `contact_time_s`, `confidence`, `method`, `wrist_speed_curve`, and `ball_inflection_frame`.
- `HitDetector`:
  - `_compute_wrist_speed()`: Central-difference displacement divided by $L_{\text{ref}}$:
    $$\frac{\|P(t+1) - P(t-1)\|_2}{2 \cdot \Delta t \cdot L_{\text{ref}}}$$
  - `detect_contact()`: Identifies the maximum speed peak. If `BallDetector` detections are provided, cross-verifies against the ball's horizontal direction reversal.

---

### 6. `pbbase/coach/metrics.py` (Biomechanical Calculations)

Computes angles, ratios, and flags unobservable perspectives:
- `StrokeMetricsResult`: Dataclass storing all computed angles (elbow, knee, trunk turn), ratios (contact height, stance width, hip drive), recovery time, and `unreliable_metrics` provenance.
- `BiomechanicalMetrics`:
  - `calculate_angle(p_a, p_b, p_c)`: Robust 2D/3D angle calculation clamped to $[-1.0, 1.0]$.
  - `compute()`: Maps left/right joints to hitting/non-hitting arm and lead/trail leg based on `hand` and `stroke`. Resolves trunk turn from 3D points (or 2D projection) and appends view-specific unreliability warnings (e.g. side-view stance width).

---

### 7. `pbbase/coach/feedback.py` (Decoupled Coaching Engine)

Translates metric numbers into athletic coaching points:
- `FeedbackItem`: Dataclass with `aspect`, `status` (`good` | `needs_work` | `warning`), `observed`, `target`, and `message`.
- `CoachFeedback`:
  - Ingests `thresholds_dict` directly from `config.yaml`.
  - Compares observed values against recommended athletic bounds.
  - Generates clear, supportive cues (e.g., *"Lead knee flexion was 112.4° (Target: 120°–155°). Deepen knee bend to absorb kinetic energy and improve ground reaction drive."*).

---

### 8. `pbbase/coach/report.py` (JSON Schema v1.2.0 & Video HUD)

Generates persistent outputs:
- `CoachReportGenerator`:
  - `write_json_report()`: Exports structured telemetry matching Schema v1.2.0.
  - `render_preview_video()`: Renders 30 FPS MP4 with:
    - 17-keypoint COCO skeleton overlay (limbs color-coded).
    - Hitting elbow and lead knee angle dials drawn at the joint vertices.
    - Top HUD telemetry banner displaying stroke, hand, camera view, and impact timing.
    - Highlight freeze banner on the contact frame.

---

### 9. `run_coach.py` (CLI Orchestrator & Framing Validator)

The top-level CLI runner:
- Flags:
  - `--clip`: Path to video file (`.mp4`, `.webm`).
  - `--stroke`: Choice of `forehand`, `backhand`, `serve`, `volley`, `dink`, `overhead`.
  - `--view`: Camera perspective: `side`, `front45`, `back`.
  - `--hand`: Hitting hand: `right` or `left`.
  - `--config`: Configuration YAML path (default: `config.yaml`).
  - `--out-dir`: Destination directory (default: `outputs/`).
  - `--device`: `cpu` or `cuda`.
  - `--no-preview`: Suppresses video rendering when only JSON telemetry is needed.

---

### 10. `pbbase/tests/test_coach.py` (Complete Test Suite)

Automated tests verifying mathematical and operational integrity:
- `TestBiomechanicalAngleMath`: Tests known triangles ($90^\circ$ right triangle, $180^\circ$ straight line, $45^\circ$ triangle, 3D orthogonal triangle, NaN safety).
- `TestBodyScaleEstimator`: Tests synthetic scale calculation, torso fallback ratio, and scale change warnings.
- `TestHitDetector`: Validates contact peak detection on synthetic bell-curve wrist speed profiles.
- `TestBiomechanicalMetrics`: Validates camera view unreliability tagging (e.g. `side` view flagging stance width and 2D trunk turn).
- `TestCoachFeedback`: Tests target threshold evaluations and warning formatting.
- `TestCoachReportGenerator`: Validates JSON report serialization, schema compliance, and video renderer generation.
- `TestCliValidation`: Tests duration and FPS validation gates.

---

## 6. JSON Report Schema v1.2.0

Example output saved to `outputs/<clip_name>_coach_report.json`:

```json
{
  "schema_version": "1.2.0",
  "generated_at": "2026-11-30T17:48:08.123456",
  "clip_metadata": {
    "clip_path": "clips/forehand1.mp4",
    "stroke": "forehand",
    "hand": "right",
    "view": "side",
    "fps": 30.0,
    "total_frames": 90,
    "duration_s": 3.0
  },
  "body_scale": {
    "reference_scale_px": 420.5,
    "scale_type": "shoulder_to_ankle_ready",
    "confidence": 0.94,
    "scale_change_warning": false
  },
  "contact_detection": {
    "contact_frame": 44,
    "contact_time_s": 1.47,
    "confidence": 0.88,
    "method": "wrist_speed_peak"
  },
  "lifting": {
    "mode": "2d_fallback",
    "model": "MotionBERT",
    "message": "MotionBERT weights not found; falling back to 2D-only metrics."
  },
  "metrics": {
    "elbow_hitting_deg": 142.6,
    "elbow_non_hitting_deg": 98.2,
    "knee_lead_deg": 136.4,
    "knee_trail_deg": 162.1,
    "trunk_turn_deg": 31.5,
    "trunk_turn_source": "2d",
    "contact_height_ratio": 0.88,
    "stance_width_ratio": 0.52,
    "hip_shift_ratio": 0.12,
    "recovery_time_s": 0.63,
    "unreliable_metrics": [
      {
        "metric": "stance_width_ratio",
        "reason": "Side camera view cannot reliably measure lateral stance width in 2D."
      },
      {
        "metric": "trunk_turn_deg",
        "reason": "Trunk rotation measured from side view in 2D is subject to perspective foreshortening."
      }
    ]
  },
  "feedback": [
    {
      "aspect": "elbow_angle",
      "status": "good",
      "observed": 142.6,
      "target": [120.0, 165.0],
      "message": "Hitting elbow extension at contact was 142.6° (Target: 120.0°–165.0°). Good semi-extended contact."
    },
    {
      "aspect": "knee_flexion",
      "status": "good",
      "observed": 136.4,
      "target": [120.0, 155.0],
      "message": "Lead knee flexion was 136.4° (Target: 120.0°–155.0°). Solid athletic knee bend."
    }
  ]
}
```

---

## 7. How to Run and Verify

### Running Stroke Analysis
```bash
python run_coach.py \
  --clip clips/forehand1.mp4 \
  --stroke forehand \
  --view side \
  --hand right
```

### Running the Test Suite
```bash
python -m unittest pbbase/tests/test_coach.py
```
All unit tests should pass with 0 errors, validating geometric angles, synthetic kinematics, and schema stability.
