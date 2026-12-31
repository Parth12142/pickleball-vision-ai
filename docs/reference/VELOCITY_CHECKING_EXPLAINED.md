# 🏓 Kinematic Velocity Gating & Speed Verification Explained
## How Physics Prevents Ball Teleportation, Rejects Sneaker Decoys, and Computes Real-World MPH

> **Target Audience**: Computer Vision Engineers, Data Scientists, and Presentation Team  
> **Core Module**: [`pbbase/tracking/ball_trajectory.py`](../../pbbase/tracking/ball_trajectory.py) & [`pbbase/court/homography.py`](../../pbbase/court/homography.py)  
> **Key Concept**: Pure object detectors (like YOLO) have no concept of time or physical motion. Kinematic velocity gating is the "reality check" layer that bridges single-frame visual detection with physical laws (inertia, gravity, and maximum speed limits).

---

## 📑 Table of Contents
1. [The Core Problem: Why Object Detectors Get Fooled](#1-the-core-problem-why-object-detectors-get-fooled)
2. [What is Kinematic Velocity Gating?](#2-what-is-kinematic-velocity-gating)
3. [Step-by-Step Architecture & Math](#3-step-by-step-architecture--math)
4. [Tight-Gate Blur Rescue (Recovering Fast Smashes)](#4-tight-gate-blur-rescue-recovering-fast-smashes)
5. [Real-World Metric Speed Computation (MPH)](#5-real-world-metric-speed-computation-mph)
6. [Player Velocity Checking (Anti-Teleportation & ID Swaps)](#6-player-velocity-checking-anti-teleportation--id-swaps)
7. [Code Implementation Reference](#7-code-implementation-reference)
8. [Summary Cheat Sheet for Team Presentation](#8-summary-cheat-sheet-for-team-presentation)

---

## 1. The Core Problem: Why Object Detectors Get Fooled

In competitive pickleball broadcasts:
1. **The ball is tiny**: Only $2.87\text{ inches}$ ($6\text{--}12\text{ pixels}$ on the far baseline).
2. **Visual look-alikes are everywhere**: White player sneakers, white court chalk lines, bright sponsor logos, and shiny paddle faces look nearly identical to a yellow or white pickleball.

```
Without Velocity Checking (Naive Nearest Neighbor):
  Frame 100: Ball is in mid-air at (500, 300) traveling toward the net.
  Frame 101: Detector detects a bright white sneaker at (950, 600).
  Result   : Tracker jumps to the sneaker! Ball "teleports" 500 pixels in 33 ms (> 350 MPH).
             The trajectory line breaks into erratic zig-zag noise.
```

```
With Kinematic Velocity Checking:
  Frame 100: Ball is at (500, 300) with velocity vx=+20 px/f, vy=+5 px/f.
  Frame 101: Predicted position is (520, 305).
             Candidate 1 (True ball at 522, 307): Distance = 2.8 px  ---> ACCEPTED!
             Candidate 2 (White sneaker at 950, 600): Distance = 518 px ---> REJECTED! (Physics says impossible)
```

---

## 2. What is Kinematic Velocity Gating?

**Kinematic Velocity Gating** is a mathematical filter that enforces Newton's laws of motion:
* An airborne pickleball has **inertia** (it continues along its previous flight path).
* An airborne pickleball is subject to **gravitational acceleration** ($g_y \approx +0.55\text{ px/f}^2$ downwards).
* A pickleball has a **maximum physical speed** (even the hardest pro smash tops out around 65 MPH, which translates to a maximum pixel jump of roughly $85\text{--}95\text{ pixels}$ per frame at 30 FPS).

Any detection that violates these physical limits is immediately discarded as noise.

---

## 3. Step-by-Step Architecture & Math

```mermaid
flowchart TD
    PREV["Previous Ball State<br/>Position: (x_prev, y_prev)<br/>Velocity: (vx, vy)"] --> PREDICT["Step 1: Kinematic Prediction<br/>pred_x = x_prev + vx<br/>pred_y = y_prev + vy + 0.5 * g_y"]
    
    YOLO["Current Frame Detections<br/>YOLO Candidates: (cx, cy)"] --> DIST["Step 2: Euclidean Distance Check<br/>dist = hypot(cx - pred_x, cy - pred_y)"]
    
    PREDICT --> DIST
    
    DIST --> GATE{"Step 3: Distance Gate<br/>dist <= max_jump_px (85-95 px)?"}
    
    GATE -- "YES (Plausible)" --> ACCEPT["Step 4: Accept as True Ball<br/>Update velocity via EMA<br/>Emit Telemetry (MPH & Coordinates)"]
    GATE -- "NO (Implausible)" --> REJECT["Step 5: Reject Candidate<br/>Ignore Sneaker / Chalk / Logo<br/>Trigger Ballistic Coasting if lost"]
```

### Step 1: Smooth Velocity Tracking with Exponential Moving Average (EMA)
When the ball moves from Frame $t-1$ to Frame $t$:
$$v_{x, \text{raw}} = x_t - x_{t-1}, \quad v_{y, \text{raw}} = y_t - y_{t-1}$$

To eliminate single-frame camera shake and pixel quantization noise, the tracker smooths the velocity vector using Exponential Moving Average (EMA):
$$\mathbf{v}_t = 0.75 \cdot \mathbf{v}_{\text{raw}} + 0.25 \cdot \mathbf{v}_{t-1}$$

*(See [`ball_trajectory.py`](../../pbbase/tracking/ball_trajectory.py) Line 469).*

---

### Step 2: Predicting the Next Physical Spot
Before looking at new detections, the tracker computes where the ball **must be** in the current frame by applying velocity and downward gravity:

$$\text{pred\_x} = x_{\text{last}} + v_x$$
$$\text{pred\_y} = y_{\text{last}} + v_y + \frac{1}{2} g_y$$

* $g_y \approx +0.55\text{ px/f}^2$ represents downward vertical gravity in image pixel space.

*(See [`ball_trajectory.py`](../../pbbase/tracking/ball_trajectory.py) Lines 400–401).*

---

### Step 3: Measuring Candidate Distance
For every bounding box candidate $(c_x, c_y)$ returned by YOLO in the current frame, the Euclidean distance from the predicted point is computed:

$$\text{dist} = \sqrt{(c_x - \text{pred\_x})^2 + (c_y - \text{pred\_y})^2}$$

---

### Step 4: The Distance Gate Threshold
$$\text{Gate Condition: } \text{dist} \le \text{eff\_max\_jump} \quad (\text{default: } 85.0\text{ to } 95.0\text{ px})$$

* **$\text{dist} \le 95\text{ px}$**: **ACCEPTED**. The candidate matches physical momentum.
* **$\text{dist} > 95\text{ px}$**: **REJECTED**. The candidate is thrown away because a pickleball cannot teleport 10–20 feet in $1/30\text{th}$ of a second.

---

## 4. Tight-Gate Blur Rescue (Recovering Fast Smashes)

During high-speed smashes ($40\text{--}60+\text{ MPH}$), motion blur stretches the micro-ball into a faint smear across the video. Under standard settings, YOLO's confidence drops below normal thresholds (e.g., `conf = 0.12`), which standard pipelines discard.

### Our Solution: Confidence Tiering with a Tight Gate
```python
# pbbase/tracking/ball_trajectory.py (Lines 414-420)
# Confidence tiering: low conf accepted ONLY inside tight prediction gate
if conf < self.min_active_conf:  # min_active_conf = 0.16
    if self.consecutive_lost > 0 or conf < self.min_gated_conf or dist > self.tight_gate_px:
        continue  # Reject low-confidence noise that is far from the path
```

* If a candidate has low confidence (`0.10 <= conf < 0.16`), but its distance from the predicted flight path is **extremely small** ($\text{dist} \le 38.0\text{ px}$), **we rescue it**!
* **Why this works**: Random noise (sneakers, chalk) rarely aligns with the exact physical flight path. By narrowing the gate to $38\text{ px}$, we can lower the confidence floor and catch motion-blurred smashes without letting in false positives.

---

## 5. Real-World Metric Speed Computation (MPH)

Pixel speed ($\text{px/frame}$) is deceptive because a ball on the near court moves far more pixels than a ball on the far baseline. To compute true physical speed in **Miles Per Hour (MPH)**:

```
Pixel Position (u, v) ───[ Planar Homography H^-1 ]───> Physical Court (X, Y) in Feet
```

### Mathematical Formula:
1. **Project to Court Feet**:
   $$\mathbf{p}_1(u_1, v_1) \xrightarrow{\mathbf{H}^{-1}} (X_1, Y_1)\text{ ft}, \quad \mathbf{p}_2(u_2, v_2) \xrightarrow{\mathbf{H}^{-1}} (X_2, Y_2)\text{ ft}$$

2. **Compute Ground Displacement in Feet**:
   $$\Delta d = \sqrt{(X_2 - X_1)^2 + (Y_2 - Y_1)^2} \quad (\text{feet})$$

3. **Convert to Miles Per Hour (MPH)**:
   $$\text{Speed (MPH)} = \Delta d \times \text{FPS} \times \left(\frac{3600\text{ sec/hr}}{5280\text{ ft/mile}}\right) \approx \Delta d \times \text{FPS} \times 0.681818$$

### Concrete Example:
* Video frame rate: $30\text{ FPS}$
* Ball moves $2.2\text{ feet}$ in one frame:
  $$\text{Speed} = 2.2 \times 30 \times 0.681818 = \mathbf{45.0\text{ MPH}}$$

---

## 6. Player Velocity Checking (Anti-Teleportation & ID Swaps)

The exact same velocity principle is used to prevent **Player Identity Swaps** and verify rally tracking integrity:

### 1. Spatial Search Envelope (`player_tracker.py`)
A human cannot run across the entire screen in one video frame ($33\text{ ms}$):
```python
# pbbase/tracking/player_tracker.py (Line 187)
max_dist = 0.35 * np.hypot(w, h)
if dist > max_dist:
    continue  # Impossible teleportation: player cannot match this candidate
```

### 2. Kinematic Leap Auditor (`scripts/validate_rally.py`)
In our automated QA test suite, we audit every player track to verify that no player teleported between frames:
```python
# scripts/validate_rally.py (Lines 66-74)
max_step_ft_per_frame = 3.5  # Max plausible human step in 1/30s (approx 71.5 MPH!)

dist = math.hypot(dx, dy)
if dist > max_step_ft_per_frame:
    id_swaps += 1
    swap_details.append(
        f"Frame {p_curr['frame']}: Player {pid} kinematic leap {dist:.2f} ft > {max_step_ft_per_frame:.1f} ft limit"
    )
```

* If a player's foot coordinates jump more than $3.5\text{ feet}$ in $1/30\text{th}$ of a second, the validator flags an **identity swap**.
* On our test rallies, the result was **`0 ID switches`** and **`0 kinematic leaps`**.

---

## 7. Code Implementation Reference

| Feature | Primary File | Key Lines | Purpose |
| :--- | :--- | :--- | :--- |
| **Momentum Prediction** | [`pbbase/tracking/ball_trajectory.py`](../../pbbase/tracking/ball_trajectory.py) | `L400–L401` | Predicts next ball $(x, y)$ using velocity and gravity |
| **Velocity Distance Gate** | [`pbbase/tracking/ball_trajectory.py`](../../pbbase/tracking/ball_trajectory.py) | `L404, L412` | Rejects detections exceeding max jump threshold ($85\text{--}95\text{ px}$) |
| **Tight-Gate Blur Rescue** | [`pbbase/tracking/ball_trajectory.py`](../../pbbase/tracking/ball_trajectory.py) | `L414–L420` | Rescues blurry, low-confidence balls within $38\text{ px}$ of flight path |
| **Velocity EMA Smoothing** | [`pbbase/tracking/ball_trajectory.py`](../../pbbase/tracking/ball_trajectory.py) | `L469` | Blends $75\%$ current velocity $+ 25\%$ previous velocity |
| **MPH Speed Conversion** | [`pbbase/tracking/ball_trajectory.py`](../../pbbase/tracking/ball_trajectory.py) | `L448–L452` | Converts feet/frame into real-world miles per hour |
| **Player Kinematic Check** | [`scripts/validate_rally.py`](../../scripts/validate_rally.py) | `L66–L75` | Flags impossible player leaps ($>3.5\text{ ft/frame}$) as ID swaps |

---

## 8. Summary Cheat Sheet for Team Presentation

* **Why we have it**: Object detectors don't know physics. Without velocity checking, a white sneaker or court line causes the ball to teleport across the screen.
* **How it works**: We predict where the ball must be based on momentum and gravity. If a candidate is further than $85\text{--}95\text{ pixels}$ from that prediction, it is rejected as an impossible jump.
* **The Blur Rescue**: High-speed smashes have motion blur, which drops detection confidence. But if a blurry ball is within $38\text{ pixels}$ of the flight path, we trust the physics and rescue it.
* **Real-World Speed**: Using planar homography ($\mathbf{H}^{-1}$), we convert pixel movement into physical court feet, multiply by FPS, and convert directly to **MPH**.
