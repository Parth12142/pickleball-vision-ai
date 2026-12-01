# 2D Court Minimap System (`minimap.py`)

This document explains how the 2D top-down orthographic USAP court minimap works and how it renders players, ball trajectories, and bounce ripples.

---

## 1. Key Files & Classes

- **[pbbase/court/minimap.py](file:///home/pce118/Desktop/pickleball-vision-ai/pbbase/court/minimap.py)**:
  - `CourtMinimap`: Builds the static 20×44 ft USAP court canvas, tracks smoothed ball/player positions, maintains active bounce ripples, and composites the minimap onto broadcast frames.
  - `MinimapBounceMarker`: Dataclass storing `court_xy_ft`, `frame_idx`, `is_in_bounds`, and remaining animation lifetime (`30` frames by default).
- **[pbbase/court/broadcast_fx.py](file:///home/pce118/Desktop/pickleball-vision-ai/pbbase/court/broadcast_fx.py)**: Calls `CourtMinimap.configure_for_frame()`, updates player/ball/bounce state per frame, and blends the minimap into the **bottom-left** corner of the video.

---

## 2. Coordinate Mapping (USAP Feet → Canvas Pixels)

The USAP court is `20.0 ft` wide (`X in [0, 20]`) by `44.0 ft` long (`Y in [0, 44]`):
- **Net**: `Y = 22.0 ft`
- **Non-Volley Zone (Kitchen)**: `Y in [15.0, 29.0] ft` (7 ft on each side of the net)
- **Team A (Near)**: `Y >= 22.0 ft` (`P1`, `P2`)
- **Team B (Far)**: `Y < 22.0 ft` (`P3`, `P4`)

Mapping formulas (`court_to_canvas` / `canvas_to_court`):
```text
cx = padding_x + x_ft * court_scale
cy = padding_y + y_ft * court_scale
```
`configure_for_frame(frame_w, frame_h)` dynamically chooses `court_scale` (clamped to `[3.2, 14.0]` px/ft) and apron margins (`padding_x ≈ 5.8 * scale`, `padding_y ≈ 8.5 * scale`) so out-of-bounds shots and behind-the-baseline players remain visible without bitmap downscaling blur.

---

## 3. Ball, Trail & Bounce Rendering

1. **Ball Position Priority (`_ball_observation`)**:
   Reads the first valid coordinate inside the minimap canvas in order:
   `minimap_court_ft` -> `ground_shadow_ft` -> `court_ft`.
2. **Smoothing & Hold (`_update_ball`)**:
   - Rejects impossible single-frame jumps (`> 9.0 * (missing_ball_frames + 1)` ft) within the same `track_id`.
   - Applies exponential smoothing (`BALL_POSITION_ALPHA = 0.8`) and short reacquisition blending (`reacquire_frames = 3`) when a track resumes.
   - Clears `ball_trail` after `BALL_TRAIL_HOLD_FRAMES = 5` missing frames and clears `_display_ball` after `freeze_hold_frames = 36`.
3. **Bounce Ripples (`add_bounce`)**:
   - Checks `is_in_court_bounds(x_ft, y_ft)` (`0 <= x <= 20`, `0 <= y <= 44`).
   - Draws expanding green rings (`COLOR_BOUNCE_IN`) for in-bounds bounces and red rings (`COLOR_BOUNCE_OUT`) for out-of-bounds bounces over `bounce_duration = 30` frames.
4. **Players**:
   - Rendered using `PLAYER_COLORS` (`P1` Orange, `P2` Cyan, `P3` Green, `P4` Gold) at each player's projected `court_ft` position.
