"""Court-calibrated far/net tiling and bidirectional temporal gap search.

Pure computer-vision perception upgrade for CPU single-camera pickleball tracking:
  1. Dynamically projects overlapping high-zoom tiles over the far court (left/right)
     and net corridor using the calibrated court homography.
  2. Builds temporal median background models over gap/tail windows so static court
     lines, white net tape, net mesh, and fences cancel out across any frame rate
     (24/30/60 FPS, VFR).
  3. Computes bidirectional forward+backward ballistic search corridors (including
     hidden bounce/net-impact vertices) and runs 2x zoomed neural + temporal
     foreground candidate extraction.
  4. Recovers open-ended track tails (e.g., ball lost behind a player or into far net
     mesh mid-court) and short pre-track heads using strict moving neural validation.

Never writes unverified interpolated coordinates as real detections.
"""

from __future__ import annotations

from math import dist, hypot
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from pbbase.court.homography import CourtCalibrator, CourtGeometry
from pbbase.tracking.ball_trajectory import BallTrajectoryTracker
from pbbase.tracking.timing import observed_pixel, stream_times


def compute_court_tiles(
    calibrator: Optional[CourtCalibrator],
    frame_shape: Tuple[int, int],
    *,
    min_tile_px: int = 128,
) -> List[Tuple[int, int, int, int, str]]:
    """Compute overlapping pixel tiles [x0, y0, x1, y1, name] over far court & net zone.

    Uses calibrated court geometry so tiles automatically adapt to portrait, landscape,
    elevated broadcast, and low-angle phone cameras. Skips any tile that already spans
    nearly the full frame (where tiling adds no zoom).
    """
    h, w = int(frame_shape[0]), int(frame_shape[1])
    if h < 120 or w < 120:
        return []

    def _clamp_box(x0: float, y0: float, x1: float, y1: float, name: str) -> Optional[Tuple[int, int, int, int, str]]:
        cx0 = max(0, min(w - 1, int(round(x0))))
        cy0 = max(0, min(h - 1, int(round(y0))))
        cx1 = max(cx0 + 1, min(w, int(round(x1))))
        cy1 = max(cy0 + 1, min(h, int(round(y1))))
        bw, bh = cx1 - cx0, cy1 - cy0
        if bw < min_tile_px or bh < min_tile_px:
            # Pad symmetrically to min_tile_px when tightly zoomed
            pad_x = max(0, (min_tile_px - bw + 1) // 2)
            pad_y = max(0, (min_tile_px - bh + 1) // 2)
            cx0 = max(0, cx0 - pad_x)
            cx1 = min(w, cx1 + pad_x)
            cy0 = max(0, cy0 - pad_y)
            cy1 = min(h, cy1 + pad_y)
            bw, bh = cx1 - cx0, cy1 - cy0
        if bw < 64 or bh < 64:
            return None
        # Skip tiles that provide virtually no zoom over the full frame
        if bw >= 0.88 * w and bh >= 0.88 * h:
            return None
        return (cx0, cy0, cx1, cy1, name)

    if calibrator is None or not calibrator.result.calibrated:
        # Uncalibrated fallback: two overlapping upper-court tiles + center net band
        raw = [
            _clamp_box(0.05 * w, 0.06 * h, 0.58 * w, 0.62 * h, "far_left_default"),
            _clamp_box(0.42 * w, 0.06 * h, 0.95 * w, 0.62 * h, "far_right_default"),
            _clamp_box(0.12 * w, 0.20 * h, 0.88 * w, 0.68 * h, "net_band_default"),
        ]
        return [t for t in raw if t is not None]

    def _proj_region(
        x_range: Tuple[float, float],
        y_range: Tuple[float, float],
        headroom_frac: float,
        pad_px: float,
        name: str,
    ) -> Optional[Tuple[int, int, int, int, str]]:
        pts = []
        for xf in (x_range[0], 0.5 * (x_range[0] + x_range[1]), x_range[1]):
            for yf in (y_range[0], 0.5 * (y_range[0] + y_range[1]), y_range[1]):
                px = calibrator.court_to_pixel(xf, yf)
                if px is not None and np.isfinite(px[0]) and np.isfinite(px[1]):
                    pts.append(px)
        if len(pts) < 4:
            return None
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        x0, x1 = min(xs), max(xs)
        y0, y1 = min(ys), max(ys)
        span_y = max(40.0, y1 - y0)
        headroom = max(pad_px * 1.4, headroom_frac * span_y)
        return _clamp_box(x0 - pad_px, y0 - headroom, x1 + pad_px, y1 + pad_px * 0.75, name)

    scale = max(0.45, calibrator.get_court_pixel_scale((h, w)))
    pad = max(24.0, 32.0 * scale)

    # Check apparent far-court pixel width: if far half is narrow (typical elevated/phone
    # perspective), split into 2 overlapping far tiles + net corridor; if wide, 3 tiles still
    # give strong 2x+ zoom over tiny far/net balls.
    tiles: List[Tuple[int, int, int, int, str]] = []
    specs = [
        ((-4.0, 12.0), (-5.0, CourtGeometry.NET_Y_FT + 2.0), 0.70, "far_left"),
        ((8.0, 24.0), (-5.0, CourtGeometry.NET_Y_FT + 2.0), 0.70, "far_right"),
        ((-3.5, 23.5), (13.0, 30.0), 0.65, "net_corridor"),
    ]
    for xr, yr, hr, name in specs:
        box = _proj_region(xr, yr, hr, pad, name)
        if box is not None:
            tiles.append(box)
    return tiles


def should_run_court_tiles(
    ball_tracker: BallTrajectoryTracker,
    raw_ball_cands: List[Dict[str, Any]],
    timestamp_s: float,
    calibrator: Optional[CourtCalibrator],
    frame: np.ndarray,
    players: Optional[List[Dict[str, Any]]],
    *,
    far_zone_max_y_ft: float = 27.5,
    strong_near_conf: float = 0.52,
) -> bool:
    """Decide whether court-calibrated far/net tiles should augment full-frame detection.

    Runs tiles when:
      - No active track exists yet (never miss a far-side serve or rally start), OR
      - Full-frame found no gated candidate for the active track, OR
      - The ball is in the far half / net corridor and top full-frame confidence is below
        `strong_near_conf` (tiny distant balls or net-mesh interference).
    """
    if ball_tracker.last_pos is None:
        return True
    if not ball_tracker.has_gated_candidate(raw_ball_cands, timestamp_s, calibrator, frame=frame, players=players):
        return True

    # Check whether the tracked ball is currently in the far half or net zone
    last_ft = ball_tracker.last_pos.get("court_ft")
    if last_ft is None and calibrator is not None and calibrator.result.calibrated:
        px = ball_tracker.last_pos.get("pixel")
        if px:
            last_ft = calibrator.pixel_to_court_ft(px[0], px[1])
    if last_ft is not None and float(last_ft[1]) <= far_zone_max_y_ft:
        top_conf = max((float(c.get("conf", 0.0)) for c in raw_ball_cands), default=0.0)
        if top_conf < strong_near_conf:
            return True
    return False


def build_temporal_background(crops: List[np.ndarray], *, max_samples: int = 11) -> Optional[np.ndarray]:
    """Compute a fast per-pixel temporal median background image from aligned ROI crops.

    Static net mesh, court lines, poles, and fences remain in the median while moving
    balls vanish, giving clean foreground maps even at 60 FPS or slow lob speeds.
    """
    valid = [c for c in crops if c is not None and c.size > 0]
    if len(valid) < 3:
        return None
    base_shape = valid[0].shape
    aligned = [c for c in valid if c.shape == base_shape]
    if len(aligned) < 3:
        return None
    if len(aligned) > max_samples:
        idxs = np.linspace(0, len(aligned) - 1, max_samples).round().astype(int)
        aligned = [aligned[i] for i in idxs]
    stack = np.stack(aligned, axis=0)
    return np.median(stack, axis=0).astype(np.uint8)


def temporal_foreground_map(
    crop: np.ndarray,
    *,
    bg_median: Optional[np.ndarray] = None,
    prev_crop: Optional[np.ndarray] = None,
    next_crop: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Combine temporal median background subtraction with adjacent frame diffs."""
    fg = np.zeros(crop.shape[:2], dtype=np.uint8)
    for ref in (bg_median, prev_crop, next_crop):
        if ref is not None and ref.shape == crop.shape:
            diff = cv2.absdiff(crop, ref).max(axis=2)
            fg = np.maximum(fg, diff)
    return fg


def extract_temporal_fg_blobs(
    fg_map: np.ndarray,
    scale: float,
    *,
    players_local: Optional[List[Dict[str, Any]]] = None,
    thresh: int = 24,
) -> List[Tuple[float, float, float]]:
    """Find compact moving foreground blobs (color-agnostic) outside player silhouettes.

    Returns list of `(cx, cy, peak_fg)` in crop-local coordinates. Only compact,
    ball-sized blobs away from moving player torsos are emitted so player arms/legs
    never generate spurious trajectory candidates.
    """
    if fg_map.size == 0:
        return []
    mask = (fg_map >= thresh).astype(np.uint8)
    # Remove single-pixel compression noise
    if mask.shape[0] >= 5 and mask.shape[1] >= 5:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    n_labels, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    if n_labels <= 1:
        return []

    min_area = max(4.0, 3.0 * (scale ** 2))
    max_area = max(32.0, 145.0 * (scale ** 2))
    max_dim = max(10.0, 26.0 * scale)
    blobs: List[Tuple[float, float, float]] = []

    for i in range(1, n_labels):
        area = float(stats[i, cv2.CC_STAT_AREA])
        bw = float(stats[i, cv2.CC_STAT_WIDTH])
        bh = float(stats[i, cv2.CC_STAT_HEIGHT])
        if not (min_area <= area <= max_area):
            continue
        if bw > max_dim or bh > max_dim:
            continue
        aspect = max(bw, bh) / max(1.0, min(bw, bh))
        if aspect > 3.2:
            continue
        fill = area / max(1.0, bw * bh)
        if fill < 0.28:
            continue
        cx, cy = float(centers[i][0]), float(centers[i][1])
        # Reject blobs inside a player's moving body box (limbs/paddles create compact diffs)
        in_player = False
        for p in (players_local or []):
            b = p.get("box")
            if b and len(b) == 4:
                if (b[0] - 4.0) <= cx <= (b[2] + 4.0) and (b[1] - 4.0) <= cy <= (b[3] + 4.0):
                    in_player = True
                    break
        if in_player:
            continue
        peak_fg = float(fg_map[labels == i].max())
        blobs.append((cx, cy, peak_fg))

    blobs.sort(key=lambda item: item[2], reverse=True)
    return blobs[:6]


def detect_patch_zoomed(
    detector: Any,
    crop: np.ndarray,
    conf: float,
    *,
    upscale_factor: float = 2.0,
) -> List[Dict[str, Any]]:
    """Run neural patch detection; if empty on small crop, retry with 2x bicubic sharpening."""
    dets = detector.detect_patch(crop, conf=conf)
    if dets or upscale_factor <= 1.05:
        return dets
    ch, cw = crop.shape[:2]
    if min(ch, cw) < 16 or max(ch, cw) > 420:
        return dets
    nh = int(round(ch * upscale_factor))
    nw = int(round(cw * upscale_factor))
    up = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_CUBIC)
    blur = cv2.GaussianBlur(up, (0, 0), 1.0)
    sharp = cv2.addWeighted(up, 1.25, blur, -0.25, 0)
    raw = detector.detect_patch(sharp, conf=max(0.08, conf * 0.85))
    scaled: List[Dict[str, Any]] = []
    inv = 1.0 / upscale_factor
    for d in raw:
        bx1, by1, bx2, by2 = d["box"]
        cx, cy = d["center_px"]
        scaled.append({
            "box": [bx1 * inv, by1 * inv, bx2 * inv, by2 * inv],
            "conf": float(d["conf"]),
            "center_px": (float(cx * inv), float(cy * inv)),
            "zoomed_2x": True,
        })
    return scaled


def post_gap_velocity(
    stream: List[Dict[str, Any]],
    frame_idx: int,
    times: List[float],
) -> Optional[Tuple[float, float]]:
    """Estimate outgoing velocity (px per 30fps step) immediately AFTER a gap."""
    cur_px = observed_pixel(stream[frame_idx])
    if cur_px is None:
        return None
    tid = (stream[frame_idx].get("ball") or {}).get("track_id")
    n = len(stream)
    for nxt_f in range(frame_idx + 1, min(n, frame_idx + 5)):
        nxt_px = observed_pixel(stream[nxt_f])
        if nxt_px is None:
            continue
        nxt_tid = (stream[nxt_f].get("ball") or {}).get("track_id")
        if tid is not None and nxt_tid is not None and tid != nxt_tid:
            break
        dt = times[nxt_f] - times[frame_idx]
        if 0.001 < dt <= 0.18:
            steps = dt * 30.0
            return ((nxt_px[0] - cur_px[0]) / steps, (nxt_px[1] - cur_px[1]) / steps)
    return None


def estimate_hidden_vertex(
    left_pt: Tuple[float, float],
    left_vel: Optional[Tuple[float, float]],
    right_pt: Tuple[float, float],
    right_vel: Optional[Tuple[float, float]],
    gap_steps_30: float,
    scale: float,
) -> Optional[Tuple[float, Tuple[float, float]]]:
    """Estimate a hidden interior bounce/net/paddle vertex by intersecting forward & backward rays.

    Returns `(frac_in_gap, (vx, vy))` when the forward ray from `left_pt` and backward ray
    from `right_pt` converge plausibly inside the gap (e.g., ball descending into a bounce
    or net hit and rising afterward).
    """
    if left_vel is None or right_vel is None or gap_steps_30 <= 1.5:
        return None
    lvx, lvy = left_vel
    rvx, rvy = right_vel
    ls = hypot(lvx, lvy)
    rs = hypot(rvx, rvy)
    if ls < 1.5 * scale or rs < 1.5 * scale:
        return None
    # A hidden interior vertex requires a genuine direction/velocity turn (bounce, net hit,
    # or paddle strike); collinear straight-line flights have no interior vertex.
    cos_dir = (lvx * rvx + lvy * rvy) / (ls * rs)
    if cos_dir > 0.82:
        return None

    # Solve least-squares closest approach of P_L(t) = left_pt + t * left_vel
    # and P_R(t) = right_pt - (T - t) * right_vel for t in [0.15*T, 0.85*T]
    best_t = None
    best_d = float("inf")
    best_pt = None
    g_px = 0.55 * scale
    for k in range(2, 19):
        frac = k / 20.0
        t_fwd = frac * gap_steps_30
        t_bwd = (1.0 - frac) * gap_steps_30
        fx = left_pt[0] + lvx * t_fwd
        fy = left_pt[1] + lvy * t_fwd + 0.5 * g_px * (t_fwd ** 2)
        bx = right_pt[0] - rvx * t_bwd
        by = right_pt[1] - rvy * t_bwd + 0.5 * g_px * (t_bwd ** 2)
        d = hypot(fx - bx, fy - by)
        if d < best_d:
            best_d = d
            best_t = frac
            best_pt = (0.5 * (fx + bx), 0.5 * (fy + by))

    if best_t is None or best_pt is None:
        return None
    # Accept vertex if rays pass reasonably close (allowing impact energy loss / drag)
    max_miss = max(65.0 * scale, 0.55 * dist(left_pt, right_pt))
    if best_d > max_miss:
        return None
    # Verify the vertex doesn't teleport wildly off the bounding zone
    if dist(best_pt, left_pt) > 75.0 * scale * (best_t * gap_steps_30 + 1.0):
        return None
    return (best_t, best_pt)


def bidirectional_roi_for_frame(
    left_pt: Tuple[float, float],
    right_pt: Tuple[float, float],
    frac: float,
    gap_steps_30: float,
    scale: float,
    frame_shape: Tuple[int, int],
    *,
    left_vel: Optional[Tuple[float, float]] = None,
    right_vel: Optional[Tuple[float, float]] = None,
    vertex: Optional[Tuple[float, Tuple[float, float]]] = None,
    occ_box: Optional[Tuple[float, float, float, float]] = None,
) -> Optional[Tuple[int, int, int, int]]:
    """Compute bidirectional search ROI `[x0, y0, x1, y1]` combining forward, backward & vertex."""
    h, w = int(frame_shape[0]), int(frame_shape[1])
    ex = left_pt[0] + frac * (right_pt[0] - left_pt[0])
    ey = left_pt[1] + frac * (right_pt[1] - left_pt[1])
    xs = [ex]
    ys = [ey]
    g_px = 0.55 * scale

    t_fwd = frac * gap_steps_30
    t_bwd = (1.0 - frac) * gap_steps_30

    if left_vel is not None and frac <= 0.65:
        xs.append(left_pt[0] + left_vel[0] * t_fwd)
        ys.append(left_pt[1] + left_vel[1] * t_fwd + 0.5 * g_px * (t_fwd ** 2))
    if right_vel is not None and frac >= 0.35:
        xs.append(right_pt[0] - right_vel[0] * t_bwd)
        ys.append(right_pt[1] - right_vel[1] * t_bwd + 0.5 * g_px * (t_bwd ** 2))
    if vertex is not None:
        v_frac, (vx, vy) = vertex
        if frac <= v_frac and v_frac > 1e-3:
            sub = frac / v_frac
            xs.append(left_pt[0] + sub * (vx - left_pt[0]))
            ys.append(left_pt[1] + sub * (vy - left_pt[1]))
        elif frac > v_frac and (1.0 - v_frac) > 1e-3:
            sub = (frac - v_frac) / (1.0 - v_frac)
            xs.append(vx + sub * (right_pt[0] - vx))
            ys.append(vy + sub * (right_pt[1] - vy))

    rx = int(round(max(72.0 * scale, 48.0 * scale + 0.18 * abs(right_pt[0] - left_pt[0]))))
    ry = int(round(max(82.0 * scale, 56.0 * scale + 0.24 * abs(right_pt[1] - left_pt[1]))))
    x0 = max(0, int(round(min(xs))) - rx)
    x1 = min(w, int(round(max(xs))) + rx)
    y0 = max(0, int(round(min(ys))) - ry)
    y1 = min(h, int(round(max(ys))) + ry)

    if occ_box is not None:
        ox0, oy0, ox1, oy1 = occ_box
        x0 = max(0, min(x0, int(round(ox0))))
        y0 = max(0, min(y0, int(round(oy0))))
        x1 = min(w, max(x1, int(round(ox1))))
        y1 = min(h, max(y1, int(round(oy1))))

    # Keep crop bounded so neural zoom remains effective on small balls
    max_crop = max(360, int(round(460.0 * scale)))
    if x1 - x0 > max_crop:
        cx = 0.5 * (x0 + x1)
        x0 = max(0, int(round(cx - 0.5 * max_crop)))
        x1 = min(w, x0 + max_crop)
    if y1 - y0 > max_crop:
        cy = 0.5 * (y0 + y1)
        y0 = max(0, int(round(cy - 0.5 * max_crop)))
        y1 = min(h, y0 + max_crop)

    if x1 - x0 < 16 or y1 - y0 < 16:
        return None
    return (x0, y0, x1, y1)


def _is_near_image_border(pt: Tuple[float, float], frame_shape: Tuple[int, int], margin_px: float) -> bool:
    h, w = int(frame_shape[0]), int(frame_shape[1])
    return pt[0] <= margin_px or pt[0] >= (w - margin_px) or pt[1] <= margin_px or pt[1] >= (h - margin_px)


def _collect_track_runs(stream: List[Dict[str, Any]]) -> List[Tuple[int, int, int, Optional[int]]]:
    """Return contiguous observed track runs `(first_f, last_f, obs_count, track_id)`."""
    obs_list = []
    for idx, row in enumerate(stream):
        px = observed_pixel(row)
        if px is not None:
            tid = (row.get("ball") or {}).get("track_id")
            obs_list.append((idx, tid))
    if not obs_list:
        return []
    runs: List[Tuple[int, int, int, Optional[int]]] = []
    cur_start, cur_last, cur_cnt, cur_tid = obs_list[0][0], obs_list[0][0], 1, obs_list[0][1]
    for f, tid in obs_list[1:]:
        if f - cur_last <= 8 and (cur_tid is None or tid is None or tid == cur_tid):
            cur_last = f
            cur_cnt += 1
            if cur_tid is None:
                cur_tid = tid
        else:
            runs.append((cur_start, cur_last, cur_cnt, cur_tid))
            cur_start, cur_last, cur_cnt, cur_tid = f, f, 1, tid
    runs.append((cur_start, cur_last, cur_cnt, cur_tid))
    return runs


def recover_open_track_tails(
    video_path: str,
    detector: Any,
    telemetry_stream: List[Dict[str, Any]],
    calibrator: CourtCalibrator,
    fps: float,
    *,
    max_tail_s: float = 1.45,
    max_head_s: float = 0.45,
    max_miss_streak_s: float = 0.36,
) -> int:
    """Extend tracks that prematurely die mid-court (open-ended forward tail & backward head).

    Uses temporal median background subtraction + zoomed neural patch detection inside a
    momentum-guided local ROI. Never extends tracks that cleanly exited the image frame,
    and requires >= 2 moving neural detections before committing any extension.
    """
    if not telemetry_stream or not calibrator.result.calibrated:
        return 0
    if not hasattr(detector, "detect_patch"):
        return 0

    times = stream_times(telemetry_stream, fps)
    n = len(telemetry_stream)
    if n < 6:
        return 0
    scale = max(0.45, calibrator.get_court_pixel_scale())
    runs = _collect_track_runs(telemetry_stream)
    if not runs:
        return 0

    # Identify candidate open tails (and pre-track heads) where track ended/started inside frame
    tasks: List[Dict[str, Any]] = []
    for idx_r, (r_start, r_end, r_cnt, r_tid) in enumerate(runs):
        if r_cnt < 4:
            continue
        # Forward tail extension: only when next observed anchor is far away (> 0.60 s) or absent
        next_start = runs[idx_r + 1][0] if (idx_r + 1) < len(runs) else n
        tail_avail_end = min(n - 1, next_start - 1)
        if tail_avail_end > r_end + 1:
            avail_dt = times[tail_avail_end] - times[r_end]
            # Limit to max_tail_s from r_end
            stop_f = r_end
            while stop_f + 1 <= tail_avail_end and (times[stop_f + 1] - times[r_end]) <= max_tail_s:
                stop_f += 1
            if stop_f >= r_end + 2 and avail_dt >= 0.08:
                # Only trigger on tracks that ended inside or near court (not deep dead sidelines)
                end_ft = (telemetry_stream[r_end].get("ball") or {}).get("court_ft")
                if end_ft is None or (-6.0 <= end_ft[0] <= 26.0 and -12.0 <= end_ft[1] <= 50.0):
                    tasks.append({
                        "direction": "forward",
                        "anchor_f": r_end,
                        "limit_f": stop_f,
                        "track_id": r_tid,
                    })

        # Short backward head extension for missed serve release / early stroke
        prev_end = runs[idx_r - 1][1] if idx_r > 0 else -1
        head_avail_start = max(0, prev_end + 1)
        if r_start - head_avail_start >= 2:
            stop_f = r_start
            while stop_f - 1 >= head_avail_start and (times[r_start] - times[stop_f - 1]) <= max_head_s:
                stop_f -= 1
            if stop_f <= r_start - 2:
                start_ft = (telemetry_stream[r_start].get("ball") or {}).get("court_ft")
                if start_ft is None or (-4.0 <= start_ft[0] <= 24.0 and -6.0 <= start_ft[1] <= 48.0):
                    tasks.append({
                        "direction": "backward",
                        "anchor_f": r_start,
                        "limit_f": stop_f,
                        "track_id": r_tid,
                    })

    if not tasks:
        return 0

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        return 0

    recovered_total = 0
    try:
        for task in tasks:
            direction = task["direction"]
            anchor_f = task["anchor_f"]
            limit_f = task["limit_f"]
            tid = task["track_id"]

            anchor_pt = observed_pixel(telemetry_stream[anchor_f])
            if anchor_pt is None:
                continue

            lo = min(anchor_f, limit_f)
            hi = max(anchor_f, limit_f)
            # Load full frames for this bounded window once
            capture.set(cv2.CAP_PROP_POS_FRAMES, lo)
            win_frames: Dict[int, np.ndarray] = {}
            for f in range(lo, hi + 1):
                ok, im = capture.read()
                if not ok:
                    break
                win_frames[f] = im
            if anchor_f not in win_frames or len(win_frames) < 4:
                continue

            h, w = win_frames[anchor_f].shape[:2]
            border_margin = max(18.0, 22.0 * scale)
            if _is_near_image_border(anchor_pt, (h, w), border_margin):
                continue

            # Estimate initial velocity (in step direction)
            vel: Optional[Tuple[float, float]] = None
            if direction == "forward":
                for prev_f in range(anchor_f - 1, max(-1, anchor_f - 5), -1):
                    p_prev = observed_pixel(telemetry_stream[prev_f])
                    if p_prev is not None:
                        dt = times[anchor_f] - times[prev_f]
                        if 0.001 < dt <= 0.18:
                            s30 = dt * 30.0
                            vel = ((anchor_pt[0] - p_prev[0]) / s30, (anchor_pt[1] - p_prev[1]) / s30)
                        break
            else:
                v_after = post_gap_velocity(telemetry_stream, anchor_f, times)
                if v_after is not None:
                    vel = (-v_after[0], -v_after[1])

            # Build full-frame temporal median over the local window (fast on subsampled frames)
            # First compute a generous envelope crop around anchor + ballistic reach so median is fast
            step_span_30 = abs(times[limit_f] - times[anchor_f]) * 30.0
            vx0, vy0 = vel if vel is not None else (0.0, 0.0)
            reach_x = min(260.0 * scale, max(125.0 * scale, abs(vx0) * min(step_span_30, 14.0) + 110.0 * scale))
            reach_y = min(260.0 * scale, max(135.0 * scale, abs(vy0) * min(step_span_30, 14.0) + 125.0 * scale))
            env_x0 = max(0, int(round(anchor_pt[0] - reach_x)))
            env_x1 = min(w, int(round(anchor_pt[0] + reach_x)))
            env_y0 = max(0, int(round(anchor_pt[1] - reach_y)))
            env_y1 = min(h, int(round(anchor_pt[1] + reach_y)))
            if env_x1 - env_x0 < 32 or env_y1 - env_y0 < 32:
                continue

            env_crops = [win_frames[f][env_y0:env_y1, env_x0:env_x1] for f in sorted(win_frames)]
            env_bg = build_temporal_background(env_crops, max_samples=11)

            # Walk sequentially from anchor_f toward limit_f
            seq = list(range(anchor_f + 1, limit_f + 1)) if direction == "forward" else list(range(anchor_f - 1, limit_f - 1, -1))
            cur_f = anchor_f
            cur_pt = anchor_pt
            cur_vel = vel or (0.0, 0.0)
            g_sign = 1.0 if direction == "forward" else -1.0
            extended: List[Tuple[int, Dict[str, Any]]] = []
            max_step_speed_30 = 78.0 * scale

            for f in seq:
                if f not in win_frames:
                    break
                # Stop if scene cut / court not visible
                if telemetry_stream[f].get("court_visible") is False or telemetry_stream[f].get("camera_cut"):
                    break
                dt_since_last = abs(times[f] - times[cur_f])
                if dt_since_last > max_miss_streak_s:
                    break

                steps_30 = max(0.25, dt_since_last * 30.0)
                pred_x = cur_pt[0] + cur_vel[0] * min(steps_30, 5.0)
                pred_y = cur_pt[1] + cur_vel[1] * min(steps_30, 5.0) + 0.5 * g_sign * 0.55 * scale * (min(steps_30, 5.0) ** 2)

                # Local search crop centered between cur_pt and pred_pt
                rad = max(68, int(round((78.0 + 18.0 * min(steps_30, 6.0)) * scale)))
                x0 = max(env_x0, int(round(min(cur_pt[0], pred_x))) - rad)
                x1 = min(env_x1, int(round(max(cur_pt[0], pred_x))) + rad)
                y0 = max(env_y0, int(round(min(cur_pt[1], pred_y))) - rad)
                y1 = min(env_y1, int(round(max(cur_pt[1], pred_y))) + rad)
                if x1 - x0 < 24 or y1 - y0 < 24:
                    continue

                crop = win_frames[f][y0:y1, x0:x1]
                prev_im = win_frames.get(f - 1)
                next_im = win_frames.get(f + 1)
                prev_c = prev_im[y0:y1, x0:x1] if prev_im is not None else None
                next_c = next_im[y0:y1, x0:x1] if next_im is not None else None
                bg_c = env_bg[(y0 - env_y0):(y1 - env_y0), (x0 - env_x0):(x1 - env_x0)] if env_bg is not None else None
                fg = temporal_foreground_map(crop, bg_median=bg_c, prev_crop=prev_c, next_crop=next_c)

                players_f = telemetry_stream[f].get("players", [])
                local_players = [
                    {"box": [b[0] - x0, b[1] - y0, b[2] - x0, b[3] - y0],
                     "is_coasting": p.get("is_coasting", False)}
                    for p in players_f
                    if (b := p.get("box")) and len(b) == 4
                ]

                dets = detect_patch_zoomed(detector, crop, conf=0.12)
                best_cand = None
                best_score = float("-inf")
                ch, cw = crop.shape[:2]
                gate_px = max(42.0 * scale, max_step_speed_30 * steps_30)

                for det in dets:
                    conf = float(det["conf"])
                    if conf < 0.14:
                        continue
                    lcx, lcy = float(det["center_px"][0]), float(det["center_px"][1])
                    mx0, mx1 = max(0, int(round(lcx)) - 4), min(cw, int(round(lcx)) + 5)
                    my0, my1 = max(0, int(round(lcy)) - 4), min(ch, int(round(lcy)) + 5)
                    patch_fg = fg[my0:my1, mx0:mx1]
                    if patch_fg.size == 0 or int(patch_fg.max()) < 16:
                        continue
                    if BallTrajectoryTracker._is_achromatic_player_decoy(
                        crop, lcx, lcy, local_players, det.get("box")
                    ):
                        continue
                    gx, gy = float(x0 + lcx), float(y0 + lcy)
                    d_cur = dist((gx, gy), cur_pt)
                    d_pred = dist((gx, gy), (pred_x, pred_y))
                    if d_cur > gate_px and d_pred > gate_px:
                        continue
                    # Score combines neural confidence and proximity to momentum prediction
                    sc = 2.8 * conf - 0.025 * (min(d_cur, d_pred) / scale)
                    if sc > best_score:
                        best_score = sc
                        bx1, by1, bx2, by2 = det["box"]
                        best_cand = {
                            "pt": (gx, gy),
                            "conf": conf,
                            "box": [round(bx1 + x0, 1), round(by1 + y0, 1), round(bx2 + x0, 1), round(by2 + y0, 1)],
                            "kind": "tail_neural_2x" if det.get("zoomed_2x") else "tail_neural",
                        }

                if best_cand is not None:
                    nx, ny = best_cand["pt"]
                    new_vx = (nx - cur_pt[0]) / steps_30
                    new_vy = (ny - cur_pt[1]) / steps_30
                    cur_vel = (0.65 * new_vx + 0.35 * cur_vel[0], 0.65 * new_vy + 0.35 * cur_vel[1])
                    cur_pt = (nx, ny)
                    cur_f = f
                    extended.append((f, best_cand))

            # Commit only when >= 2 verified moving detections extend the track meaningfully
            if len(extended) < 2:
                continue
            pts_ext = [anchor_pt] + [c["pt"] for _, c in extended]
            span = max(dist(pts_ext[0], p) for p in pts_ext[1:])
            if span < 4.0 * scale:
                continue

            for f, cand in extended:
                if telemetry_stream[f].get("ball") is not None and not telemetry_stream[f]["ball"].get("interpolated", False):
                    continue
                px, py = cand["pt"]
                cft = calibrator.pixel_to_court_ft(px, py)
                telemetry_stream[f]["ball"] = {
                    "frame_idx": f,
                    "timestamp_s": telemetry_stream[f]["timestamp_s"],
                    "pixel": [round(float(px), 1), round(float(py), 1)],
                    "box": cand["box"],
                    "conf": round(float(cand["conf"]), 3),
                    "speed_mph": 0.0,
                    "speed_px_per_frame": 0.0,
                    "court_ft": [round(float(cft[0]), 2), round(float(cft[1]), 2)] if cft else None,
                    "interpolated": False,
                    "continuity_recovered": True,
                    "recovery_kind": cand["kind"],
                    "track_id": tid,
                }
                recovered_total += 1
    finally:
        capture.release()

    return recovered_total
