"""Active-court stray-ball and adjacent-court filtering (Step 3B).

Prevents balls bouncing on neighboring courts (common in amateur multi-court
indoor/outdoor videos) from initializing false rally tracks or hijacking an
active in-court ball, while still allowing genuinely tracked in-court shots
to travel wide out of bounds cleanly.
"""

from __future__ import annotations

from math import hypot
from typing import Any, Dict, List, Optional, Tuple

from pbbase.court.homography import CourtCalibrator, CourtGeometry


# Active-court initialization envelope (feet): generous apron around 20x44 ft court,
# excluding adjacent courts (> 9.5 ft laterally beyond either sideline).
INIT_MIN_X_FT = -9.5
INIT_MAX_X_FT = CourtGeometry.WIDTH_FT + 9.5   # 29.5 ft
INIT_MIN_Y_FT = -16.0
INIT_MAX_Y_FT = CourtGeometry.LENGTH_FT + 16.0 # 60.0 ft

# Hard adjacent-court cutoff even during tracking unless spatially adjacent to active track
HARD_MIN_X_FT = -15.0
HARD_MAX_X_FT = CourtGeometry.WIDTH_FT + 15.0  # 35.0 ft


def is_in_active_court_envelope(
    pt_ft: Optional[Tuple[float, float]],
    *,
    strict_init: bool = True,
) -> bool:
    """Check whether a court coordinate lies inside the active court + play apron."""
    if pt_ft is None or len(pt_ft) < 2:
        return True
    x, y = float(pt_ft[0]), float(pt_ft[1])
    if strict_init:
        return INIT_MIN_X_FT <= x <= INIT_MAX_X_FT and INIT_MIN_Y_FT <= y <= INIT_MAX_Y_FT
    return HARD_MIN_X_FT <= x <= HARD_MAX_X_FT and -26.0 <= y <= (CourtGeometry.LENGTH_FT + 26.0)


def filter_stray_court_balls(
    candidates: List[Dict[str, Any]],
    calibrator: Optional[CourtCalibrator],
    *,
    active_last_px: Optional[Tuple[float, float]] = None,
    active_last_ft: Optional[Tuple[float, float]] = None,
    frame_shape: Optional[Tuple[int, int]] = None,
) -> List[Dict[str, Any]]:
    """Filter out adjacent-court stray ball candidates while preserving active wide shots.

    Rules:
      - When NO active track exists (`active_last_px is None`), drop candidates whose
        ground projection falls outside the active court + apron AND below the far
        baseline sky zone (so high lobs above the far baseline are NEVER dropped!).
      - When an active track DOES exist, allow wide out-of-bounds candidates that stay
        kinematically close to the active ball, while dropping distant stray balls on
        neighboring courts (`> 140 * scale px` away AND outside the active court envelope).
    """
    if not candidates or calibrator is None or not calibrator.result.calibrated:
        return candidates

    scale = max(0.45, calibrator.get_court_pixel_scale(frame_shape))
    corners = calibrator.result.corners_px
    far_line_y = min(float(corners[0][1]), float(corners[1][1])) if len(corners) == 4 else 0.0

    kept: List[Dict[str, Any]] = []
    for c in candidates:
        cx, cy = float(c["center_px"][0]), float(c["center_px"][1])
        # Never discard high airborne balls above the far baseline (sky/lob zone)
        if cy < far_line_y - 12.0 * scale:
            kept.append(c)
            continue

        pt_ft = calibrator.pixel_to_court_ft(cx, cy)
        if pt_ft is None:
            kept.append(c)
            continue

        if active_last_px is None:
            if is_in_active_court_envelope(pt_ft, strict_init=True):
                kept.append(c)
            continue

        # Active track exists: keep anything inside active envelope OR close to active track
        if is_in_active_court_envelope(pt_ft, strict_init=True):
            kept.append(c)
            continue
        d_px = hypot(cx - active_last_px[0], cy - active_last_px[1])
        if d_px <= 145.0 * scale and is_in_active_court_envelope(pt_ft, strict_init=False):
            kept.append(c)

    return kept
