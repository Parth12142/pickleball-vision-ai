"""Structural anti-split rally continuity guards (Step 3A).

Prevents a single live rally from being split into two false rallies across:
  1. High baseline lobs / returns whose rising airborne phase superficially mimics
     a serve setup (e.g., ball rising monotonically in mid-air right after a return).
  2. Cross-net rally shots with minor bounce/tracking jitter near the baseline.
  3. Unreturned-winner false positives when the receiving player actually struck
     the ball upward into a live return flight.
"""

from __future__ import annotations

from math import dist
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from pbbase.court.homography import CourtGeometry
from pbbase.rules.rally_boundaries import elapsed
from pbbase.tracking.timing import observed_pixel, sample_time


def is_live_airborne_shot_not_serve_setup(
    track: List[Tuple[int, List[float]]],
    setup: int,
    launch: int,
    frames: Dict[int, Dict[str, Any]],
    fps: float,
) -> bool:
    """Return True when `[setup, launch]` is an active airborne shot/lob rather than serve prep.

    A genuine serve setup holds or gently tosses the ball near waist height inside a
    server's box before striking it. A live baseline lob/return launches rapidly upward
    into high flight (`height_ft >= 4.5 ft` or monotonic upward image travel >= 55 px)
    with continuous frame-to-frame motion and zero pause.
    """
    if launch <= setup or fps <= 0:
        return False
    span_px: List[Tuple[int, Tuple[float, float], Optional[float]]] = []
    for f in range(setup, launch + 1):
        row = frames.get(f)
        if not row:
            continue
        px = observed_pixel(row)
        if px is None:
            continue
        h_ft = (row.get("ball") or {}).get("height_ft")
        span_px.append((f, px, float(h_ft) if h_ft is not None else None))

    if len(span_px) < 4:
        return False

    # Measure total upward pixel travel (decreasing image y) across [setup, launch]
    y_start = span_px[0][1][1]
    y_min = min(p[1] for _, p, _ in span_px)
    y_end = span_px[-1][1][1]
    upward_rise_px = y_start - y_min

    # Scale relative to player box height near setup (resolution-independent)
    players = [p for p in frames.get(setup, {}).get("players", []) if p.get("box") and not p.get("is_coasting")]
    ref_h = max((float(p["box"][3]) - float(p["box"][1]) for p in players), default=120.0)
    ref_h = max(60.0, ref_h)

    heights = [h for _, _, h in span_px if h is not None]
    peak_h_ft = max(heights) if heights else 0.0

    # Check if the ball entered `setup` ALREADY rocketing upward from just before `setup`
    # (a baseline return strike happens 1-5 frames before `setup` and launches continuously up).
    pre_rising = False
    pre_pts = [
        (f, observed_pixel(frames[f]))
        for f in range(max(min(frames), setup - max(4, round(0.25 * fps))), setup + 1)
        if f in frames and observed_pixel(frames[f]) is not None
    ]
    if len(pre_pts) >= 3:
        pre_rise = pre_pts[0][1][1] - pre_pts[-1][1][1]
        if pre_rise >= 0.25 * ref_h:
            pre_rising = True

    # Criterion 1: High airborne lob arc (ball clearly > 5.5 ft in the air AND rose sharply in image)
    if peak_h_ft >= 5.5 and upward_rise_px >= 0.85 * ref_h and (y_start - y_end) >= 0.70 * ref_h:
        return True

    # Criterion 2: Continuous rapid upward launch starting BEFORE setup and soaring above player head
    if pre_rising and upward_rise_px >= 0.65 * ref_h and (y_start - y_end) >= 0.55 * ref_h:
        return True

    return False


def is_continuous_live_rally_return(
    track: List[Tuple[int, List[float]]],
    setup: int,
    serving: str,
    frames: Dict[int, Dict[str, Any]],
    fps: float,
    connected,
) -> bool:
    """Reject a mid-rally baseline return whose incoming shot arrived cleanly from across the net.

    More resilient than strict monotonic-depth checks: allows small bounce/return jitter
    (`>= -1.8 ft`) right at the baseline strike so a deep return lob is never misclassified
    as a new serve restarting a second rally.
    """
    if fps <= 0:
        return False
    lookback = round(1.15 * fps)
    approach = [sample for sample in track if setup - lookback <= sample[0] <= setup]
    if len(approach) < 6:
        return False

    direction = 1 if serving == "A" else -1
    # Check that there is NO dead-ball gap (> 0.35s) between the cross-net arrival and `setup`
    for i in range(len(approach) - 3):
        a, b, c, d = approach[i], approach[i + 1], approach[i + 2], approach[i + 3]
        if not (
            court_team_side(a[1]) == court_team_side(b[1]) != serving
            and court_team_side(c[1]) == court_team_side(d[1]) == serving
            and connected(a, b, fps)
            and connected(b, c, fps)
            and connected(c, d, fps)
        ):
            continue
        tail = approach[i + 3:]
        if not tail or elapsed(frames, tail[-1][0], setup, fps) > 0.20:
            continue
        # Ensure continuous tracking all the way to setup with overall progress toward baseline
        # (allowing up to 1.8 ft minor depth rebound/turnaround jitter right at the paddle strike)
        continuous = all(
            elapsed(frames, p[0], q[0], fps) <= 0.25
            and (q[1][1] - p[1][1]) * direction >= -1.8
            for p, q in zip(tail, tail[1:])
        )
        net_progress = (tail[-1][1][1] - c[1][1]) * direction
        if continuous and net_progress >= 6.0:
            return True
    return False


def court_team_side(pt: List[float]) -> str:
    return "A" if float(pt[1]) >= CourtGeometry.NET_Y_FT else "B"


def ball_is_rising_return_after_bounce(
    frames: Dict[int, Dict[str, Any]],
    frame_idx: int,
    fps: float,
    *,
    contacts: Optional[List[Dict[str, Any]]] = None,
    bounce_frame: Optional[int] = None,
    receiver_side: Optional[str] = None,
) -> bool:
    """Return True when the ball around `frame_idx` is actually being struck upward into a live return.

    Guards `detect_unreturned_winner()` against mistaking a deep baseline return lob for an
    unreturned baseline escape.
    """
    if contacts and bounce_frame is not None and receiver_side in ("A", "B"):
        if any(
            c.get("kind") == "paddle_hit"
            and c.get("team") == receiver_side
            and bounce_frame < int(c["frame_idx"]) <= frame_idx + max(2, round(0.12 * fps))
            for c in contacts
        ):
            return True

    # Also check image-space sustained rapid upward launch immediately after frame_idx
    pts = []
    for f in range(frame_idx, frame_idx + max(6, round(0.35 * fps)) + 1):
        row = frames.get(f)
        if not row:
            continue
        px = observed_pixel(row)
        if px is not None:
            pts.append((f, px))
    if len(pts) >= 4:
        dt = elapsed(frames, pts[0][0], pts[-1][0], fps)
        rise_px = pts[0][1][1] - pts[-1][1][1]
        if dt > 0.08 and rise_px >= 90.0 and (rise_px / dt) >= 220.0:
            # Verify strictly monotonic upward flight (not a bouncing ground arc)
            if all(q[1] <= p[1] + 4.0 for (_, p), (_, q) in zip(pts, pts[1:])):
                return True
    return False


def continuous_lob(frames, launch, serving, fps):
    """Reject a serve candidate at the apex of a single measured flight.

    A slow turn can look stationary on the ground projection even as the
    image follows a smooth arc. Look both ways in presentation time and
    require both receivers to remain up by the kitchen.
    """
    if fps <= 0:
        return False
    radius = max(4, round(.5*fps))
    first, last = launch-radius, launch+radius
    samples = []
    track_id = None
    heights = []
    for k in range(first, last+1):
        row = frames.get(k)
        if (not row or row.get("camera_cut") or row.get("discontinuity")
                or row.get("court_visible") is False or row.get("missing_rally")):
            return False
        p = observed_pixel(row)
        ball = row.get("ball") or {}
        if not p or ball.get("coast_frame") or ball.get("continuity_recovered"):
            return False
        if k == first:
            track_id = ball.get("track_id")
        if track_id is None or ball.get("track_id") != track_id:
            return False
        t = sample_time(row, k, fps)
        if samples and not 0 < t-samples[-1][0] <= 2.2/fps:
            return False
        samples.append((t, *p))
        receivers = []
        for player in row.get("players", ()):
            if player.get("is_coasting") or not player.get("court_ft"):
                continue
            depth = player["court_ft"][1] - CourtGeometry.NET_Y_FT
            if (depth > 0) == (serving == "B"):
                receivers.append(abs(depth))
            elif player.get("box"):
                heights.append(player["box"][3]-player["box"][1])
        if len(receivers) != 2 or max(receivers) > 12:
            return False
    if not heights or min(heights) <= 0:
        return False
    scale = float(np.median(heights))
    t, x, y = np.asarray(samples).T
    t = t-t[radius]
    if not np.isfinite([t, x, y]).all() or min(-t[0], t[-1]) < .21:
        return False
    if min(y[0], y[-1])-min(y) < .35*scale:
        return False
    vertical = np.polyfit(t, y, 2)
    if vertical[0] <= 0 or abs(vertical[1]/(2*vertical[0])) > .10:
        return False
    error = np.hypot(y-np.polyval(vertical, t), x-np.polyval(np.polyfit(t, x, 1), t))
    return bool(np.max(error) < .11*scale and np.mean(error) < .05*scale)
