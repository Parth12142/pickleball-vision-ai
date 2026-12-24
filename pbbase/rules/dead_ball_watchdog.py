"""General Dead-Ball Watchdog and Last-Hit Best-Guess Score Resolver.

Detects when a live rally genuinely transitions into a dead ball (net drops with
sideways/diminishing rolls, unreturned balls, or post-bounce off-court exits) by
combining:
  1. Adaptive rally shot-to-shot rhythm (from paddle hits + image-space net crossings),
  2. Image-space net-side confinement & ball energy decay (immune to 3D lift drift),
  3. Player disengagement cues (sustained reset, teammate paddle-tap/approach, standstill),
  4. Look-ahead live-play veto (never fires if cross-net play resumes afterward).

When an unresolved (REVIEW) rally has a confirmed dead ball, traces back through the
preceding frames to identify the last hitter and classify the terminal shot (NET_FAULT,
UNRETURNED_WINNER, DOUBLE_BOUNCE, or OUT_OF_BOUNDS), using symmetric behavioral
tie-breakers only on tight on-the-line calls when no next serve is available.
"""

from math import dist, hypot
from statistics import median
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from pbbase.court.homography import CourtGeometry
from pbbase.rules.general_scoring import court_team, outside_distance
from pbbase.rules.net_recovery import _net_section, net_projection
from pbbase.rules.player_state import player_states, teammate_reach
from pbbase.tracking.bounce_crops import direct
from pbbase.tracking.contacts import observed_contacts
from pbbase.tracking.timing import sample_time


def _raw_homography_matrix(court: Optional[Dict[str, Any]]) -> Optional[np.ndarray]:
    corners = (court or {}).get("corners_px")
    if not isinstance(corners, (list, tuple)) or len(corners) != 4:
        return None
    try:
        src = np.array(corners, dtype=np.float32)
        dst = np.array([[0.0, 0.0], [20.0, 0.0], [20.0, 44.0], [0.0, 44.0]], dtype=np.float32)
        return cv2.getPerspectiveTransform(src, dst)
    except Exception:
        return None


def _px_to_ground_ft(H: Optional[np.ndarray], px: Optional[Sequence[float]]) -> Optional[Tuple[float, float]]:
    if H is None or not px or len(px) < 2:
        return None
    v = H @ np.array([float(px[0]), float(px[1]), 1.0], dtype=np.float64)
    if abs(float(v[2])) <= 1e-6:
        return None
    return (float(v[0] / v[2]), float(v[1] / v[2]))


def _net_band_at(
    projection: Any,
    x_px: float,
    frames: Dict[int, Dict[str, Any]],
    start_f: int,
    end_f: int,
    court: Optional[Dict[str, Any]] = None,
) -> Optional[Tuple[float, float, float]]:
    """Return `(top_y, base_y, net_height)` in image pixels at column `x_px`."""
    if projection is not None:
        sec = _net_section(projection, x_px)
        if sec is not None and sec[1] > sec[0] + 12.0:
            return (float(sec[0]), float(sec[1]), float(sec[1] - sec[0]))
        ((lx, lb), (rx, rb)), ((_, lt), (_, rt)) = projection
        if rx > lx:
            r = max(0.0, min(1.0, (x_px - lx) / (rx - lx)))
            top = lt + r * (rt - lt)
            base = lb + r * (rb - lb)
            if base > top + 12.0:
                return (float(top), float(base), float(base - top))
    # Fallback 1: exact ground-plane net base from court corners_px homography
    corners = (court or {}).get("corners_px")
    if isinstance(corners, (list, tuple)) and len(corners) == 4:
        try:
            src = np.array([[0.0, 0.0], [20.0, 0.0], [20.0, 44.0], [0.0, 44.0]], dtype=np.float32)
            dst = np.array(corners, dtype=np.float32)
            H_inv = cv2.getPerspectiveTransform(src, dst)
            v_net = H_inv @ np.array([10.0, 22.0, 1.0], dtype=np.float64)
            v_far = H_inv @ np.array([10.0, 0.0, 1.0], dtype=np.float64)
            v_near = H_inv @ np.array([10.0, 44.0, 1.0], dtype=np.float64)
            if abs(float(v_net[2])) > 1e-6 and abs(float(v_far[2])) > 1e-6 and abs(float(v_near[2])) > 1e-6:
                base_y = float(v_net[1] / v_net[2])
                span_y = abs(float(v_near[1] / v_near[2]) - float(v_far[1] / v_far[2]))
                nh = max(25.0, 0.175 * span_y)
                return (base_y - nh, base_y, nh)
        except Exception:
            pass
    # Fallback 2: tracked player feet when neither net_projection nor corners_px is available
    net = CourtGeometry.NET_Y_FT
    far_ys, near_ys = [], []
    step = max(1, (end_f - start_f) // 25)
    for f in range(start_f, end_f + 1, step):
        row = frames.get(f) or {}
        for p in row.get("players", []):
            if p.get("is_coasting") or not p.get("court_ft") or not p.get("box") or len(p["box"]) < 4:
                continue
            fy = float(p["box"][3])
            if float(p["court_ft"][1]) < net:
                far_ys.append(fy)
            else:
                near_ys.append(fy)
    if far_ys and near_ys:
        mid = 0.5 * (float(median(far_ys)) + float(median(near_ys)))
        nh = max(30.0, 0.28 * abs(float(median(near_ys)) - float(median(far_ys))))
        return (mid - 0.5 * nh, mid + 0.5 * nh, nh)
    return None


def _image_crossings(
    obs: Sequence[Tuple[int, Tuple[float, float], Dict[str, Any]]],
    frames: Dict[int, Dict[str, Any]],
    fps: float,
    mid_y: Optional[float],
    margin_px: float = 20.0,
) -> List[Tuple[int, str]]:
    """Return de-blipped image-space court-half transitions `(frame_idx, side)`."""
    if mid_y is None:
        return []
    pts: List[Tuple[int, str]] = []
    for f, _, b in obs:
        px = b.get("pixel")
        if not px or len(px) < 2:
            continue
        py = float(px[1])
        if abs(py - mid_y) >= margin_px:
            pts.append((f, "A" if py > mid_y else "B"))
    cleaned: List[Tuple[int, str]] = []
    for i, (f_s, s_s) in enumerate(pts):
        if (0 < i < len(pts) - 1
                and pts[i - 1][1] == pts[i + 1][1] != s_s
                and sample_time(frames[pts[i + 1][0]], pts[i + 1][0], fps)
                - sample_time(frames[pts[i - 1][0]], pts[i - 1][0], fps) <= 0.25):
            continue
        cleaned.append((f_s, s_s))
    transitions: List[Tuple[int, str]] = []
    for f_s, s_s in cleaned:
        if not transitions or transitions[-1][1] != s_s:
            transitions.append((f_s, s_s))
    return transitions


def estimate_rally_shot_rhythm(
    obs: Sequence[Tuple[int, Tuple[float, float], Dict[str, Any]]],
    contacts: Sequence[Dict[str, Any]],
    frames: Dict[int, Dict[str, Any]],
    fps: float,
    mid_y: Optional[float],
    w_start: int,
    w_end: int,
) -> Dict[str, Any]:
    """Estimate the rally's active player-to-player shot interval and safe stall margin."""
    hit_frames = sorted({
        int(c["frame_idx"]) for c in contacts
        if c.get("kind") in ("paddle_hit", "paddle_contact")
        and c.get("verified") is not False
        and w_start <= int(c.get("frame_idx", -1)) <= w_end
        and int(c.get("frame_idx", -1)) in frames
    })
    crossings = _image_crossings(obs, frames, fps, mid_y)
    cross_frames = [f for f, _ in crossings[1:]]

    # Merge hits + image-space crossings, collapsing events within 0.22s into one exchange
    raw_events = sorted(set(hit_frames) | set(cross_frames))
    exchanges: List[int] = []
    for f in raw_events:
        if not exchanges or (sample_time(frames[f], f, fps) - sample_time(frames[exchanges[-1]], exchanges[-1], fps)) >= 0.22:
            exchanges.append(f)

    dts = [
        sample_time(frames[b], b, fps) - sample_time(frames[a], a, fps)
        for a, b in zip(exchanges, exchanges[1:])
        if 0.25 <= (sample_time(frames[b], b, fps) - sample_time(frames[a], a, fps)) <= 2.80
    ]
    med_dt = float(median(dts)) if len(dts) >= 2 else (dts[0] if len(dts) == 1 else 1.05)
    med_dt = max(0.55, min(1.80, med_dt))
    stall_margin_s = max(0.85, min(1.85, 1.35 * med_dt))
    return {
        "median_interval_s": round(med_dt, 3),
        "stall_margin_s": round(stall_margin_s, 3),
        "exchange_frames": exchanges,
    }


def detect_player_disengagement(
    frames: Dict[int, Dict[str, Any]],
    start_f: int,
    end_f: int,
    fps: float,
    *,
    ref_start: Optional[int] = None,
) -> Dict[str, Any]:
    """Check whether players genuinely disengaged after a candidate dead ball.

    Combines sustained group `reset`, explicit `teammate_reach`, leaning-in teammate
    paddle-tap approach (closing distance >= 2.0 ft to <= 3.8 ft), and all-player standstill.
    """
    if end_f < start_f or fps <= 0:
        return {
            "disengaged": False, "reset_frac": 0.0, "reset_frames": 0,
            "tap_team": None, "tap_frame": None, "standstill": False, "methods": [],
        }

    net = CourtGeometry.NET_Y_FT
    methods: List[str] = []

    # 1. Group reset state from player_states()
    ps = list(player_states(frames, start_f, end_f, fps))
    reset_frames = sum(1 for _, st in ps if st == "reset")
    reset_frac = (reset_frames / float(len(ps))) if ps else 0.0
    if reset_frames >= max(5, int(round(0.45 * fps))) and reset_frac >= 0.45:
        methods.append("group_reset")

    # 2. Explicit wrist/reach paddle-tap (existing teammate_reach helper)
    reach = teammate_reach(frames, start_f, end_f, fps)
    reach_team: Optional[str] = None
    reach_frame: Optional[int] = None
    if reach is not None:
        methods.append("teammate_reach")
        reach_frame = int(reach.get("frame_idx", start_f))
        pids = set(reach.get("player_ids") or ())
        row_r = frames.get(reach_frame) or {}
        ys = [
            float(p["court_ft"][1]) for p in row_r.get("players", [])
            if p.get("id") in pids and p.get("court_ft") and not p.get("is_coasting")
        ]
        if ys:
            reach_team = "A" if float(median(ys)) >= net else "B"

    # 3. Teammate paddle-tap / huddle approach by team (handles leaning-in taps at 2.5-3.8 ft)
    base_f = ref_start if (ref_start is not None and ref_start <= start_f) else start_f
    min_hold = max(2, int(round(0.16 * fps)))
    tap_info: Dict[str, Tuple[int, float, float]] = {}  # team -> (first_close_frame, min_dist, drop_ft)
    for team, pred in (("A", lambda y: y >= net), ("B", lambda y: y < net)):
        # Baseline separation right around rally end / last hit
        init_dists: List[float] = []
        for f in range(base_f, min(end_f, base_f + max(4, int(round(0.35 * fps)))) + 1):
            pls = [
                p["court_ft"] for p in (frames.get(f) or {}).get("players", [])
                if p.get("court_ft") and not p.get("is_coasting") and pred(float(p["court_ft"][1]))
            ]
            if len(pls) >= 2:
                init_dists.append(min(dist(pls[i], pls[j]) for i in range(len(pls)) for j in range(i + 1, len(pls))))
        init_d = float(median(init_dists)) if init_dists else None

        series: List[Tuple[int, float]] = []
        for f in range(start_f, end_f + 1):
            pls = [
                p["court_ft"] for p in (frames.get(f) or {}).get("players", [])
                if p.get("court_ft") and not p.get("is_coasting") and pred(float(p["court_ft"][1]))
            ]
            if len(pls) >= 2:
                d_val = min(dist(pls[i], pls[j]) for i in range(len(pls)) for j in range(i + 1, len(pls)))
                series.append((f, d_val))
        if len(series) < min_hold:
            continue

        min_f_t, min_d = min(series, key=lambda x: x[1])
        drop_ft = (init_d - min_d) if init_d is not None else 0.0
        close_run = 0
        first_close: Optional[int] = None
        sustained_close = False
        for f_s, d_s in series:
            if d_s <= 4.0:
                if close_run == 0:
                    first_close = f_s
                close_run += 1
                if close_run >= min_hold:
                    sustained_close = True
                    break
            else:
                close_run = 0
                first_close = None
        # Confirm either a tight huddle (<= 2.35 ft) or a deliberate partner approach (drop >= 2.0 ft to <= 3.75 ft)
        if sustained_close and ((min_d <= 2.35) or (min_d <= 3.75 and drop_ft >= 2.0)):
            tap_info[team] = (first_close if first_close is not None else min_f_t, round(min_d, 2), round(drop_ft, 2))

    tap_team: Optional[str] = None
    tap_frame: Optional[int] = None
    if len(tap_info) == 1:
        tap_team = next(iter(tap_info))
        tap_frame = tap_info[tap_team][0]
        methods.append(f"partner_tap_{tap_team}")
    elif len(tap_info) == 2:
        # Both teams approached; only credit one if it happened decisively earlier (within 1.3s of dead_start
        # and at least 0.75s before the other team drifted together).
        (t_a, _, _), (t_b, _, _) = tap_info["A"], tap_info["B"]
        dt_a = sample_time(frames[t_a], t_a, fps) - sample_time(frames[start_f], start_f, fps)
        dt_b = sample_time(frames[t_b], t_b, fps) - sample_time(frames[start_f], start_f, fps)
        if dt_a <= 1.35 and (dt_b - dt_a) >= 0.75:
            tap_team, tap_frame = "A", t_a
            methods.append("partner_tap_A")
        elif dt_b <= 1.35 and (dt_a - dt_b) >= 0.75:
            tap_team, tap_frame = "B", t_b
            methods.append("partner_tap_B")
        else:
            methods.append("both_teams_huddle")
    elif reach_team is not None:
        tap_team, tap_frame = reach_team, reach_frame

    # 4. All-player standstill (everyone stops moving athletically for >= 0.65s)
    standstill_frames = 0
    for f in range(start_f, end_f + 1):
        pls = [p for p in (frames.get(f) or {}).get("players", []) if not p.get("is_coasting")]
        if len(pls) >= 3:
            spds = [float(p.get("speed_mph") or 0.0) for p in pls]
            if float(median(spds)) <= 1.8 and max(spds) <= 4.5:
                standstill_frames += 1
    standstill = standstill_frames >= max(8, int(round(0.65 * fps)))
    if standstill:
        methods.append("all_standstill")

    return {
        "disengaged": bool(methods),
        "reset_frac": round(reset_frac, 3),
        "reset_frames": reset_frames,
        "tap_team": tap_team,
        "tap_frame": tap_frame,
        "tap_details": tap_info,
        "standstill": standstill,
        "methods": methods,
    }


def _lookahead_resumes_play(
    frames: Dict[int, Dict[str, Any]],
    contacts: Sequence[Dict[str, Any]],
    after_f: int,
    fps: float,
    mid_y: Optional[float],
) -> bool:
    """Return True if active back-and-forth cross-net play resumes shortly after `after_f`."""
    if not frames or fps <= 0:
        return False
    clip_end = max(frames)
    hi = min(clip_end, after_f + int(round(2.0 * fps)))
    if hi <= after_f + 2:
        return False
    hit_teams = {
        c.get("team") for c in contacts
        if c.get("kind") in ("paddle_hit", "paddle_contact")
        and c.get("verified") is not False
        and after_f < int(c.get("frame_idx", -1)) <= hi
        and c.get("team") in ("A", "B")
    }
    if len(hit_teams) >= 2:
        return True
    obs_after = [
        (f, tuple(b["court_ft"]), b) for f in range(after_f + 1, hi + 1)
        if direct(frames.get(f, {})) is not None and (b := frames[f].get("ball")) and b.get("court_ft")
    ]
    if len(_image_crossings(obs_after, frames, fps, mid_y)) >= 3:
        return True
    return False


def detect_dead_ball_stall(
    telemetry: Dict[str, Any],
    window: Tuple[int, int],
    frames: Dict[int, Dict[str, Any]],
    contacts: Sequence[Dict[str, Any]],
    fps: float,
    *,
    projection: Any = None,
) -> Optional[Dict[str, Any]]:
    """Detect a confirmed dead-ball tail inside `window` using shot rhythm, ball decay, and player reset.

    Mode 1 (`in_frame_stall`): Ball stays low/below the net tape with no cross-net return past
      the rally's rhythm margin while losing energy (low speed/small passive hops/rolls) and
      players disengage.
    Mode 2 (`post_bounce_exit`): Ball bounces near/inside a court line, then exits past the court
      boundary without returning while players immediately disengage/paddle-tap.
    """
    w_start, w_end = int(window[0]), int(window[1])
    if not frames or fps <= 0 or w_end <= w_start:
        return None
    if projection is None:
        projection = net_projection(telemetry)

    obs: List[Tuple[int, Tuple[float, float], Dict[str, Any]]] = []
    for f in range(w_start, w_end + 1):
        row = frames.get(f)
        if not row or direct(row) is None:
            continue
        b = row.get("ball") or {}
        if b.get("court_ft"):
            obs.append((f, (float(b["court_ft"][0]), float(b["court_ft"][1])), b))
    if len(obs) < 6:
        return None

    # Require actual rally duration before scanning for a dead-ball tail
    if sample_time(frames[obs[-1][0]], obs[-1][0], fps) - sample_time(frames[w_start], w_start, fps) < 0.80:
        return None

    # Reference net band at horizontal median of observed ball
    obs_xs = [float(b["pixel"][0]) for _, _, b in obs if b.get("pixel")]
    ref_x = float(median(obs_xs)) if obs_xs else 640.0
    net_band = _net_band_at(projection, ref_x, frames, w_start, w_end, court=telemetry.get("court"))
    mid_y = (0.5 * (net_band[0] + net_band[1])) if net_band else None

    if _lookahead_resumes_play(frames, contacts, w_end, fps, mid_y):
        return None

    rhythm = estimate_rally_shot_rhythm(obs, contacts, frames, fps, mid_y, w_start, w_end)
    stall_margin_s = rhythm["stall_margin_s"]

    # Reject if a camera cut or missing court interrupts the terminal sequence
    clip_end = max(frames)
    dis_hi = min(clip_end, w_end + int(round(1.6 * fps)))

    # --- Mode 1: In-frame low/decaying dead ball (e.g., net drop + bounce/roll along floor) ---
    if net_band is not None:
        last_obs_f = obs[-1][0]
        last_t = sample_time(frames[last_obs_f], last_obs_f, fps)
        # Scan candidate dead-ball start points inside the final 4.0s of the window (earliest valid start wins)
        best_start_idx: Optional[int] = None
        for idx in range(len(obs) - 5):
            f0 = obs[idx][0]
            t0 = sample_time(frames[f0], f0, fps)
            if t0 - sample_time(frames[w_start], w_start, fps) < 0.45:
                continue
            dt_tail = last_t - t0
            if dt_tail > 4.0 or dt_tail < 0.65:
                continue
            tail = obs[idx:]
            if len(tail) < max(6, int(round(0.45 * fps))):
                continue
            # Check for camera cuts or big tracking jumps inside the dead tail
            if any(
                frames.get(k, {}).get("camera_cut") or frames.get(k, {}).get("court_visible") is False
                for k in range(f0, last_obs_f + 1)
            ):
                continue
            # A dead ball can NEVER start at or before a verified paddle hit!
            if any(
                c.get("kind") in ("paddle_hit", "paddle_contact")
                and c.get("verified") is not False
                and f0 <= int(c.get("frame_idx", -1)) <= last_obs_f
                for c in contacts
            ):
                continue
            # Image-space checks: ball stays low (below net tape - 0.10*nh), never launches back over the net!
            tail_pxs = [(f, b["pixel"], b) for f, _, b in tail if b.get("pixel")]
            if len(tail_pxs) < 6:
                continue
            # The start of the dead tail itself must already be slow/post-impact (never grab a fast
            # 40-60 mph live strike just because 30 slow rolling frames follow it!).
            head_spds = [float(b["speed_mph"]) for _, _, b in tail_pxs[:4] if b.get("speed_mph") is not None]
            if head_spds and (max(head_spds) > 26.0 or float(median(head_spds)) > 18.0):
                continue
            band_local = _net_band_at(projection, float(tail_pxs[0][1][0]), frames, w_start, w_end, court=telemetry.get("court")) or net_band
            top_y, base_y, nh = band_local
            pys = [float(p[1]) for _, p, _ in tail_pxs]
            # Must stay below net tape (never a high lob or cross-net drive!)
            if min(pys) < top_y - 0.10 * nh:
                continue
            # Check no cross-net flight or sharp upward paddle drive in pixel Y
            cross_in_tail = _image_crossings(tail, frames, fps, mid_y, margin_px=max(18.0, 0.28 * nh))
            if len(cross_in_tail) >= 3:
                continue
            # Check energy decay: sustained low speed (mph AND pixel step)
            spds = sorted(float(b["speed_mph"]) for _, _, b in tail_pxs if b.get("speed_mph") is not None)
            med_spd = float(median(spds)) if spds else 0.0
            p85_spd = spds[min(len(spds) - 1, int(0.85 * len(spds)))] if spds else 0.0
            px_steps = [
                hypot(q[0] - p[0], q[1] - p[1]) / max(1e-3, (sample_time(frames[g], g, fps) - sample_time(frames[f], f, fps)) * nh)
                for (f, p, _), (g, q, _) in zip(tail_pxs, tail_pxs[1:])
                if 0.0 < sample_time(frames[g], g, fps) - sample_time(frames[f], f, fps) <= 0.25
            ]
            med_px_spd = float(median(px_steps)) if px_steps else 0.0
            # Require genuinely low/decaying ball energy (never a fast volley or drive!)
            if med_spd > 13.5 or p85_spd > 21.0 or med_px_spd > 3.2:
                continue
            # Also require vertical oscillation stays small/confined (passive bounces/rolling, not big hits)
            # Exclude first 3 frames in case dead_start is the exact drop touchdown
            settled_pys = pys[min(3, len(pys) - 1):]
            if settled_pys and (max(settled_pys) - min(settled_pys)) > 1.25 * nh:
                continue
            # Rhythm threshold: either >= stall_margin_s, OR >= 0.70s if ball is super slow (<= 10.5 mph)
            req_dur = 0.70 if (med_spd <= 10.5 and p85_spd <= 16.5) else stall_margin_s
            if dt_tail < req_dur:
                continue
            # Must have genuine player disengagement across [f0, dis_hi]
            ref_pre = max(w_start, f0 - int(round(0.60 * fps)))
            dis = detect_player_disengagement(frames, f0, dis_hi, fps, ref_start=ref_pre)
            if not dis["disengaged"]:
                continue
            best_start_idx = idx
            break

        if best_start_idx is not None:
            dead_f = obs[best_start_idx][0]
            tail_sub = obs[best_start_idx:]
            spds_sub = [float(b["speed_mph"]) for _, _, b in tail_sub if b.get("speed_mph") is not None]
            ref_pre = max(w_start, dead_f - int(round(0.60 * fps)))
            dis = detect_player_disengagement(frames, dead_f, dis_hi, fps, ref_start=ref_pre)
            return {
                "mode": "in_frame_stall",
                "dead_start": int(dead_f),
                "tail_end": int(w_end),
                "rhythm": rhythm,
                "disengagement": dis,
                "median_speed_mph": round(float(median(spds_sub)), 2) if spds_sub else 0.0,
                "duration_s": round(last_t - sample_time(frames[dead_f], dead_f, fps), 3),
            }

    # --- Mode 2: Terminal bounce followed by off-court exit & immediate player disengagement ---
    bounces = sorted(
        (b for b in telemetry.get("bounces", [])
         if b.get("is_ground_bounce", True) and b.get("court_ft")
         and w_start <= int(b["frame_idx"]) <= w_end and int(b["frame_idx"]) in frames),
        key=lambda b: int(b["frame_idx"]),
    )
    if bounces:
        last_b = bounces[-1]
        bf = int(last_b["frame_idx"])
        last_f, last_pt, last_ball = obs[-1]
        dt_b_end = sample_time(frames[last_f], last_f, fps) - sample_time(frames[bf], bf, fps)
        if 0.0 <= dt_b_end <= 0.90:
            H = _raw_homography_matrix(telemetry.get("court"))
            end_gft = _px_to_ground_ft(H, last_ball.get("pixel")) or last_pt
            exited_out = (outside_distance(end_gft) >= 1.5 or outside_distance(last_pt) >= 2.0)
            # Confirm ball disappeared or slowed after exiting (e.g., end of clip or post-exit dead roll)
            next_obs_after = next(
                (f for f in range(w_end + 1, min(clip_end, w_end + int(round(2.0 * fps))) + 1)
                 if direct(frames.get(f, {})) is not None),
                None,
            )
            post_gap = (
                (sample_time(frames[next_obs_after], next_obs_after, fps) - sample_time(frames[last_f], last_f, fps))
                if next_obs_after is not None
                else (sample_time(frames[clip_end], clip_end, fps) - sample_time(frames[last_f], last_f, fps))
            )
            # Confirm no return crossing after bf
            post_b_obs = [o for o in obs if o[0] >= bf]
            cross_post = _image_crossings(post_b_obs, frames, fps, mid_y)
            no_return_after_b = len(cross_post) <= 1 and not any(
                c.get("kind") in ("paddle_hit", "paddle_contact")
                and c.get("verified") is not False
                and bf < int(c.get("frame_idx", -1)) <= w_end
                for c in contacts
            )
            if exited_out and no_return_after_b and (post_gap >= 0.40 or w_end >= clip_end - 2):
                ref_pre = max(w_start, bf - int(round(0.60 * fps)))
                dis = detect_player_disengagement(frames, bf, dis_hi, fps, ref_start=ref_pre)
                if dis["disengaged"]:
                    return {
                        "mode": "post_bounce_exit",
                        "dead_start": int(last_f),
                        "bounce_frame": int(bf),
                        "tail_end": int(w_end),
                        "rhythm": rhythm,
                        "disengagement": dis,
                        "median_speed_mph": round(float(last_ball.get("speed_mph") or 0.0), 2),
                        "duration_s": round(dt_b_end, 3),
                    }

    return None


def _find_last_hitter(
    obs: Sequence[Tuple[int, Tuple[float, float], Dict[str, Any]]],
    contacts: Sequence[Dict[str, Any]],
    frames: Dict[int, Dict[str, Any]],
    fps: float,
    w_start: int,
    dead_start: int,
    projection: Any,
    court: Optional[Dict[str, Any]] = None,
) -> Tuple[Optional[str], Optional[int], str]:
    """Trace backward from `dead_start` to identify `(last_team, last_hit_frame, method)`."""
    t_dead = sample_time(frames[dead_start], dead_start, fps)
    lo_f = max(w_start, dead_start - int(round(2.6 * fps)))

    # 1. Check verified paddle hits before dead_start
    prior_hits = [
        c for c in contacts
        if c.get("kind") in ("paddle_hit", "paddle_contact")
        and c.get("verified") is not False
        and lo_f <= int(c.get("frame_idx", -1)) <= dead_start
        and c.get("team") in ("A", "B")
        and int(c.get("frame_idx", -1)) in frames
    ]
    prior_hits.sort(key=lambda c: int(c["frame_idx"]))

    pre_obs = [(f, pt, b) for f, pt, b in obs if lo_f <= f <= dead_start and b.get("pixel")]
    if not pre_obs:
        if prior_hits:
            h = prior_hits[-1]
            return h["team"], int(h["frame_idx"]), "paddle_hit"
        return None, None, "none"

    net = CourtGeometry.NET_Y_FT
    ref_x = float(median([float(b["pixel"][0]) for _, _, b in pre_obs]))
    band = _net_band_at(projection, ref_x, frames, w_start, dead_start, court=court)

    def _unrecorded_opponent_hit_after(hit_f: int, hit_team: str) -> Optional[int]:
        """Guard against a missed opponent paddle hit between `hit_f` and `dead_start`."""
        opp = "B" if hit_team == "A" else "A"
        seg = [(f, b["pixel"]) for f, _, b in pre_obs if hit_f < f <= dead_start]
        if len(seg) < 5 or band is None:
            return None
        top_y, base_y, nh = band
        for i in range(2, len(seg) - 2):
            f_c, (cx, cy) = seg[i]
            # Must be clearly on opponent's image side
            if opp == "B" and cy > top_y + 0.10 * nh:
                continue
            if opp == "A" and cy < base_y - 0.10 * nh:
                continue
            dy_in = cy - seg[i - 2][1][1]
            dy_out = seg[i + 2][1][1] - cy
            # Sharp vertical reversal back toward the net away from opponent!
            reversed_back = (
                (opp == "B" and dy_in < -0.18 * nh and dy_out > 0.22 * nh)
                or (opp == "A" and dy_in > 0.18 * nh and dy_out < -0.22 * nh)
            )
            if not reversed_back:
                continue
            # Check an opponent player box is right at the reversal
            for p in (frames.get(f_c) or {}).get("players", []):
                box = p.get("box")
                cft = p.get("court_ft")
                if not box or not cft or p.get("is_coasting"):
                    continue
                p_team = "A" if float(cft[1]) >= net else "B"
                if p_team != opp:
                    continue
                l, t_b, r, b_b = box
                bh = max(1.0, b_b - t_b)
                if l - 0.45 * bh <= cx <= r + 0.45 * bh and t_b - 0.30 * bh <= cy <= b_b + 0.25 * bh:
                    return f_c
        return None

    if prior_hits:
        last_h = prior_hits[-1]
        hf = int(last_h["frame_idx"])
        ht = str(last_h["team"])
        if t_dead - sample_time(frames[hf], hf, fps) <= 2.3:
            opp_hit = _unrecorded_opponent_hit_after(hf, ht)
            if opp_hit is not None:
                return ("B" if ht == "A" else "A"), opp_hit, "pixel_reversal_override"
            return ht, hf, "paddle_hit"

    # 2. Fallback: trace approach leg backward in image space to nearest player
    seg = [(f, b["pixel"]) for f, _, b in pre_obs[-min(len(pre_obs), int(round(1.6 * fps))):]]
    if len(seg) >= 4 and band is not None:
        top_y, base_y, nh = band
        # Look for the latest pixel velocity turnaround near a player before dead_start
        for i in range(len(seg) - 3, 0, -1):
            f_c, (cx, cy) = seg[i]
            if t_dead - sample_time(frames[f_c], f_c, fps) < 0.12:
                continue
            for p in (frames.get(f_c) or {}).get("players", []):
                box = p.get("box")
                cft = p.get("court_ft")
                if not box or not cft or p.get("is_coasting"):
                    continue
                l, t_b, r, b_b = box
                bh = max(1.0, b_b - t_b)
                if l - 0.35 * bh <= cx <= r + 0.35 * bh and t_b - 0.25 * bh <= cy <= b_b + 0.20 * bh:
                    p_team = "A" if float(cft[1]) >= net else "B"
                    # Confirm ball actually traveled away from this player toward dead_start
                    end_py = seg[-1][1][1]
                    if (p_team == "A" and cy >= base_y - 0.15 * nh) or (p_team == "B" and cy <= top_y + 0.25 * nh):
                        if abs(end_py - cy) >= 0.20 * nh or hypot(seg[-1][1][0] - cx, end_py - cy) >= 0.35 * nh:
                            return p_team, f_c, "pixel_player_origin"

    return None, None, "none"


def resolve_dead_ball_outcome(
    telemetry: Dict[str, Any],
    window: Tuple[int, int],
    frames: Dict[int, Dict[str, Any]],
    contacts: Sequence[Dict[str, Any]],
    fps: float,
    *,
    dead_info: Optional[Dict[str, Any]] = None,
    projection: Any = None,
) -> Optional[Dict[str, Any]]:
    """Resolve an unresolved rally's outcome using the Dead-Ball Watchdog + Last-Hit Backtracker.

    Returns `{frame_idx, winner_team, reason, basis, dead_ball_watchdog, dead_ball_start, best_guess}`
    or None if no dead ball or no defensible attribution exists.
    """
    w_start, w_end = int(window[0]), int(window[1])
    if projection is None:
        projection = net_projection(telemetry)
    if dead_info is None:
        dead_info = detect_dead_ball_stall(telemetry, window, frames, contacts, fps, projection=projection)
    if dead_info is None:
        return None

    dead_start = int(dead_info["dead_start"])
    mode = dead_info["mode"]
    dis = dead_info["disengagement"]

    obs: List[Tuple[int, Tuple[float, float], Dict[str, Any]]] = []
    for f in range(w_start, w_end + 1):
        row = frames.get(f)
        if not row or direct(row) is None:
            continue
        b = row.get("ball") or {}
        if b.get("court_ft"):
            obs.append((f, (float(b["court_ft"][0]), float(b["court_ft"][1])), b))
    if not obs:
        return None

    last_team, last_hit_f, hit_method = _find_last_hitter(
        obs, contacts, frames, fps, w_start, dead_start, projection, court=telemetry.get("court")
    )
    if last_team not in ("A", "B") or last_hit_f is None:
        return None

    opponent = "B" if last_team == "A" else "A"
    H = _raw_homography_matrix(telemetry.get("court"))

    bounces = sorted(
        (b for b in telemetry.get("bounces", [])
         if b.get("is_ground_bounce", True) and b.get("court_ft")
         and last_hit_f < int(b["frame_idx"]) <= w_end and int(b["frame_idx"]) in frames),
        key=lambda b: int(b["frame_idx"]),
    )

    shot_px = [(f, b["pixel"], b) for f, _, b in obs if last_hit_f <= f <= w_end and b.get("pixel")]
    if not shot_px:
        return None

    ref_x = float(median([float(p[0]) for _, p, _ in shot_px]))
    band = _net_band_at(projection, ref_x, frames, w_start, w_end, court=telemetry.get("court"))

    # Helper to compute ground-plane court coordinate of a bounce (avoiding 3D lift drift!)
    def _bounce_gft(b: Dict[str, Any]) -> Tuple[float, float]:
        g = _px_to_ground_ft(H, b.get("pixel"))
        return g if g is not None else (float(b["court_ft"][0]), float(b["court_ft"][1]))

    # --- Case 1: NET_FAULT (In-frame dead ball that failed to clear the net into opponent play) ---
    if mode == "in_frame_stall" and band is not None:
        top_y, base_y, nh = band
        pre_dead = [(f, p) for f, p, _ in shot_px if f <= dead_start]
        dead_tail = [(f, p) for f, p, _ in shot_px if f >= dead_start]
        if pre_dead and dead_tail:
            min_pre_y = min(float(p[1]) for _, p in pre_dead)
            dead_ys = [float(p[1]) for _, p in dead_tail]
            # Check if any bounce happened deep on opponent's court (would be UNRETURNED/OUT, not NET_FAULT)
            opp_deep_bounce = any(
                (opponent == "B" and _bounce_gft(b)[1] < 16.0)
                or (opponent == "A" and _bounce_gft(b)[1] > 28.0)
                for b in bounces
            )

            if last_team == "A" and not opp_deep_bounce:
                # Near-side hit -> went up toward net, NEVER flew deep into far court, dropped/rolled on near side
                approached_net = min_pre_y <= base_y + 0.15 * nh
                never_cleared_far = min_pre_y >= top_y - 0.35 * nh
                settled_dead_ys = dead_ys[min(3, len(dead_ys) - 1):]
                stayed_near = (
                    min(dead_ys) >= top_y - 0.12 * nh
                    and min(settled_dead_ys) >= top_y + 0.12 * nh
                    and max(dead_ys) >= base_y - 0.30 * nh
                    and dead_ys[-1] >= dead_ys[0] - 0.12 * nh
                )
                if approached_net and never_cleared_far and stayed_near:
                    # Event frame = net peak/drop apex or dead_start (within 0.45s before dead_start)
                    apex_f = min(pre_dead, key=lambda x: x[1][1])[0]
                    ev_f = dead_start if (dead_start - apex_f > int(round(0.45 * fps))) else apex_f
                    return {
                        "frame_idx": int(ev_f),
                        "winner_team": "B",
                        "reason": "NET_FAULT",
                        "basis": (
                            f"Dead ball detected ({dead_info['duration_s']:.1f}s slow/rolling, "
                            f"{', '.join(dis['methods'])}): Team A hit at f.{last_hit_f} "
                            f"dropped at the net (f.{ev_f}) with no return."
                        ),
                        "dead_ball_watchdog": True,
                        "dead_ball_start": int(dead_start),
                        "best_guess": False,
                    }

            if last_team == "B" and not opp_deep_bounce:
                # Far-side hit -> dropped at net mesh/foot without reaching near court (A's active area)
                reached_net = any(float(p[1]) >= top_y - 0.15 * nh for _, p in pre_dead)
                never_reached_near = max(dead_ys) <= base_y + 0.25 * nh and min(dead_ys) >= top_y - 0.12 * nh
                if reached_net and never_reached_near:
                    return {
                        "frame_idx": int(dead_start),
                        "winner_team": "A",
                        "reason": "NET_FAULT",
                        "basis": (
                            f"Dead ball detected ({dead_info['duration_s']:.1f}s slow/rolling, "
                            f"{', '.join(dis['methods'])}): Team B hit at f.{last_hit_f} "
                            f"stalled at the net (f.{dead_start}) with no return."
                        ),
                        "dead_ball_watchdog": True,
                        "dead_ball_start": int(dead_start),
                        "best_guess": False,
                    }

    # --- Case 2 & 3: Shot crossed net onto opponent's half (check ground bounce & landing) ---
    # For in-frame slow stalls, ignore ambiguous net-foot bounces (within 3 ft of y=22) so a ball
    # dropping at the net foot is never misclassified as an unreturned winner on the opponent's half.
    opp_bounces = [
        b for b in bounces
        if court_team(_bounce_gft(b)) == opponent
        and (mode != "in_frame_stall" or abs(_bounce_gft(b)[1] - CourtGeometry.NET_Y_FT) >= 3.0)
    ]
    if opp_bounces:
        first_b = opp_bounces[0]
        bf = int(first_b["frame_idx"])
        gft = _bounce_gft(first_b)
        out_d = outside_distance(gft)

        # 2a. Clearly IN-BOUNDS bounce on opponent's half, followed by dead ball / unreturned exit -> winner!
        if out_d <= 0.0:
            reason = "DOUBLE_BOUNCE" if len(opp_bounces) >= 2 else "UNRETURNED_WINNER"
            ev_f = int(opp_bounces[1]["frame_idx"]) if len(opp_bounces) >= 2 else int(dead_start)
            return {
                "frame_idx": ev_f,
                "winner_team": last_team,
                "reason": reason,
                "basis": (
                    f"Dead ball detected ({', '.join(dis['methods'])}): Team {last_team}'s shot "
                    f"(f.{last_hit_f}) bounced in bounds on Team {opponent}'s side at f.{bf} "
                    f"({gft[0]:.1f}, {gft[1]:.1f} ft) and went unreturned."
                ),
                "dead_ball_watchdog": True,
                "dead_ball_start": int(dead_start),
                "best_guess": False,
            }

        # 2b. Clearly OUT-OF-BOUNDS bounce on opponent's half (>= 0.55 ft out) -> OUT_OF_BOUNDS!
        if out_d >= 0.55:
            return {
                "frame_idx": bf,
                "winner_team": opponent,
                "reason": "OUT_OF_BOUNDS",
                "basis": (
                    f"Dead ball detected ({', '.join(dis['methods'])}): Team {last_team}'s shot "
                    f"(f.{last_hit_f}) landed {out_d:.2f} ft out at f.{bf} "
                    f"({gft[0]:.1f}, {gft[1]:.1f} ft)."
                ),
                "dead_ball_watchdog": True,
                "dead_ball_start": int(dead_start),
                "best_guess": False,
            }

        # 2c. Borderline / on-the-line dead ball (0 < out_d < 0.55 ft): Best-Guess using symmetric
        #     winner-side paddle-tap cue (only when ONE team immediately celebrated/tapped paddles!).
        tap_team = dis.get("tap_team")
        if tap_team == last_team:
            return {
                "frame_idx": int(dead_start),
                "winner_team": last_team,
                "reason": "UNRETURNED_WINNER",
                "basis": (
                    f"Best-guess dead ball (line margin +{out_d:.2f} ft at f.{bf}, "
                    f"Team {last_team} partner tap at f.{dis.get('tap_frame')}): "
                    f"Team {last_team}'s shot (f.{last_hit_f}) went unreturned."
                ),
                "dead_ball_watchdog": True,
                "dead_ball_start": int(dead_start),
                "best_guess": True,
            }
        if tap_team == opponent:
            return {
                "frame_idx": bf,
                "winner_team": opponent,
                "reason": "OUT_OF_BOUNDS",
                "basis": (
                    f"Best-guess dead ball (line margin +{out_d:.2f} ft at f.{bf}, "
                    f"Team {opponent} partner tap at f.{dis.get('tap_frame')}): "
                    f"Team {last_team}'s shot (f.{last_hit_f}) landed out."
                ),
                "dead_ball_watchdog": True,
                "dead_ball_start": int(dead_start),
                "best_guess": True,
            }

    return None
