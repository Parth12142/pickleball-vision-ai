"""Post-pass ball tracking continuity recovery across short dropouts and fast shots.

Searches short tracking outages (<= 0.60s) in a single sequential forward video
pass using zoomed neural patch detection plus color-motion continuity. Only
kinematically consistent visual observations are accepted; interpolated chords
are never written as detections.
"""

from math import dist, hypot
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from pbbase.court.homography import CourtCalibrator
from pbbase.tracking.ball_trajectory import BallTrajectoryTracker
from pbbase.tracking.bounce_replay import _ball_color, _moving_ball_colors
from pbbase.tracking.tiled_gap_search import (
    bidirectional_roi_for_frame,
    build_temporal_background,
    detect_patch_zoomed,
    estimate_hidden_vertex,
    extract_temporal_fg_blobs,
    post_gap_velocity,
    recover_open_track_tails,
    temporal_foreground_map,
)
from pbbase.tracking.timing import observed_pixel, stream_times


def classify_bidirectional_occlusion(
    ids: List[int],
    gap_index: int,
    frames: Dict[int, Dict[str, Any]],
    measured: Dict[int, Tuple[Tuple[float, float], float]],
    times: Dict[int, float],
    diameter: float,
    *,
    max_gap_s: float = 0.30,
    net_projection: Optional[Tuple[Any, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Classify a missing interval between measured frames using bidirectional physics.

    Requires at least 3 measured observations on both sides of the gap and tight
    agreement between independently extrapolated forward and backward gravity arcs
    at every hidden frame. Hidden frames are never added as observations.

    Returns a classification dict (`kind`: `"player_body"` or `"net_tape"`) when
    a visible physical obstruction covers the entire hidden path, or `None` when
    the gap remains unexplained.
    """
    if gap_index < 2 or gap_index + 3 >= len(ids):
        return None
    left, right = ids[gap_index], ids[gap_index + 1]
    gap_dt = times[right] - times[left]
    if not (0.0 < gap_dt <= max_gap_s):
        return None
    before = ids[gap_index - 2 : gap_index + 1]
    after = ids[gap_index + 1 : gap_index + 4]
    if any(not (0.025 <= times[part[-1]] - times[part[0]] <= 0.18) for part in (before, after)):
        return None

    # Local weak-perspective gravity (px/s^2) scaled by apparent ball diameter (~0.24 ft)
    g_px = 32.174 * float(diameter) / 0.24

    def _extrapolate(part: List[int]):
        t = np.array([times[j] - times[left] for j in part], dtype=float)
        xy = np.array([measured[j][0] for j in part], dtype=float)
        xy[:, 1] -= 0.5 * g_px * t * t
        v, p = np.polyfit(t, xy, 1)
        return lambda s: p + v * s + np.array([0.0, 0.5 * g_px * s * s])

    forward = _extrapolate(before)
    backward = _extrapolate(after)

    agree_tol = max(1.3 * diameter, (1.45 if gap_dt > 0.20 else 1.3) * diameter)
    max_agree_px = 0.0
    common_players: Optional[set] = None
    all_in_net_band = bool(net_projection and gap_dt <= 0.16)

    net_bottom = net_top = None
    if all_in_net_band:
        try:
            ((nlx, nby_l), (nrx, nby_r)), ((_, nty_l), (_, nty_r)) = net_projection
            if nrx > nlx:
                net_bottom = (nlx, nby_l, nrx, nby_r)
                net_top = (nty_l, nty_r)
            else:
                all_in_net_band = False
        except Exception:
            all_in_net_band = False

    hidden_count = 0
    for j in range(left, right + 1):
        if j not in times or j not in frames:
            return None
        if frames[j].get("camera_cut") or frames[j].get("court_visible") is False:
            return None
        dt = times[j] - times[left]
        a, b = forward(dt), backward(dt)
        gap_err = dist(a, b)
        if gap_err > agree_tol:
            return None
        max_agree_px = max(max_agree_px, gap_err)
        if j in (left, right):
            continue
        hidden_count += 1

        covering = set()
        for pl in frames[j].get("players", []):
            box = pl.get("box")
            if not box or pl.get("is_coasting") or pl.get("id") is None:
                continue
            x, y, u, v = box
            bh = v - y
            if all(x < px < u and y + 0.10 * bh < py < v - 0.16 * bh for px, py in (a, b)):
                covering.add(pl["id"])
        common_players = covering if common_players is None else (common_players & covering)

        if all_in_net_band and net_bottom is not None and net_top is not None:
            nlx, nby_l, nrx, nby_r = net_bottom
            nty_l, nty_r = net_top
            for px, py in (a, b):
                if not (nlx <= px <= nrx):
                    all_in_net_band = False
                    break
                frac = (px - nlx) / (nrx - nlx)
                by = nby_l + frac * (nby_r - nby_l)
                ty = nty_l + frac * (nty_r - nty_l)
                nh = max(6.0, by - ty)
                if not (ty - 0.12 * nh <= py <= by + 0.12 * nh):
                    all_in_net_band = False
                    break

    if hidden_count == 0:
        return None
    if common_players:
        return {
            "span": [left, right],
            "kind": "player_body",
            "player_ids": sorted(common_players),
            "duration_s": round(gap_dt, 4),
            "max_agreement_px": round(max_agree_px, 2),
        }
    if all_in_net_band:
        return {
            "span": [left, right],
            "kind": "net_tape",
            "player_ids": [],
            "duration_s": round(gap_dt, 4),
            "max_agreement_px": round(max_agree_px, 2),
        }
    return None


def _observed_anchors(stream: List[Dict[str, Any]]) -> List[Tuple[int, Tuple[float, float]]]:
    """Return frames with genuine non-interpolated ball centers."""
    anchors: List[Tuple[int, Tuple[float, float]]] = []
    for idx, row in enumerate(stream):
        px = observed_pixel(row)
        if px is not None:
            anchors.append((idx, px))
    return anchors


def _chord_deviation(
    pt: Tuple[float, float],
    a: Tuple[float, float],
    b: Tuple[float, float],
    frac: float,
) -> Tuple[float, float, float]:
    """Return (dist_to_interp, perp_dist_to_chord, proj_frac_along_chord)."""
    ex = a[0] + frac * (b[0] - a[0])
    ey = a[1] + frac * (b[1] - a[1])
    d_interp = dist(pt, (ex, ey))
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = hypot(dx, dy)
    if length < 1e-3:
        return d_interp, d_interp, 0.5
    ux, uy = dx / length, dy / length
    rx, ry = pt[0] - a[0], pt[1] - a[1]
    proj = (rx * ux + ry * uy) / length
    perp = abs(rx * (-uy) + ry * ux)
    return d_interp, perp, proj


def _select_kinematic_chain(
    left_frame: int,
    left_pt: Tuple[float, float],
    right_frame: int,
    right_pt: Tuple[float, float],
    candidates_by_frame: Dict[int, List[Dict[str, Any]]],
    times: List[float],
    scale: float,
    left_vel: Optional[Tuple[float, float]] = None,
    right_vel: Optional[Tuple[float, float]] = None,
    *,
    allow_player_turn: bool = False,
) -> List[Tuple[int, Dict[str, Any]]]:
    """Select the smoothest physically valid chain of observations inside a gap.

    Uses dynamic programming over (frame, candidate) pairs from left_frame to
    right_frame. Neural patch detections can follow curved/rebounding flights;
    pure color-motion spots must stay tightly aligned with the trajectory.
    """
    frames = sorted(f for f in candidates_by_frame if left_frame < f < right_frame and candidates_by_frame[f])
    if not frames:
        return []

    chord_len = dist(left_pt, right_pt)
    gap_dt = max(1e-3, times[right_frame] - times[left_frame])
    max_speed_30 = 82.0 * scale

    # Build node list: node 0 is start anchor, node -1 is end anchor
    nodes: List[Dict[str, Any]] = [
        {"frame": left_frame, "pt": left_pt, "kind": "anchor", "conf": 1.0, "box": None}
    ]
    for f in frames:
        frac = (times[f] - times[left_frame]) / gap_dt
        for cand in candidates_by_frame[f]:
            pt = cand["pt"]
            d_interp, perp, proj = _chord_deviation(pt, left_pt, right_pt, frac)
            if cand["kind"] in ("color", "temporal_fg"):
                if allow_player_turn:
                    continue
                # Non-neural motion spots must stay inside a tight physical tube around the chord
                # (with modest downward/upward arc slack for gravity).
                max_perp = max(24.0 * scale, 0.22 * chord_len)
                max_interp = max(48.0 * scale, 0.38 * chord_len)
                if perp > max_perp or d_interp > max_interp or not (-0.18 <= proj <= 1.18):
                    continue
            else:
                # Neural crop detections allow larger arc/bounce excursions, unless
                # the gap endpoints are nearly stationary (e.g. server holding ball).
                if allow_player_turn:
                    max_excursion = max(220.0 * scale, 1.45 * chord_len + 80.0 * scale)
                else:
                    max_excursion = (
                        35.0 * scale
                        if chord_len < 15.0 * scale
                        else max(115.0 * scale, 0.85 * chord_len + 55.0 * scale)
                    )
                if d_interp > max_excursion:
                    continue
            nodes.append(
                {
                    "frame": f,
                    "pt": pt,
                    "kind": cand["kind"],
                    "conf": float(cand["conf"]),
                    "box": cand.get("box"),
                }
            )
    end_idx = len(nodes)
    nodes.append({"frame": right_frame, "pt": right_pt, "kind": "anchor", "conf": 1.0, "box": None})

    if len(nodes) <= 2:
        return []

    max_edge_dt = 0.55 if allow_player_turn else 0.36

    def _edge_vel(i: int, j: int) -> Optional[Tuple[float, float]]:
        dt = times[nodes[j]["frame"]] - times[nodes[i]["frame"]]
        if not (0.001 < dt <= max_edge_dt):
            return None
        steps = dt * 30.0
        vx = (nodes[j]["pt"][0] - nodes[i]["pt"][0]) / steps
        vy = (nodes[j]["pt"][1] - nodes[i]["pt"][1]) / steps
        if hypot(vx, vy) > max_speed_30:
            return None
        return (vx, vy)

    # DP over pairs (prev_node, curr_node) so we can penalize direction/velocity kinks.
    best_score: Dict[Tuple[int, int], float] = {}
    backptr: Dict[Tuple[int, int], Optional[int]] = {}

    for j in range(1, len(nodes)):
        vel = _edge_vel(0, j)
        if vel is None:
            continue
        nj = nodes[j]
        # Skip direct start->end edge; it serves as baseline 0.0
        if j == end_idx:
            continue
        score = 0.0
        if nj["kind"] == "neural":
            score += 3.2 + 2.5 * nj["conf"]
        elif nj["kind"] == "color":
            score += 1.4
        else:
            score += 1.15
        # Reward alignment with incoming pre-gap velocity when available
        if left_vel is not None:
            ls = hypot(*left_vel)
            vs = hypot(*vel)
            if ls >= 3.0 * scale and vs >= 2.0 * scale:
                cos_in = (left_vel[0] * vel[0] + left_vel[1] * vel[1]) / (ls * vs)
                if nj["kind"] in ("color", "temporal_fg") and cos_in < 0.35:
                    continue
                score += 1.2 * cos_in
        # Small preference for close-to-chord detections
        frac = (times[nj["frame"]] - times[left_frame]) / gap_dt
        d_interp, _, _ = _chord_deviation(nj["pt"], left_pt, right_pt, frac)
        score -= 0.015 * (d_interp / scale)
        best_score[(0, j)] = score
        backptr[(0, j)] = None

    for j in range(1, end_idx):
        incoming = [(p, s) for (p, cur), s in best_score.items() if cur == j]
        if not incoming:
            continue
        for k in range(j + 1, len(nodes)):
            if nodes[k]["frame"] <= nodes[j]["frame"]:
                continue
            v_jk = _edge_vel(j, k)
            if v_jk is None:
                continue
            nk = nodes[k]
            s_jk = hypot(*v_jk)
            for p, prev_s in incoming:
                v_pj = _edge_vel(p, j)
                if v_pj is None:
                    continue
                s_pj = hypot(*v_pj)
                # Velocity smoothness check across node j
                accel = hypot(v_jk[0] - v_pj[0], v_jk[1] - v_pj[1])
                cos_turn = (
                    (v_pj[0] * v_jk[0] + v_pj[1] * v_jk[1]) / (s_pj * s_jk)
                    if (s_pj >= 2.0 * scale and s_jk >= 2.0 * scale)
                    else 1.0
                )
                # Non-neural motion nodes cannot anchor sharp uncorroborated turns
                if nodes[j]["kind"] in ("color", "temporal_fg"):
                    if cos_turn < 0.65 or accel > max(16.0 * scale, 0.65 * max(s_pj, s_jk)):
                        continue
                else:
                    accel_lim = (
                        max(70.0 * scale, 2.4 * max(s_pj, s_jk) + 32.0 * scale)
                        if (allow_player_turn and nodes[j]["conf"] >= 0.40)
                        else max(48.0 * scale, 1.8 * max(s_pj, s_jk) + 22.0 * scale)
                    )
                    if accel > accel_lim:
                        continue

                step_gain = 0.0
                if nk["kind"] == "neural":
                    step_gain += 3.2 + 2.5 * nk["conf"]
                elif nk["kind"] == "color":
                    step_gain += 1.4
                elif nk["kind"] == "temporal_fg":
                    step_gain += 1.15
                step_gain += 1.0 * cos_turn - 0.04 * (accel / scale)
                # Bidirectional terminal alignment: reward exiting into right_frame along right_vel
                if k == end_idx and right_vel is not None:
                    rs = hypot(*right_vel)
                    if rs >= 3.0 * scale and s_jk >= 2.0 * scale:
                        cos_out = (v_jk[0] * right_vel[0] + v_jk[1] * right_vel[1]) / (s_jk * rs)
                        if nodes[j]["kind"] in ("color", "temporal_fg") and cos_out < 0.30:
                            continue
                        step_gain += 1.2 * cos_out
                if k != end_idx:
                    frac = (times[nk["frame"]] - times[left_frame]) / gap_dt
                    d_interp, _, _ = _chord_deviation(nk["pt"], left_pt, right_pt, frac)
                    step_gain -= 0.015 * (d_interp / scale)

                cand_s = prev_s + step_gain
                if cand_s > best_score.get((j, k), float("-inf")):
                    best_score[(j, k)] = cand_s
                    backptr[(j, k)] = p

    # Find best path reaching end_idx
    end_states = [((p, end_idx), s) for (p, cur), s in best_score.items() if cur == end_idx]
    if not end_states:
        return []
    (prev_idx, cur_idx), top_score = max(end_states, key=lambda item: item[1])
    if top_score <= 0.5:
        return []

    chain_indices: List[int] = []
    while prev_idx != 0:
        chain_indices.append(prev_idx)
        nxt = backptr.get((prev_idx, cur_idx))
        if nxt is None:
            break
        cur_idx = prev_idx
        prev_idx = nxt
    chain_indices.reverse()

    selected = [(nodes[idx]["frame"], nodes[idx]) for idx in chain_indices]
    # Reject static decoy chains that do not move across multiple recovered frames
    if len(selected) >= 2:
        pts_sel = [node["pt"] for _, node in selected]
        span_sel = max(dist(pts_sel[0], p) for p in pts_sel)
        if span_sel < 2.2 * scale:
            return []
    # Reject isolated single non-neural spots that aren't tightly on the chord
    if len(selected) == 1 and selected[0][1]["kind"] in ("color", "temporal_fg"):
        f, node = selected[0]
        frac = (times[f] - times[left_frame]) / gap_dt
        d_interp, _, _ = _chord_deviation(node["pt"], left_pt, right_pt, frac)
        if d_interp > 16.0 * scale:
            return []
    # Require temporal_fg-only chains to have at least 2 smooth moving frames
    if selected and all(node["kind"] == "temporal_fg" for _, node in selected) and len(selected) < 2:
        return []
    return selected


def _pre_gap_velocity(
    stream: List[Dict[str, Any]],
    frame_idx: int,
    times: List[float],
) -> Optional[Tuple[float, float]]:
    """Estimate incoming velocity (px per 30fps step) just before a gap."""
    cur_px = observed_pixel(stream[frame_idx])
    if cur_px is None:
        return None
    tid = (stream[frame_idx].get("ball") or {}).get("track_id")
    for prev_f in range(frame_idx - 1, max(-1, frame_idx - 4), -1):
        prev_px = observed_pixel(stream[prev_f])
        if prev_px is None:
            continue
        prev_tid = (stream[prev_f].get("ball") or {}).get("track_id")
        if tid is not None and prev_tid is not None and tid != prev_tid:
            break
        dt = times[frame_idx] - times[prev_f]
        if 0.001 < dt <= 0.16:
            steps = dt * 30.0
            return ((cur_px[0] - prev_px[0]) / steps, (cur_px[1] - prev_px[1]) / steps)
    return None


def _occluding_player_box(
    stream: List[Dict[str, Any]],
    left_f: int,
    left_pt: Tuple[float, float],
    right_f: int,
    right_pt: Tuple[float, float],
    scale: float,
) -> Optional[Tuple[float, float, float, float]]:
    """Return an expanded ROI covering a player whose body sits between left_pt and right_pt."""
    mid_f = (left_f + right_f) // 2
    players = stream[mid_f].get("players", [])
    best_box = None
    best_d = float("inf")
    for p in players:
        box = p.get("box")
        if not box or len(box) < 4:
            continue
        x1, y1, x2, y2 = box
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        bw = max(20.0 * scale, x2 - x1)
        bh = max(40.0 * scale, y2 - y1)
        # Check if both gap endpoints lie within plausible striking reach of this player
        pad_x = max(75.0 * scale, 0.9 * bw)
        pad_y_top = max(120.0 * scale, 0.8 * bh)
        pad_y_bot = max(35.0 * scale, 0.25 * bh)
        if (
            (x1 - pad_x) <= left_pt[0] <= (x2 + pad_x)
            and (x1 - pad_x) <= right_pt[0] <= (x2 + pad_x)
            and (y1 - pad_y_top) <= left_pt[1] <= (y2 + pad_y_bot)
            and (y1 - pad_y_top) <= right_pt[1] <= (y2 + pad_y_bot)
        ):
            d = hypot(left_pt[0] - cx, left_pt[1] - cy) + hypot(right_pt[0] - cx, right_pt[1] - cy)
            if d < best_d:
                best_d = d
                best_box = (x1 - pad_x * 0.85, y1 - 60.0 * scale, x2 + pad_x * 0.85, y2 + 30.0 * scale)
    return best_box


def _complete_short_chain(chain, images, stream, left, right, times, scale):
    """Check one missing or color-only point between measured detections.

    Accept an image measurement only if the local velocity, the wider flight
    and a unique two-sided motion peak agree. Never replace neural detections.
    """
    if (not 4 <= right-left <= 9 or left < 2 or right+2 >= len(stream)
            or times[right]-times[left] > .25):
        return chain
    neural = {i: node["pt"] for i, node in chain if node["kind"] == "neural"}
    holes = [i for i in range(left+1, right) if i not in neural]
    if len(holes) != 1:
        return chain
    f = holes[0]
    if any(i not in images for i in (f-1, f, f+1)):
        return chain
    if any(stream[i].get("camera_cut") or stream[i].get("court_visible") is False
           for i in range(left-2, right+3)):
        return chain
    tid = (stream[left].get("ball") or {}).get("track_id")
    for i in (left-2, left-1, left, right, right+1, right+2):
        ball = stream[i].get("ball") or {}
        if (tid is None or ball.get("track_id") != tid or not observed_pixel(stream[i])
                or ball.get("coast_frame") or ball.get("continuity_recovered")):
            return chain
        neural[i] = observed_pixel(stream[i])
    # Abrupt reversals near a paddle or the floor need a separate contact check.
    a, b = np.array(neural[f-1]), np.array(neural[f+1])
    span = times[f+1]-times[f-1]
    if not 0 < span <= .13 or dist(a, b) < max(5, 6*scale):
        return chain
    target = a + (b-a)*((times[f]-times[f-1])/span)
    indices = sorted(neural)
    t = np.array([times[i]-times[f] for i in indices])
    xy = np.array([neural[i] for i in indices])
    accel, velocity, center = np.polyfit(t, xy, 2)
    residual = xy - (center + t[:, None]*(velocity + t[:, None]*accel))
    tol = max(3, 4*scale)
    if (np.max(np.linalg.norm(residual, axis=1)) > 1.5*tol
            or np.mean(np.sum(residual**2, axis=1)) > (.65*tol)**2 or dist(center, target) > tol
            or np.linalg.norm(accel) > 3000*scale or np.dot(velocity, b-a) <= 0):
        return chain

    x, y = map(round, target)
    r = round(5*tol)
    h, w = images[f].shape[:2]
    if not (r <= x < w-r and r <= y < h-r):
        return chain
    prev, cur, nxt = [cv2.cvtColor(images[j][y-r:y+r+1, x-r:x+r+1], cv2.COLOR_BGR2GRAY)
                      for j in (f-1, f, f+1)]
    heat = cv2.GaussianBlur(cv2.subtract(cur, np.maximum(prev, nxt)), (5, 5), 1)
    peak = int(heat[r-3:r+4, r-3:r+4].max())
    if peak < 16 or peak < 3*np.std(heat):
        return chain
    mask = heat >= max(10, .55*peak)
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    spots = []
    for (u, v, bw, bh, area), (cx, cy) in zip(stats[1:], centers[1:]):
        pt = (float(x-r+cx), float(y-r+cy))
        if (min(bw, bh) < 2 or max(bw, bh) > 4*tol or area < 4 or area > 8*tol**2
                or cur[round(cy), round(cx)] < 125 or dist(pt, target) > tol
                or dist(pt, center) > tol):
            continue
        bx, by = int(x-r+u), int(y-r+v)
        spots.append(dict(pt=pt, kind="bidirectional_motion", conf=.18,
                          box=[bx, by, bx+int(bw), by+int(bh)]))
    if len(spots) != 1:
        return chain
    existing = dict(chain)
    if f in existing:
        # Only recenter a blurred color blob if it overlaps the observed
        # motion, is off the path, and the new peak is substantially closer.
        old = existing[f]["pt"]
        new = spots[0]["pt"]
        if (existing[f]["kind"] != "color" or peak < 35 or dist(old, new) > 2.5*tol
                or dist(old, target) <= tol or dist(new, target) >= .65*dist(old, target)):
            return chain
    existing[f] = spots[0]
    return sorted(existing.items())


def _short_gap_motion(images, stream, left, right, times, scale):
    """Recover compact moving highlights through a short mesh or player overlap.

    Require three direct observations on each side, one consistent flight and
    independent contrast against both neighboring frames. Never fill a frame
    from the fit alone or connect different IDs using this fallback.
    """
    if (left < 2 or right+2 >= len(stream) or not 3 <= right-left <= 13
            or not 0 < times[right]-times[left] <= .60
            or any(i not in images for i in range(left, right+1))):
        return []
    if any(stream[i].get("camera_cut") or stream[i].get("court_visible") is False
           for i in range(left-2, right+3)):
        return []
    long_gap = right-left > 9 or times[right]-times[left] > .25
    anchors = [left-2, left-1, left, right, right+1, right+2]
    balls = [stream[i].get("ball") or {} for i in anchors]
    tid = balls[0].get("track_id")
    if tid is None or any(not observed_pixel(stream[i]) or b.get("track_id") != tid
                          or b.get("coast_frame") or b.get("continuity_recovered")
                          for i, b in zip(anchors, balls)):
        return []
    t = np.array([times[i]-times[left] for i in anchors])
    xy = np.array([b["pixel"] for b in balls])
    if dist(xy[2], xy[3]) < max(9, 3*(right-left)*scale):
        return []
    # Perspective changes horizontal speed as the ball moves in depth.
    ax, vx, x0 = np.polyfit(t, xy[:, 0], 2)
    a, vy, y0 = np.polyfit(t, xy[:, 1], 2)
    tol = max(2.5, 4*scale)
    if (abs(ax) > 2100*scale or not -1100*scale <= a <= 3000*scale
            or np.max(np.hypot(xy[:, 0]-x0-vx*t-ax*t*t, xy[:, 1]-y0-vy*t-a*t*t)) > tol):
        return []
    radius = round(tol*3)
    h, w = images[left].shape[:2]
    result = []
    for i in range(left+1, right):
        dt = times[i]-times[left]
        x, y = x0+vx*dt+ax*dt*dt, y0+vy*dt+a*dt*dt
        u, v = round(x), round(y)
        if not radius <= u < w-radius or not radius <= v < h-radius:
            continue
        prev, cur, nxt = [cv2.cvtColor(images[j][v-radius:v+radius+1, u-radius:u+radius+1],
                                       cv2.COLOR_BGR2GRAY) for j in range(i-1, i+2)]
        contrast = cv2.subtract(cur, np.maximum(prev, nxt))
        mask = ((contrast >= 22) & (cur >= 135)).astype(np.uint8)
        _, _, stats, centers = cv2.connectedComponentsWithStats(mask)
        candidates = []
        for (l, top, bw, bh, area), (cx, cy) in zip(stats[1:], centers[1:]):
            pt = (float(u-radius+cx), float(v-radius+cy))
            if (not 3 <= area <= 8*tol**2 or min(bw, bh) < 2 or max(bw, bh) > 3*tol
                    or dist(pt, (x, y)) > tol or contrast[round(cy), round(cx)] < 30):
                continue
            bx, by = int(u-radius+l), int(v-radius+top)
            candidates.append(dict(pt=pt, kind="bidirectional_motion", conf=.18,
                                   box=[bx, by, bx+int(bw), by+int(bh)]))
        if len(candidates) == 1:
            spot = candidates[0]
            if long_gap and BallTrajectoryTracker._is_achromatic_player_decoy(
                    images[i], *spot["pt"], stream[i].get("players"), spot["box"]):
                continue
            result.append((i, spot))
    # Over longer spans insist on visible support throughout the trajectory.
    # Do not bridge a full occlusion based on the two fitted endpoints.
    coverage = .75 if long_gap else .6
    if len(result) < max(2, coverage*(right-left-1)):
        return []
    if len(result) < right-left-1:
        # In a partial chain a white cap or lettering can supply the only
        # companion to a genuine green ball. Require consistent color at a
        # player overlap when another recovered center is clearly green.
        green = []
        for i, node in result:
            x, y = map(round, node["pt"])
            core = images[i][y-1:y+2, x-1:x+2].astype(np.int16)
            green.append(np.median(core[:, :, 1]-core[:, :, 0]))
        if max(green) > 70 and any(
                color < 10 and any(p.get("box") and p["box"][0] <= node["pt"][0] <= p["box"][2]
                                   and p["box"][1]-3 <= node["pt"][1] <= p["box"][3]
                                   for p in stream[i].get("players", []))
                for (i, node), color in zip(result, green)):
            return []
    # A tiny moving shirt detail can line up with a larger highlight.
    areas = [(r-l)*(b-t) for _, node in result for l, t, r, b in [node["box"]]]
    if max(areas) > 4*min(areas):
        return []
    points = [(left, xy[2]), *((i, n["pt"]) for i, n in result), (right, xy[3])]
    for (i, p), (j, q) in zip(points, points[1:]):
        dt = times[j]-times[i]
        if long_gap and not 0 < dt <= .12:
            return []
        mid = times[j]+times[i]-2*times[left]
        step = np.array([vx+ax*mid, vy+a*mid])*dt
        if np.dot(np.subtract(q, p), step) <= 0 or dist(q, p+step) > tol:
            return []
    return result


def _attach_chain(chain, left, right, times, scale):
    """Assign only the connected prefixes and suffixes to their respective anchors."""
    points = [left, *((i, node["pt"]) for i, node in chain), right]
    breaks = []
    for (i, a), (j, b) in zip(points, points[1:]):
        dt = times[j] - times[i]
        if dt > .20 or dist(a, b) > scale * (4 + 2460 * dt):
            breaks.append((i, j))
    if not breaks:
        return {i: 0 for i, _ in chain}, True
    return {i: int(i >= breaks[-1][1]) for i, _ in chain
            if i <= breaks[0][0] or i >= breaks[-1][1]}, False


def _join_segment(stream, start, original, replacement, times, scale):
    """Do not propagate a relabel across a cut, long dropout or teleport."""
    previous = start
    for i in range(start, len(stream)):
        row = stream[i]
        if (row.get("court_visible") is False or row.get("camera_cut")
                or i - previous > 4 or times[i] - times[previous] > .20):
            break
        ball = row.get("ball")
        if not ball:
            continue
        if ball.get("track_id") != original:
            break
        a, b = observed_pixel(stream[previous]), observed_pixel(row)
        if a and b and dist(a, b) > scale * (4 + 2460 * (times[i] - times[previous])):
            break
        ball["track_id"] = replacement
        if b:
            previous = i


def recover_track_continuity(
    video_path: str,
    detector: Any,
    telemetry_stream: List[Dict[str, Any]],
    calibrator: CourtCalibrator,
    fps: float,
    *,
    max_gap_s: float = 1.10,
    max_player_occlusion_s: float = 1.45,
    enable_tail_recovery: bool = True,
) -> int:
    """Recover missing ball detections via bidirectional temporal gap search & tail extension.

    Returns the number of frames recovered with verified visual detections.
    """
    if not telemetry_stream or not calibrator.result.calibrated:
        return 0
    if not hasattr(detector, "detect_patch"):
        return 0

    times = stream_times(telemetry_stream, fps)
    scale = max(0.45, calibrator.get_court_pixel_scale())
    anchors = _observed_anchors(telemetry_stream)
    if len(anchors) < 2:
        if enable_tail_recovery and anchors:
            return recover_open_track_tails(video_path, detector, telemetry_stream, calibrator, fps)
        return 0

    gaps = []
    for (left_f, left_pt), (right_f, right_pt) in zip(anchors, anchors[1:]):
        if right_f <= left_f + 1:
            continue
        dt = times[right_f] - times[left_f]
        if dt <= 0.0:
            continue
        # Never bridge across a camera cut or hidden-court span
        if any(
            telemetry_stream[k].get("court_visible") is False or telemetry_stream[k].get("camera_cut")
            for k in range(left_f + 1, right_f + 1)
        ):
            continue
        occ_box = _occluding_player_box(telemetry_stream, left_f, left_pt, right_f, right_pt, scale)
        is_player_occ = occ_box is not None and dt > 0.60 and dt <= max_player_occlusion_s
        if dt > max_gap_s and not is_player_occ:
            continue
        if dist(left_pt, right_pt) > 1800.0 * scale * dt:
            continue
        gaps.append(((left_f, left_pt), (right_f, right_pt), occ_box, is_player_occ))

    recovered_count = 0
    box_half = max(4.0, round(6.0 * scale, 1))

    if gaps:
        capture = cv2.VideoCapture(str(video_path))
        if capture.isOpened() and hasattr(capture, "grab"):
            current = -1
            try:
                for (left_f, left_pt), (right_f, right_pt), occ_box, is_player_occ in gaps:
                    while current < left_f:
                        if not capture.grab():
                            break
                        current += 1
                    if current < left_f:
                        break
                    ok, left_img = capture.retrieve()
                    if not ok:
                        break

                    h, w = left_img.shape[:2]
                    colors = [_ball_color(left_img, left_pt)]
                    left_vel = _pre_gap_velocity(telemetry_stream, left_f, times)
                    right_vel = post_gap_velocity(telemetry_stream, right_f, times)
                    gap_dt = max(1e-3, times[right_f] - times[left_f])
                    gap_steps_30 = gap_dt * 30.0
                    vertex = estimate_hidden_vertex(left_pt, left_vel, right_pt, right_vel, gap_steps_30, scale)

                    # Read gap frames once sequentially
                    gap_imgs: Dict[int, np.ndarray] = {left_f: left_img.copy()}
                    rois: Dict[int, Tuple[int, int, int, int]] = {}
                    while current < right_f:
                        ok, image = capture.read()
                        if not ok:
                            break
                        current += 1
                        gap_imgs[current] = image.copy()
                        if current == right_f:
                            colors.append(_ball_color(image, right_pt))
                            break
                        frac = (times[current] - times[left_f]) / gap_dt
                        roi = bidirectional_roi_for_frame(
                            left_pt,
                            right_pt,
                            frac,
                            gap_steps_30,
                            scale,
                            (h, w),
                            left_vel=left_vel,
                            right_vel=right_vel,
                            vertex=vertex,
                            occ_box=occ_box,
                        )
                        if roi is not None:
                            rois[current] = roi

                    if not rois:
                        continue

                    # Compute a single shared temporal median background over the gap ROI envelope
                    env_x0 = min(r[0] for r in rois.values())
                    env_y0 = min(r[1] for r in rois.values())
                    env_x1 = max(r[2] for r in rois.values())
                    env_y1 = max(r[3] for r in rois.values())
                    env_crops = [gap_imgs[f][env_y0:env_y1, env_x0:env_x1] for f in sorted(gap_imgs)]
                    env_bg = build_temporal_background(env_crops, max_samples=11)

                    # Best available optic ball color from gap endpoints
                    color = max((c for c in colors if c is not None), key=lambda c: c[1], default=None)
                    color_adj = (color[0], min(color[1], 135.0), color[2]) if color is not None else None

                    candidates_by_frame: Dict[int, List[Dict[str, Any]]] = {}
                    for f in sorted(rois):
                        x0, y0, x1, y1 = rois[f]
                        crop = gap_imgs[f][y0:y1, x0:x1]
                        prior = gap_imgs[f - 1][y0:y1, x0:x1] if (f - 1) in gap_imgs else None
                        nxt_c = gap_imgs[f + 1][y0:y1, x0:x1] if (f + 1) in gap_imgs else None
                        bg_c = (
                            env_bg[(y0 - env_y0):(y1 - env_y0), (x0 - env_x0):(x1 - env_x0)]
                            if env_bg is not None
                            else None
                        )
                        fg_map = temporal_foreground_map(crop, bg_median=bg_c, prev_crop=prior, next_crop=nxt_c)

                        players_f = telemetry_stream[f].get("players", [])
                        local_players = [
                            {"box": [b[0] - x0, b[1] - y0, b[2] - x0, b[3] - y0],
                             "is_coasting": p.get("is_coasting", False)}
                            for p in players_f
                            if (b := p.get("box")) and len(b) == 4
                        ]
                        frame_cands: List[Dict[str, Any]] = []

                        # 1. Zoomed neural patch detection (with 2x bicubic retry when empty)
                        #    confirmed by temporal median + bidirectional frame motion.
                        ch, cw = crop.shape[:2]
                        min_neural_conf = 0.24 if is_player_occ else 0.14
                        for det in detect_patch_zoomed(detector, crop, conf=0.13):
                            if det["conf"] < min_neural_conf:
                                continue
                            lcx, lcy = float(det["center_px"][0]), float(det["center_px"][1])
                            mx0 = max(0, int(round(lcx)) - 4)
                            mx1 = min(cw, int(round(lcx)) + 5)
                            my0 = max(0, int(round(lcy)) - 4)
                            my1 = min(ch, int(round(lcy)) + 5)
                            patch_motion = fg_map[my0:my1, mx0:mx1]
                            if patch_motion.size == 0 or int(patch_motion.max()) < 16:
                                continue
                            if BallTrajectoryTracker._is_achromatic_player_decoy(
                                crop, lcx, lcy, local_players, det.get("box")
                            ):
                                continue
                            gx = float(x0 + lcx)
                            gy = float(y0 + lcy)
                            bx1, by1, bx2, by2 = det["box"]
                            frame_cands.append(
                                {
                                    "pt": (gx, gy),
                                    "kind": "neural",
                                    "conf": float(det["conf"]),
                                    "box": [round(bx1 + x0, 1), round(by1 + y0, 1), round(bx2 + x0, 1), round(by2 + y0, 1)],
                                }
                            )

                        # 2. Moving optic ball color spots (disabled for long player occlusions)
                        if color_adj is not None and prior is not None and not is_player_occ:
                            for cx_c, cy_c in _moving_ball_colors(crop, prior, color_adj, scale):
                                gx, gy = float(x0 + cx_c), float(y0 + cy_c)
                                if any(dist((gx, gy), c["pt"]) <= 10.0 * scale for c in frame_cands):
                                    continue
                                frame_cands.append(
                                    {
                                        "pt": (gx, gy),
                                        "kind": "color",
                                        "conf": 0.22,
                                        "box": [
                                            round(gx - box_half, 1),
                                            round(gy - box_half, 1),
                                            round(gx + box_half, 1),
                                            round(gy + box_half, 1),
                                        ],
                                    }
                                )

                        # 3. Color-agnostic temporal foreground blobs (helps white/orange/blurred balls
                        #    crossing net mesh when both neural and HSV color missed)
                        if not frame_cands and not is_player_occ:
                            for cx_t, cy_t, _ in extract_temporal_fg_blobs(
                                fg_map, scale, players_local=local_players, thresh=24
                            ):
                                gx, gy = float(x0 + cx_t), float(y0 + cy_t)
                                frame_cands.append(
                                    {
                                        "pt": (gx, gy),
                                        "kind": "temporal_fg",
                                        "conf": 0.18,
                                        "box": [
                                            round(gx - box_half, 1),
                                            round(gy - box_half, 1),
                                            round(gx + box_half, 1),
                                            round(gy + box_half, 1),
                                        ],
                                    }
                                )

                        if frame_cands:
                            candidates_by_frame[f] = frame_cands

                    chain = _select_kinematic_chain(
                        left_f,
                        left_pt,
                        right_f,
                        right_pt,
                        candidates_by_frame,
                        times,
                        scale,
                        left_vel=left_vel,
                        right_vel=right_vel,
                        allow_player_turn=is_player_occ,
                    )
                    if chain:
                        chain = _complete_short_chain(
                            chain, gap_imgs, telemetry_stream, left_f, right_f, times, scale
                        )
                    else:
                        chain = _short_gap_motion(gap_imgs, telemetry_stream, left_f, right_f, times, scale)
                    if not chain:
                        continue

                    left_tid = (telemetry_stream[left_f].get("ball") or {}).get("track_id")
                    right_tid = (telemetry_stream[right_f].get("ball") or {}).get("track_id")
                    sides, fully_bridged = _attach_chain(
                        chain, (left_f, left_pt), (right_f, right_pt), times, scale
                    )
                    for f, node in chain:
                        if f not in sides:
                            continue
                        use_tid = (left_tid, right_tid)[sides[f]]
                        if fully_bridged and use_tid is None:
                            use_tid = right_tid
                        px, py = node["pt"]
                        cft = calibrator.pixel_to_court_ft(px, py)
                        telemetry_stream[f]["ball"] = {
                            "frame_idx": f,
                            "timestamp_s": telemetry_stream[f]["timestamp_s"],
                            "pixel": [round(float(px), 1), round(float(py), 1)],
                            "box": node["box"],
                            "conf": round(float(node["conf"]), 3),
                            "speed_mph": 0.0,
                            "speed_px_per_frame": 0.0,
                            "court_ft": [round(float(cft[0]), 2), round(float(cft[1]), 2)] if cft else None,
                            "interpolated": False,
                            "continuity_recovered": True,
                            "recovery_kind": node["kind"],
                            "track_id": use_tid,
                        }
                        recovered_count += 1

                    if (
                        fully_bridged
                        and left_tid is not None
                        and right_tid is not None
                        and left_tid != right_tid
                    ):
                        _join_segment(telemetry_stream, right_f, right_tid, left_tid, times, scale)
            finally:
                capture.release()
        else:
            capture.release()

    # Open-ended forward tail & backward head recovery (e.g., ball lost mid-court or at far net)
    if enable_tail_recovery:
        recovered_count += recover_open_track_tails(
            video_path, detector, telemetry_stream, calibrator, fps
        )

    # Merge tiny consecutive track-ID splits (e.g. a 1-2 frame apex reset < 22 px apart)
    # so trajectory smoothing and bounce analysis stay continuous.
    post_anchors = _observed_anchors(telemetry_stream)
    for (a_f, a_pt), (b_f, b_pt) in zip(post_anchors, post_anchors[1:]):
        if b_f - a_f > 3 or (times[b_f] - times[a_f]) > 0.16:
            continue
        if dist(a_pt, b_pt) > 22.0 * scale:
            continue
        a_tid = (telemetry_stream[a_f].get("ball") or {}).get("track_id")
        b_tid = (telemetry_stream[b_f].get("ball") or {}).get("track_id")
        if a_tid is None or b_tid is None or a_tid == b_tid:
            continue
        if any(telemetry_stream[j].get("camera_cut") or telemetry_stream[j].get("court_visible") is False
               for j in range(a_f, b_f + 1)):
            continue
        if dist(a_pt, b_pt) > scale * (4 + 2460 * (times[b_f] - times[a_f])):
            continue
        _join_segment(telemetry_stream, b_f, b_tid, a_tid, times, scale)

    return recovered_count
