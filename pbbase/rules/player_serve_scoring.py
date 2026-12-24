"""Formation-first player- and serve-driven scoreboard inference.

Tracks players across rallies (doubles and singles) to determine the exact USAP
scoreboard update (+1 Point, 2nd Server, Side-Out, or Let/Replay) from consecutive
serve formations — even when the ball-ending fault type is obscured or close to a line.

Core invariants (camera-angle, resolution, and FPS independent):
  1. Doubles serve geometry: the serving pair stands deep at the serving baseline while
     the receiving pair splits (1 deep receiver + 1 NVZ partner). By USAP diagonal serve
     rules, the deep receiver's court box ('even'/'odd') uniquely determines the active
     service box even with zero ball detections at serve contact.
  2. Between-rally continuity: allows arbitrary ball blackouts (players holding the ball
     while walking to the baseline for 2-25 s) as long as there are no camera cuts,
     court dropouts, or hidden live cross-net exchanges.
  3. Identity verification: verifies player continuity across rallies using canonical
     track persistence and (when video is available) 2x2 upper+lower HSV kit Re-ID from
     `player_tracker.py`. Safely abstains if identical-uniform teammates cross during an
     occlusion.
  4. Stacking & Let safety: detects stacked serves (both servers on the same half) and
     same-box re-serves (lets/replays) so neither can produce a spurious point.
"""

from __future__ import annotations

from collections import Counter
from math import dist
from statistics import median
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from pbbase.court.homography import CourtGeometry
from pbbase.rules.player_state import player_states, teammate_reach
from pbbase.tracking.bounce_crops import direct
from pbbase.tracking.player_tracker import (
    _box_iou,
    _compare_appearance,
    _extract_appearance_feature,
)
from pbbase.tracking.replay import seek_replay_frame
from pbbase.tracking.timing import sample_time


def _box_for_x(team: str, court_x_ft: float, margin_ft: float = 0.75) -> Optional[str]:
    """Map court X coordinate to 'even' (right) or 'odd' (left) from `team`'s perspective."""
    mid = CourtGeometry.WIDTH_FT / 2.0
    x = float(court_x_ft)
    if abs(x - mid) < margin_ft:
        return None
    if team == "A":
        return "even" if x > mid else "odd"
    if team == "B":
        return "even" if x < mid else "odd"
    return None


def _other(team: str) -> str:
    return "B" if team == "A" else "A"


def _doubles_formation_side(
    row: Dict[str, Any],
    preferred_team: Optional[str] = None,
) -> Optional[Tuple[str, List[Dict[str, Any]], List[Dict[str, Any]]]]:
    """Return `(serving_team, servers, receivers)` if 4 players stand in doubles serve setup."""
    players = [
        p for p in row.get("players", [])
        if p.get("court_ft") and not p.get("is_coasting") and p.get("id") is not None
    ]
    if len(players) != 4:
        return None
    net = CourtGeometry.NET_Y_FT
    length = CourtGeometry.LENGTH_FT
    near = [p for p in players if float(p["court_ft"][1]) >= net]
    far = [p for p in players if float(p["court_ft"][1]) < net]
    if len(near) != 2 or len(far) != 2:
        return None

    nvz_far = net - CourtGeometry.NVZ_DEPTH_FT
    nvz_near = net + CourtGeometry.NVZ_DEPTH_FT

    def _matches(servers: List[Dict[str, Any]], receivers: List[Dict[str, Any]],
                 srv_base: float, rcv_base: float, rcv_nvz: float) -> bool:
        srv_dists = [abs(float(p["court_ft"][1]) - srv_base) for p in servers]
        if not all(d <= 7.5 for d in srv_dists):
            return False
        rcv_y = [float(p["court_ft"][1]) for p in receivers]
        deep_d = sorted(abs(y - rcv_base) for y in rcv_y)
        if deep_d[0] > 7.5:
            return False
        # Require clear split: one receiver deep and one partner up near the NVZ line
        nvz_d = [abs(y - rcv_nvz) for y in rcv_y]
        if min(nvz_d) > 5.5:
            return False
        if abs(rcv_y[0] - rcv_y[1]) < 4.5:
            return False
        return True

    sides = (preferred_team,) if preferred_team in ("A", "B") else ("A", "B")
    matched = []
    for side in sides:
        if side == "A" and _matches(near, far, length, 0.0, nvz_far):
            matched.append(("A", near, far))
        elif side == "B" and _matches(far, near, 0.0, length, nvz_near):
            matched.append(("B", far, near))
    return matched[0] if len(matched) == 1 else None


def _singles_formation_frame(
    row: Dict[str, Any],
) -> Optional[Tuple[Dict[str, Any], Dict[str, Any], str]]:
    """Return `(near_player, far_player, diagonal_box)` if 2 players stand in singles serve setup."""
    players = [
        p for p in row.get("players", [])
        if p.get("court_ft") and not p.get("is_coasting") and p.get("id") is not None
    ]
    if len(players) != 2:
        return None
    net = CourtGeometry.NET_Y_FT
    length = CourtGeometry.LENGTH_FT
    near = [p for p in players if float(p["court_ft"][1]) >= net]
    far = [p for p in players if float(p["court_ft"][1]) < net]
    if len(near) != 1 or len(far) != 1:
        return None
    pa, pb = near[0], far[0]
    if abs(float(pa["court_ft"][1]) - length) > 8.0 or abs(float(pb["court_ft"][1]) - 0.0) > 8.0:
        return None
    box_a = _box_for_x("A", pa["court_ft"][0])
    box_b = _box_for_x("B", pb["court_ft"][0])
    if box_a is None or box_a != box_b:
        return None
    return pa, pb, box_a


def _longest_cluster(
    matched_frames: List[int],
    frames: Dict[int, Dict[str, Any]],
    fps: float,
    *,
    max_flicker_s: float = 0.25,
    prefer_latest: bool = True,
) -> List[int]:
    """Group frame indices allowing brief detector flickers and select the strongest cluster."""
    if not matched_frames:
        return []
    clusters: List[List[int]] = [[matched_frames[0]]]
    for f in matched_frames[1:]:
        prev = clusters[-1][-1]
        dt = sample_time(frames[f], f, fps) - sample_time(frames[prev], prev, fps)
        cut_between = any(
            frames.get(k, {}).get("camera_cut") or frames.get(k, {}).get("court_visible") is False
            for k in range(prev + 1, f + 1)
        )
        if cut_between or dt > max_flicker_s:
            clusters.append([f])
        else:
            clusters[-1].append(f)
    if prefer_latest:
        # Prefer the latest cluster that spans at least 0.30s; fallback to longest
        valid = [
            c for c in clusters
            if sample_time(frames[c[-1]], c[-1], fps) - sample_time(frames[c[0]], c[0], fps) >= 0.30
        ]
        if valid:
            return valid[-1]
    return max(clusters, key=len)


def _find_outbound_serve_flight(
    frames: Dict[int, Dict[str, Any]],
    cluster: List[int],
    team: str,
    fps: float,
) -> Tuple[Optional[int], Optional[int]]:
    """Find `(cross_idx, launch_frame)` where the serve crosses from `team` into receiving half.

    Returns `(None, None)` if no outbound serve crossing occurs inside `cluster`.
    Ignores incoming dead-ball toss-backs (receiving -> serving) prior to the serve.
    """
    net = CourtGeometry.NET_Y_FT
    rcv_base = 0.0 if team == "A" else CourtGeometry.LENGTH_FT
    seen_srv_side = False
    last_srv_f: Optional[int] = None
    rcv_run: List[Tuple[int, int, float]] = []  # (idx_c, frame_idx, ball_y)

    for idx_c, fc in enumerate(cluster):
        row_c = frames[fc]
        ball_c = row_c.get("ball") or {}
        if direct(row_c) is None or not ball_c.get("court_ft"):
            continue
        by = float(ball_c["court_ft"][1])
        on_srv = (by >= net + 2.0) if team == "A" else (by <= net - 2.0)
        on_rcv = (by <= net - 2.0) if team == "A" else (by >= net + 2.0)
        if on_srv:
            seen_srv_side = True
            last_srv_f = fc
            rcv_run.clear()
        elif on_rcv:
            if rcv_run and (fc - rcv_run[-1][1]) > max(4, int(round(0.35 * fps))):
                rcv_run.clear()
            rcv_run.append((idx_c, fc, by))
            if seen_srv_side:
                if len(rcv_run) >= 2:
                    cross_idx, cross_f, _ = rcv_run[0]
                    launch_f = cross_f
                    if last_srv_f is not None and (cross_f - last_srv_f) <= max(6, int(round(0.55 * fps))):
                        f_scan = last_srv_f
                        prev_d = abs(float(frames[f_scan]["ball"]["court_ft"][1]) - net)
                        launch_f = f_scan
                        for back_f in range(f_scan - 1, max(cluster[0], f_scan - int(round(0.45 * fps))) - 1, -1):
                            rb = frames.get(back_f)
                            if not rb or direct(rb) is None or not (rb.get("ball") or {}).get("court_ft"):
                                continue
                            bd = abs(float(rb["ball"]["court_ft"][1]) - net)
                            if (f_scan - back_f) <= max(3, int(round(0.16 * fps))) and bd >= prev_d - 0.5:
                                launch_f = back_f
                                f_scan = back_f
                                prev_d = bd
                            else:
                                break
                    return cross_idx, launch_f
            else:
                if len(rcv_run) >= 3:
                    first_idx, first_f, y0 = rcv_run[0]
                    _, _, y_last = rcv_run[-1]
                    setup_so_far = sample_time(frames[first_f], first_f, fps) - sample_time(frames[cluster[0]], cluster[0], fps)
                    moving_deep = abs(y0 - rcv_base) - abs(y_last - rcv_base) >= 3.0
                    if setup_so_far >= 0.30 and moving_deep:
                        return first_idx, first_f

    if seen_srv_side and len(rcv_run) == 1:
        cross_idx, cross_f, _ = rcv_run[0]
        return cross_idx, cross_f
    return None, None


def _is_settled_doubles_cluster(
    frames: Dict[int, Dict[str, Any]],
    cluster: List[int],
    team: str,
    *,
    strict_baseline: bool = False,
) -> bool:
    """Verify players settled into stationary/walking serve setup (not mid-rally running)."""
    net = CourtGeometry.NET_Y_FT
    srv_base = CourtGeometry.LENGTH_FT if team == "A" else 0.0
    speeds = [
        float(p.get("speed_mph") or 0.0)
        for f in cluster
        for p in frames[f].get("players", [])
        if not p.get("is_coasting")
    ]
    if speeds and float(median(speeds)) > 4.5:
        return False

    ball_sides = [
        "A" if float(frames[f]["ball"]["court_ft"][1]) >= net else "B"
        for f in cluster
        if direct(frames[f]) is not None
        and (frames[f].get("ball") or {}).get("court_ft")
        and abs(float(frames[f]["ball"]["court_ft"][1]) - net) >= 2.5
    ]
    if len(set(ball_sides)) >= 2:
        return False

    if strict_baseline:
        srv_pos: Dict[int, List[Tuple[float, float]]] = {}
        for f in cluster:
            for p in frames[f].get("players", []):
                if p.get("is_coasting") or not p.get("court_ft") or p.get("id") is None:
                    continue
                xy = (float(p["court_ft"][0]), float(p["court_ft"][1]))
                if (xy[1] >= net) == (team == "A"):
                    srv_pos.setdefault(int(p["id"]), []).append(xy)
        top_srv = sorted(srv_pos.items(), key=lambda kv: -len(kv[1]))[:2]
        if len(top_srv) != 2:
            return False
        for _, pts in top_srv:
            med_y = float(median(pt[1] for pt in pts))
            if abs(med_y - srv_base) > 5.5:
                return False
            if len(pts) >= 4:
                q = max(1, len(pts) // 4)
                head_xy = (float(median(pt[0] for pt in pts[:q])), float(median(pt[1] for pt in pts[:q])))
                tail_xy = (float(median(pt[0] for pt in pts[-q:])), float(median(pt[1] for pt in pts[-q:])))
                if dist(head_xy, tail_xy) > 4.0:
                    return False
    return True


def detect_serve_formation_window(
    frames: Dict[int, Dict[str, Any]],
    search_start: int,
    search_end: int,
    fps: float,
    *,
    preferred_team: Optional[str] = None,
    min_duration_s: float = 0.35,
    require_settled: bool = False,
    prefer_latest: bool = True,
) -> Optional[Dict[str, Any]]:
    """Detect a stable doubles or singles serve formation inside `[search_start, search_end]`.

    Uses player court geometry (2-deep vs 1-deep+NVZ for doubles, diagonal baselines for singles)
    and derives the active service box ('even'/'odd') from the diagonal deep receiver even when
    no ball is observed at the server's hand.
    """
    if not frames or fps <= 0 or search_end < search_start:
        return None

    # First try doubles (4 players)
    by_side: Dict[str, List[int]] = {"A": [], "B": []}
    for f in range(search_start, search_end + 1):
        row = frames.get(f)
        if not row or row.get("camera_cut") or row.get("court_visible") is False:
            continue
        found = _doubles_formation_side(row, preferred_team=preferred_team)
        if found is not None:
            by_side[found[0]].append(f)

    best_team = None
    best_cluster: List[int] = []
    for side in ("A", "B"):
        if not by_side[side]:
            continue
        clust = _longest_cluster(by_side[side], frames, fps, max_flicker_s=0.35, prefer_latest=prefer_latest)
        if not clust:
            continue
        dur = sample_time(frames[clust[-1]], clust[-1], fps) - sample_time(frames[clust[0]], clust[0], fps)
        if dur >= min_duration_s and len(clust) >= max(3, int(round(0.25 * fps))):
            if not best_cluster or (prefer_latest and clust[-1] > best_cluster[-1]) or (
                not prefer_latest and len(clust) > len(best_cluster)
            ):
                best_team = side
                best_cluster = clust

    if best_team is not None and best_cluster:
        launch_frame = best_cluster[-1]
        has_outbound = False
        if not require_settled:
            cross_idx, found_launch = _find_outbound_serve_flight(frames, best_cluster, best_team, fps)
            if cross_idx is not None:
                has_outbound = True
                if found_launch is not None:
                    launch_frame = found_launch
                trimmed = best_cluster[:cross_idx]
                if len(trimmed) >= max(3, int(round(0.20 * fps))):
                    dur_tr = sample_time(frames[trimmed[-1]], trimmed[-1], fps) - sample_time(frames[trimmed[0]], trimmed[0], fps)
                    if dur_tr >= min_duration_s:
                        best_cluster = trimmed
                else:
                    return None

        if require_settled:
            if not _is_settled_doubles_cluster(frames, best_cluster, best_team, strict_baseline=True):
                return None

        summary = _summarize_doubles_cluster(frames, best_cluster, best_team, fps)
        if summary is not None:
            summary["launch_frame"] = int(launch_frame)
            summary["has_outbound_flight"] = bool(has_outbound)
        return summary

    # Fallback: try singles (2 players)
    singles_frames = []
    singles_boxes: Dict[int, str] = {}
    for f in range(search_start, search_end + 1):
        row = frames.get(f)
        if not row or row.get("camera_cut") or row.get("court_visible") is False:
            continue
        sf = _singles_formation_frame(row)
        if sf is not None:
            singles_frames.append(f)
            singles_boxes[f] = sf[2]
    if singles_frames:
        clust = _longest_cluster(singles_frames, frames, fps, prefer_latest=prefer_latest)
        dur = (
            sample_time(frames[clust[-1]], clust[-1], fps) - sample_time(frames[clust[0]], clust[0], fps)
            if len(clust) >= 2 else 0.0
        )
        if dur >= min_duration_s and len(clust) >= max(3, int(round(0.25 * fps))):
            return _summarize_singles_cluster(
                frames, clust, singles_boxes, fps, preferred_team=preferred_team
            )
    return None


def detect_window_serve_formation(
    frames: Dict[int, Dict[str, Any]],
    window: Tuple[int, int],
    fps: float,
    *,
    prev_end: Optional[int] = None,
    observed_launch: bool = False,
    preferred_team: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Detect the pre-serve/at-serve formation for a rally window without post-serve unstacking.

    Caps the upper search bound at serve launch (when observed) or before the opening ball
    flight crosses the net, and rejects mid-rally continuations where the ball is already
    in active mid-court flight at the start of the window.
    """
    if not frames or fps <= 0:
        return None
    start, end = int(window[0]), int(window[1])
    min_f = min(frames)
    lo_floor = (int(prev_end) + 1) if prev_end is not None else min_f
    lo = max(lo_floor, start - int(round(5.0 * fps)))
    is_clip_start = (start == min_f)
    min_dur = 0.16 if is_clip_start else 0.30

    net = CourtGeometry.NET_Y_FT
    length = CourtGeometry.LENGTH_FT
    if observed_launch:
        hi = min(end, start + int(round(0.18 * fps)))
    else:
        scan_hi = min(end, start + int(round(2.8 * fps)))
        first_balls = []
        for f in range(start, scan_hi + 1):
            row = frames.get(f)
            if not row or direct(row) is None:
                continue
            b = (row.get("ball") or {}).get("court_ft")
            if b:
                first_balls.append((f, float(b[1])))
        hi = min(end, start + int(round(0.85 * fps)))
        if first_balls:
            f0, y0 = first_balls[0]
            if is_clip_start and preferred_team in ("A", "B"):
                srv_first = next(
                    (idx for idx, (_, y) in enumerate(first_balls)
                     if (y >= length - 8.5 if preferred_team == "A" else y <= 8.5)),
                    None,
                )
                if srv_first is not None:
                    cross_f = next(
                        (f for f, y in first_balls[srv_first:]
                         if (y <= net + 2.0 if preferred_team == "A" else y >= net - 2.0)),
                        None,
                    )
                    hi = min(end, cross_f) if cross_f is not None else min(end, start + int(round(2.5 * fps)))
                else:
                    hi = min(end, start + int(round(1.6 * fps)))
            elif y0 >= length - 8.5:
                cross_f = next((f for f, y in first_balls if y <= net + 2.0), None)
                if cross_f is not None:
                    hi = min(end, cross_f)
                else:
                    hi = min(end, start + int(round(1.6 * fps)))
            elif y0 <= 8.5:
                cross_f = next((f for f, y in first_balls if y >= net - 2.0), None)
                if cross_f is not None:
                    hi = min(end, cross_f)
                else:
                    hi = min(end, start + int(round(1.6 * fps)))
            elif not is_clip_start and (f0 - start) <= int(round(0.25 * fps)):
                hi = min(end, start + int(round(0.20 * fps)))
                if len(first_balls) >= 4:
                    handoff_f = next(
                        (f for f, y in first_balls
                         if (y0 < net and y > net + 4.0) or (y0 > net and y < net - 4.0)),
                        None,
                    )
                    if handoff_f is not None:
                        hi = min(end, handoff_f)

    if hi < lo:
        return None
    setup = detect_serve_formation_window(
        frames, lo, hi, fps,
        preferred_team=preferred_team,
        min_duration_s=min_dur,
        prefer_latest=True,
    )
    if setup is None:
        return None
    # Guard against a mid-rally continuation whose detected "formation" only begins AFTER
    # active mid-court play already resumed at `start`.
    if not is_clip_start and not observed_launch and setup["span"][0] > start:
        row_s = frames.get(start, {})
        b_s = (row_s.get("ball") or {}).get("court_ft") if direct(row_s) is not None else None
        if b_s and 8.5 < float(b_s[1]) < length - 8.5:
            # Verify the ball wasn't simply being handed back toward the serving team's baseline
            srv_side = setup["team"]
            moved_to_srv = any(
                direct(frames.get(f, {})) is not None
                and (frames[f].get("ball") or {}).get("court_ft")
                and ((float(frames[f]["ball"]["court_ft"][1]) >= net + 4.0) if srv_side == "A"
                     else (float(frames[f]["ball"]["court_ft"][1]) <= net - 4.0))
                for f in range(start, min(end, setup["span"][1]) + 1)
            )
            if not moved_to_srv:
                return None
    return setup


def _summarize_doubles_cluster(
    frames: Dict[int, Dict[str, Any]],
    cluster: List[int],
    team: str,
    fps: float,
) -> Optional[Dict[str, Any]]:
    net = CourtGeometry.NET_Y_FT
    length = CourtGeometry.LENGTH_FT
    srv_base = length if team == "A" else 0.0
    rcv_base = 0.0 if team == "A" else length
    recv_team = _other(team)

    srv_samples: Dict[int, List[Tuple[float, float]]] = {}
    rcv_samples: Dict[int, List[Tuple[float, float]]] = {}
    ball_near_srv: List[Tuple[int, float, float]] = []

    end_t = sample_time(frames[cluster[-1]], cluster[-1], fps)
    # When a pre-serve setup lasts > 2.5s (e.g. players walked along the baseline into position
    # before settling to serve), compute player positions from the settled final 2.5s slice
    # closest to serve launch so walking-in motion never blurs stacked/unstacked coordinates.
    pos_cluster = [
        f for f in cluster
        if end_t - sample_time(frames[f], f, fps) <= 2.5
    ]
    if len(pos_cluster) < max(3, int(round(0.20 * fps))):
        pos_cluster = cluster
    pos_set = set(pos_cluster)

    for f in cluster:
        row = frames[f]
        if f in pos_set:
            for p in row.get("players", []):
                if p.get("is_coasting") or not p.get("court_ft") or p.get("id") is None:
                    continue
                pid = int(p["id"])
                xy = (float(p["court_ft"][0]), float(p["court_ft"][1]))
                if (xy[1] >= net) == (team == "A"):
                    srv_samples.setdefault(pid, []).append(xy)
                else:
                    rcv_samples.setdefault(pid, []).append(xy)
        ball = row.get("ball") or {}
        if direct(row) is not None and ball.get("court_ft"):
            bxy = (float(ball["court_ft"][0]), float(ball["court_ft"][1]))
            if abs(bxy[1] - srv_base) <= 7.5:
                ball_near_srv.append((f, bxy[0], bxy[1]))

    # Keep the 2 most consistently observed IDs on each half
    srv_top = sorted(srv_samples.items(), key=lambda kv: -len(kv[1]))[:2]
    rcv_top = sorted(rcv_samples.items(), key=lambda kv: -len(kv[1]))[:2]
    if len(srv_top) != 2 or len(rcv_top) != 2:
        return None

    srv_med = {pid: (float(median(p[0] for p in pts)), float(median(p[1] for p in pts))) for pid, pts in srv_top}
    rcv_med = {pid: (float(median(p[0] for p in pts)), float(median(p[1] for p in pts))) for pid, pts in rcv_top}

    # Deep receiver determines the legal diagonal service box ('even' or 'odd')!
    rcv_ranked = sorted(rcv_med.items(), key=lambda kv: abs(kv[1][1] - rcv_base))
    deep_rcv_id, deep_rcv_xy = rcv_ranked[0]
    nvz_rcv_id, nvz_rcv_xy = rcv_ranked[1]
    if abs(deep_rcv_xy[1] - nvz_rcv_xy[1]) < 4.5:
        return None
    diag_box = _box_for_x(recv_team, deep_rcv_xy[0])

    # Serving team partner layout & stacking detection
    raw_layout = {}
    for pid, (mx, _) in srv_med.items():
        b = _box_for_x(team, mx)
        if b is not None:
            raw_layout[pid] = b

    stacked = len(raw_layout) == 2 and len(set(raw_layout.values())) == 1
    partner_layout = {} if stacked or len(raw_layout) < 2 else dict(raw_layout)

    # Prefer ball observations within the last 4.0s of a long setup (actual pre-serve hold/dribbles)
    recent_ball = [
        (bx, by) for f, bx, by in ball_near_srv
        if end_t - sample_time(frames[f], f, fps) <= 4.0
    ]
    ball_pts = recent_ball if recent_ball else [(bx, by) for _, bx, by in ball_near_srv]
    ball_xy = (
        (float(median(p[0] for p in ball_pts)), float(median(p[1] for p in ball_pts)))
        if ball_pts else None
    )

    server_id: Optional[int] = None
    service_box: Optional[str] = diag_box

    if not stacked and partner_layout and diag_box is not None:
        server_id = next((pid for pid, bx in partner_layout.items() if bx == diag_box), None)
    elif ball_xy is not None:
        # Stacked or ambiguous diagonal receiver: use ball proximity at serving baseline
        ranked_s = sorted(srv_med.items(), key=lambda kv: dist(kv[1], ball_xy))
        if dist(ranked_s[0][1], ball_xy) <= 6.0 and dist(ranked_s[1][1], ball_xy) - dist(ranked_s[0][1], ball_xy) >= 2.0:
            server_id = ranked_s[0][0]
            if service_box is None:
                service_box = _box_for_x(team, ranked_s[0][1][0])

    # USAP stacking geometry (Rule 4.A.4/4.A.8): when both serving partners stack on the
    # same half, the non-server stands off near/outside the sideline while the legal server
    # stands inside the service box closer to the centerline.
    if stacked and server_id is None and len(srv_med) == 2:
        mid_x = CourtGeometry.WIDTH_FT / 2.0
        ranked_mid = sorted(srv_med.items(), key=lambda kv: abs(kv[1][0] - mid_x))
        inner_id, inner_xy = ranked_mid[0]
        outer_id, outer_xy = ranked_mid[1]
        outer_at_sideline = outer_xy[0] <= 2.5 or outer_xy[0] >= (CourtGeometry.WIDTH_FT - 2.5)
        inner_in_box = 0.5 <= inner_xy[0] <= (CourtGeometry.WIDTH_FT - 0.5)
        inner_box = _box_for_x(team, inner_xy[0])
        box_ok = diag_box is None or inner_box is None or inner_box == diag_box
        if outer_at_sideline and inner_in_box and box_ok and abs(inner_xy[0] - outer_xy[0]) >= 2.0:
            server_id = inner_id
            if service_box is None:
                service_box = inner_box

    # Cross-check with ball at baseline when non-stacked (veto only on clear contradiction)
    if ball_xy is not None and server_id is not None and not stacked:
        other_id = next((pid for pid in srv_med if pid != server_id), None)
        if other_id is not None:
            d_srv = dist(srv_med[server_id], ball_xy)
            d_oth = dist(srv_med[other_id], ball_xy)
            if d_oth <= 4.0 and d_srv - d_oth >= 4.0:
                # Ball clearly held/struck by the other partner on opposite box -> trust ball
                server_id = other_id
                service_box = partner_layout.get(other_id, service_box)

    if service_box is None and server_id is None:
        return None

    anchor_f = cluster[len(cluster) // 2]
    dur_s = sample_time(frames[cluster[-1]], cluster[-1], fps) - sample_time(frames[cluster[0]], cluster[0], fps)
    return {
        "mode": "doubles",
        "team": team,
        "server_id": server_id,
        "box": service_box,
        "partner_layout": partner_layout,
        "serving_ids": sorted(srv_med.keys()),
        "stacked": stacked,
        "deep_receiver_id": deep_rcv_id,
        "frame_idx": anchor_f,
        "span": (cluster[0], cluster[-1]),
        "duration_s": round(dur_s, 3),
        "ball_corroborated": ball_xy is not None,
    }


def _summarize_singles_cluster(
    frames: Dict[int, Dict[str, Any]],
    cluster: List[int],
    boxes: Dict[int, str],
    fps: float,
    *,
    preferred_team: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    box_counts = Counter(boxes[f] for f in cluster if f in boxes)
    if not box_counts:
        return None
    box, count = box_counts.most_common(1)[0]
    if count < 0.70 * len(cluster):
        return None

    net = CourtGeometry.NET_Y_FT
    length = CourtGeometry.LENGTH_FT
    ids_by_team: Dict[str, Counter] = {"A": Counter(), "B": Counter()}
    ball_team_votes = Counter()
    for f in cluster:
        row = frames[f]
        for p in row.get("players", []):
            if p.get("is_coasting") or not p.get("court_ft") or p.get("id") is None:
                continue
            side = "A" if float(p["court_ft"][1]) >= net else "B"
            ids_by_team[side][int(p["id"])] += 1
        ball = row.get("ball") or {}
        if direct(row) is not None and ball.get("court_ft"):
            by = float(ball["court_ft"][1])
            if abs(by - length) <= 7.0:
                ball_team_votes["A"] += 1
            elif abs(by) <= 7.0:
                ball_team_votes["B"] += 1

    team = preferred_team
    if team not in ("A", "B") and ball_team_votes:
        top_t, top_n = ball_team_votes.most_common(1)[0]
        other_n = ball_team_votes.get(_other(top_t), 0)
        if top_n >= 2 and top_n > 2 * other_n:
            team = top_t
    if team not in ("A", "B") or not ids_by_team[team]:
        return None

    server_id = ids_by_team[team].most_common(1)[0][0]
    anchor_f = cluster[len(cluster) // 2]
    dur_s = sample_time(frames[cluster[-1]], cluster[-1], fps) - sample_time(frames[cluster[0]], cluster[0], fps)
    return {
        "mode": "singles",
        "team": team,
        "server_id": server_id,
        "box": box,
        "partner_layout": {server_id: box},
        "stacked": False,
        "frame_idx": anchor_f,
        "span": (cluster[0], cluster[-1]),
        "duration_s": round(dur_s, 3),
        "ball_corroborated": bool(ball_team_votes.get(team)),
    }


def _sample_kit_descriptors(
    video_path: str,
    frames: Dict[int, Dict[str, Any]],
    span: Tuple[int, int],
    team: str,
    target_ids: Sequence[int],
    max_samples: int = 3,
) -> Dict[int, np.ndarray]:
    """Extract averaged 56-bin HSV upper+lower kit descriptors for `target_ids` inside `span`."""
    lo, hi = span
    net = CourtGeometry.NET_Y_FT
    target_set = set(int(i) for i in target_ids)
    # Pick well-separated clean frames where both players are visible with non-overlapping boxes
    clean_frames = []
    for f in range(lo, hi + 1):
        row = frames.get(f)
        if not row:
            continue
        by_id = {}
        for p in row.get("players", []):
            if p.get("is_coasting") or not p.get("box") or len(p["box"]) < 4 or p.get("id") is None:
                continue
            pid = int(p["id"])
            if pid in target_set:
                by_id[pid] = p["box"]
        if len(by_id) != len(target_set):
            continue
        boxes = list(by_id.values())
        if len(boxes) == 2 and _box_iou(boxes[0], boxes[1]) > 0.05:
            continue
        clean_frames.append((f, by_id))

    if not clean_frames:
        return {}
    if len(clean_frames) > max_samples:
        idxs = np.linspace(0, len(clean_frames) - 1, max_samples, dtype=int)
        picked = [clean_frames[i] for i in idxs]
    else:
        picked = clean_frames

    cap = cv2.VideoCapture(str(video_path))
    descs: Dict[int, List[np.ndarray]] = {pid: [] for pid in target_set}
    try:
        if not cap.isOpened():
            return {}
        for f, by_id in picked:
            if not seek_replay_frame(cap, f, frames):
                continue
            ok, img = cap.read()
            if not ok or img is None:
                continue
            for pid, box in by_id.items():
                feat = _extract_appearance_feature(img, box)
                if feat is not None:
                    descs[pid].append(feat)
    finally:
        cap.release()

    out: Dict[int, np.ndarray] = {}
    for pid, lst in descs.items():
        if lst:
            avg = np.mean(lst, axis=0).astype(np.float32)
            s = float(np.sum(avg))
            out[pid] = (avg / s) if s > 1e-6 else avg
    return out


def verify_player_continuity(
    frames: Dict[int, Dict[str, Any]],
    curr_setup: Dict[str, Any],
    next_setup: Dict[str, Any],
    fps: float,
    *,
    video_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Verify player identity mapping between two same-team serve formations.

    Returns `{verified, id_map, swapped, same_server, partner_took_over, method}`.
    Uses continuous non-crossing tracking first, corroborated/corrected by 2x2 HSV kit Re-ID
    when video is available and teammates crossed or briefly occluded.
    """
    team = curr_setup["team"]
    if next_setup["team"] != team:
        return {"verified": True, "id_map": {}, "swapped": None, "same_server": False,
                "partner_took_over": False, "method": "team_changed"}

    if curr_setup.get("mode") == "singles" or next_setup.get("mode") == "singles":
        return {"verified": True, "id_map": {}, "swapped": None, "same_server": True,
                "partner_took_over": False, "method": "singles"}

    lay1 = curr_setup.get("partner_layout") or {}
    lay2 = next_setup.get("partner_layout") or {}
    ids1 = sorted(int(k) for k in (curr_setup.get("serving_ids") or lay1))
    ids2 = sorted(int(k) for k in (next_setup.get("serving_ids") or lay2))
    f1 = int(curr_setup["frame_idx"])
    f2 = int(next_setup["frame_idx"])

    # 1. Inspect continuous track gaps, kinematic teleports, and close teammate crossings in [f1, f2]
    had_ambiguity = (len(ids1) != 2 or len(ids2) != 2 or ids1 != ids2)
    if not had_ambiguity:
        last_seen = {pid: f1 for pid in ids1}
        last_pos: Dict[int, Tuple[float, float]] = {}
        for f in range(f1, f2 + 1):
            row = frames.get(f, {})
            if row.get("camera_cut") or row.get("court_visible") is False:
                had_ambiguity = True
                break
            now_t = sample_time(row, f, fps)
            pos = {}
            for p in row.get("players", []):
                if p.get("is_coasting") or not p.get("court_ft") or p.get("id") is None:
                    continue
                pid = int(p["id"])
                if pid in last_seen:
                    xy = (float(p["court_ft"][0]), float(p["court_ft"][1]))
                    pos[pid] = xy
                    dt_gap = now_t - sample_time(frames[last_seen[pid]], last_seen[pid], fps)
                    if dt_gap > 0.75:
                        had_ambiguity = True
                        break
                    # Detect silent ID swap / unmarked video cut via impossible human teleport speed
                    if pid in last_pos and 0.0 < dt_gap <= 0.35:
                        if dist(xy, last_pos[pid]) > max(5.5, 28.0 * dt_gap):
                            had_ambiguity = True
                            break
                    last_seen[pid] = f
                    last_pos[pid] = xy
            if had_ambiguity:
                break
            if len(pos) == 2 and dist(pos[ids1[0]], pos[ids1[1]]) <= 2.2:
                # Teammates crossed/huddled closely; verify with kit Re-ID if available
                had_ambiguity = True
        if not had_ambiguity:
            for pid in ids1:
                dt_end = sample_time(frames[f2], f2, fps) - sample_time(frames[last_seen[pid]], last_seen[pid], fps)
                if dt_end > 0.75:
                    had_ambiguity = True
                    break

    id_map: Optional[Dict[int, int]] = None
    method = "ambiguous_identical_kits"

    # 2. Appearance Re-ID check when video is available (corroborates tracks or resolves swaps/blinks)
    if video_path and len(ids1) == 2 and len(ids2) == 2:
        d1 = _sample_kit_descriptors(video_path, frames, curr_setup["span"], team, ids1)
        d2 = _sample_kit_descriptors(video_path, frames, next_setup["span"], team, ids2)
        if len(d1) == 2 and len(d2) == 2:
            a0, a1 = ids1[0], ids1[1]
            b0, b1 = ids2[0], ids2[1]
            cost_direct = _compare_appearance(d1[a0], d2[b0]) + _compare_appearance(d1[a1], d2[b1])
            cost_cross = _compare_appearance(d1[a0], d2[b1]) + _compare_appearance(d1[a1], d2[b0])
            best_cost = min(cost_direct, cost_cross)
            worst_cost = max(cost_direct, cost_cross)
            margin = (worst_cost - best_cost) / 2.0
            ratio = worst_cost / max(1e-6, best_cost)
            if margin >= 0.11 or (margin >= 0.075 and best_cost <= 0.30 and ratio >= 1.65):
                id_map = {a0: b0, a1: b1} if cost_direct < cost_cross else {a0: b1, a1: b0}
                method = "appearance_reid"

    if id_map is None and not had_ambiguity:
        id_map = {pid: pid for pid in ids1}
        method = "continuous_track"

    if id_map is None:
        return {
            "verified": False,
            "id_map": {},
            "swapped": None,
            "same_server": None,
            "partner_took_over": None,
            "method": method,
        }

    swapped = None
    if (len(lay1) == 2 and len(lay2) == 2
            and all(pid in id_map and id_map[pid] in lay2 for pid in lay1)):
        if all(lay1[pid] != lay2[id_map[pid]] for pid in lay1):
            swapped = True
        elif all(lay1[pid] == lay2[id_map[pid]] for pid in lay1):
            swapped = False

    prev_sid = curr_setup.get("server_id")
    next_sid = next_setup.get("server_id")
    same_server = None
    partner_took_over = None
    if prev_sid is not None and next_sid is not None and int(prev_sid) in id_map:
        mapped_prev = id_map[int(prev_sid)]
        same_server = (mapped_prev == int(next_sid))
        partner_took_over = (mapped_prev != int(next_sid))

    return {
        "verified": True,
        "id_map": id_map,
        "swapped": swapped,
        "same_server": same_server,
        "partner_took_over": partner_took_over,
        "method": method,
    }


def check_between_rally_continuity(
    frames: Dict[int, Dict[str, Any]],
    end_frame: int,
    next_serve_frame: int,
    contacts: Sequence[Dict[str, Any]],
    fps: float,
    *,
    max_gap_s: float = 60.0,
    setup_start: Optional[int] = None,
) -> bool:
    """Validate uninterrupted court coverage between two adjacent rallies.

    Allows arbitrary ball blackouts (players holding/collecting the ball between points)
    while rejecting camera cuts, missing-court intervals, or a hidden live cross-net rally.
    When `setup_start` is supplied, hidden-rally ball/kitchen activity checks stop once
    players have already settled into the next serve formation, while cut/teleport checks
    still cover the entire interval through `next_serve_frame`.
    """
    if fps <= 0 or not end_frame < next_serve_frame:
        return False
    if end_frame not in frames or next_serve_frame not in frames:
        return False
    gap_s = sample_time(frames[next_serve_frame], next_serve_frame, fps) - sample_time(frames[end_frame], end_frame, fps)
    if not (0.20 <= gap_s <= max_gap_s):
        return False

    net = CourtGeometry.NET_Y_FT
    prev_t = None
    activity_end = min(next_serve_frame, int(setup_start)) if setup_start is not None else next_serve_frame
    side_events: List[Tuple[float, str]] = []
    active_kitchen_frames = 0
    prev_player_pos: Dict[int, Tuple[float, Tuple[float, float]]] = {}

    for f in range(end_frame, next_serve_frame + 1):
        row = frames.get(f)
        if (not row or row.get("camera_cut") or row.get("court_visible") is False
                or row.get("discontinuity") or row.get("missing_rally")):
            return False
        now = sample_time(row, f, fps)
        if prev_t is not None and not (0.0 < now - prev_t <= max(0.35, 4.0 / fps)):
            return False
        prev_t = now

        # Detect unmarked video jump-cuts via simultaneous multi-player kinematic teleportation
        teleported = 0
        for p in row.get("players", []):
            if p.get("is_coasting") or not p.get("court_ft") or p.get("id") is None:
                continue
            pid = int(p["id"])
            xy = (float(p["court_ft"][0]), float(p["court_ft"][1]))
            if pid in prev_player_pos:
                pt, pxy = prev_player_pos[pid]
                dt_p = now - pt
                if 0.0 < dt_p <= 0.35 and dist(xy, pxy) > max(5.5, 28.0 * dt_p):
                    teleported += 1
            prev_player_pos[pid] = (now, xy)
        if teleported >= 2:
            return False

        if end_frame < f < activity_end:
            if direct(row) is not None and (row.get("ball") or {}).get("court_ft"):
                by = float(row["ball"]["court_ft"][1])
                if abs(by - net) >= 3.0:
                    side = "A" if by > net else "B"
                    side_events.append((now, side))
            # Detect sustained 4-player active kitchen play hidden in the gap
            pls = [p for p in row.get("players", []) if p.get("court_ft") and not p.get("is_coasting")]
            if len(pls) == 4 and all(12.0 <= float(p["court_ft"][1]) <= 32.0 for p in pls):
                if any(float(p.get("speed_mph") or 0.0) >= 6.5 for p in pls):
                    active_kitchen_frames += 1

    # Filter isolated 1-frame detector blips (side flips that bounce back within 0.20s)
    cleaned: List[Tuple[float, str]] = []
    for idx_s, (t_s, s_s) in enumerate(side_events):
        if (0 < idx_s < len(side_events) - 1
                and side_events[idx_s - 1][1] == side_events[idx_s + 1][1] != s_s
                and side_events[idx_s + 1][0] - side_events[idx_s - 1][0] <= 0.20):
            continue
        cleaned.append((t_s, s_s))

    crossings: List[float] = []
    for (_, s1), (t2, s2) in zip(cleaned, cleaned[1:]):
        if s1 != s2:
            crossings.append(t2)

    # Reject if >= 3 clear cross-net ball flights spanning >= 1.5s happened in the gap
    if len(crossings) >= 3 and (crossings[-1] - crossings[0]) >= 1.5:
        return False
    if active_kitchen_frames >= max(10, int(round(2.0 * fps))):
        return False
    return True


def infer_scoreboard_transition(
    curr_setup: Dict[str, Any],
    next_setup: Dict[str, Any],
    *,
    scoring: str,
    server_number: Optional[int],
    id_continuity: Optional[Dict[str, Any]] = None,
    allow_self_calibrate: bool = True,
) -> Optional[Dict[str, Any]]:
    """Map two consecutive verified serve formations to an exact USAP scoreboard transition.

    Returns `{winner_team, transition_kind, reason, calibrated_prev_server_number, swapped}`
    or None if evidence is insufficient or contradictory.
    """
    if scoring not in ("doubles", "singles"):
        return None
    curr_team = curr_setup.get("team")
    next_team = next_setup.get("team")
    if curr_team not in ("A", "B") or next_team not in ("A", "B"):
        return None

    opponent = _other(curr_team)
    next_f = int(next_setup["frame_idx"])
    curr_box = curr_setup.get("box")
    next_box = next_setup.get("box")

    # Case 1: Serving team changed -> SIDE-OUT (receiving team won the rally)
    if next_team != curr_team:
        if scoring == "singles" or server_number == 2:
            return {
                "winner_team": next_team,
                "transition_kind": "SIDE_OUT",
                "calibrated_prev_server_number": None,
                "swapped": None,
                "reason": f"Side-out verified: Team {next_team} lined up to serve at frame {next_f}",
            }
        if scoring == "doubles" and server_number == 1 and allow_self_calibrate:
            return {
                "winner_team": next_team,
                "transition_kind": "SIDE_OUT",
                "calibrated_prev_server_number": 2,
                "swapped": None,
                "reason": f"Side-out verified: Team {next_team} lined up to serve at frame {next_f}",
            }
        return None

    # Case 2: Same team continues serving -> requires known box parity on both serves
    if not curr_box or not next_box:
        return None

    # Sub-case 2a: Same service box -> Let / Replay / Re-serve (0 points).
    # In all USAP formats (singles, doubles S1/S2, stacked or unstacked), a scored point or
    # 1st->2nd server change ALWAYS flips the active service box (even <-> odd).
    if curr_box == next_box:
        if id_continuity and id_continuity.get("verified") and id_continuity.get("swapped") is True:
            return None
        return {
            "winner_team": None,
            "transition_kind": "LET_REPLAY",
            "calibrated_prev_server_number": None,
            "swapped": False,
            "reason": f"Re-serve from same box ({next_box}) at frame {next_f}; no score change",
        }

    # Sub-case 2b: Opposite service box (even <-> odd)
    if scoring == "singles":
        return {
            "winner_team": curr_team,
            "transition_kind": "POINT",
            "calibrated_prev_server_number": None,
            "swapped": True,
            "reason": f"Point verified: Team {curr_team} switched {curr_box}->{next_box} at frame {next_f}",
        }

    # Doubles opposite box:
    # If Server 2 is locked/confirmed (not auto-calibrating), keeping serve on the opposite box
    # uniquely proves POINT even when identical kits prevent player Re-ID (unless Re-ID contradicts).
    if (server_number == 2 and not allow_self_calibrate
            and not (id_continuity and id_continuity.get("verified")
                     and (id_continuity.get("swapped") is False
                          or id_continuity.get("partner_took_over") is True))):
        return {
            "winner_team": curr_team,
            "transition_kind": "POINT",
            "calibrated_prev_server_number": None,
            "swapped": True,
            "reason": f"Point verified: Team {curr_team} (2nd server) moved {curr_box}->{next_box} at frame {next_f}",
        }

    # Otherwise disambiguate POINT (same server swapped) vs 2ND SERVER (partner held) via identity
    if not id_continuity or not id_continuity.get("verified"):
        return None

    swapped = id_continuity.get("swapped")
    same_server = id_continuity.get("same_server")
    partner_took_over = id_continuity.get("partner_took_over")
    prev_sid = curr_setup.get("server_id")
    next_sid = next_setup.get("server_id")

    if swapped is True or (same_server is True and swapped is not False):
        who = f" (P{prev_sid})" if prev_sid is not None else ""
        return {
            "winner_team": curr_team,
            "transition_kind": "POINT",
            "calibrated_prev_server_number": None,
            "swapped": True,
            "reason": f"Point verified: Team {curr_team}{who} swapped {curr_box}->{next_box} for next serve at frame {next_f}",
        }

    if swapped is False or (partner_took_over is True and swapped is not True):
        who = f" (P{next_sid})" if next_sid is not None else ""
        if server_number == 1:
            return {
                "winner_team": opponent,
                "transition_kind": "SECOND_SERVER",
                "calibrated_prev_server_number": None,
                "swapped": False,
                "reason": f"2nd server verified: Team {curr_team} partner{who} took serve ({curr_box}->{next_box}) at frame {next_f}",
            }
        if server_number == 2 and allow_self_calibrate:
            return {
                "winner_team": opponent,
                "transition_kind": "SECOND_SERVER",
                "calibrated_prev_server_number": 1,
                "swapped": False,
                "reason": f"2nd server verified: Team {curr_team} partner{who} took serve ({curr_box}->{next_box}) at frame {next_f}",
            }
        return None

    return None


def _all_clusters(
    matched_frames: List[int],
    frames: Dict[int, Dict[str, Any]],
    fps: float,
    *,
    max_flicker_s: float = 0.35,
) -> List[List[int]]:
    """Split sorted frame indices into contiguous clusters across cuts and flicker gaps."""
    if not matched_frames:
        return []
    clusters: List[List[int]] = [[matched_frames[0]]]
    for f in matched_frames[1:]:
        prev = clusters[-1][-1]
        dt = sample_time(frames[f], f, fps) - sample_time(frames[prev], prev, fps)
        cut_between = any(
            frames.get(k, {}).get("camera_cut") or frames.get(k, {}).get("court_visible") is False
            for k in range(prev + 1, f + 1)
        )
        if cut_between or dt > max_flicker_s:
            clusters.append([f])
        else:
            clusters[-1].append(f)
    return clusters


def _outside_dist_ft(pt: Sequence[float]) -> float:
    x, y = float(pt[0]), float(pt[1])
    return max(-x, x - CourtGeometry.WIDTH_FT, -y, y - CourtGeometry.LENGTH_FT)


def _has_play_between(
    frames: Dict[int, Dict[str, Any]],
    after_f: int,
    before_f: int,
    fps: float,
    *,
    serving_team: Optional[str] = None,
) -> bool:
    """Confirm genuine rally play occurred between two consecutive serve formations."""
    if before_f <= after_f or fps <= 0:
        return False
    dur = sample_time(frames[before_f], before_f, fps) - sample_time(frames[after_f], after_f, fps)
    if dur < 0.75:
        return False
    net = CourtGeometry.NET_Y_FT
    rcv_side = _other(serving_team) if serving_team in ("A", "B") else None

    # 1. Ball evidence: crossed into receiving half or visited both halves in play
    sides_seen = set()
    rcv_obs = 0
    for f in range(after_f, before_f + 1):
        row = frames.get(f)
        if not row or direct(row) is None:
            continue
        b = (row.get("ball") or {}).get("court_ft")
        if not b:
            continue
        by = float(b[1])
        if abs(by - net) >= 2.5:
            s = "A" if by > net else "B"
            sides_seen.add(s)
            if rcv_side is None or s == rcv_side:
                rcv_obs += 1
    if len(sides_seen) >= 2 or (rcv_side is not None and rcv_obs >= 3):
        return True

    # 2. Player-motion evidence (supports rallies where the ball was completely missed):
    #    players leave serve formation and engage in mid-court/kitchen active play for >= 1.0s.
    active_play_frames = 0
    for f in range(after_f, before_f + 1):
        row = frames.get(f)
        if not row or row.get("camera_cut") or row.get("court_visible") is False:
            continue
        if _doubles_formation_side(row) is not None:
            continue
        pls = [p for p in row.get("players", []) if p.get("court_ft") and not p.get("is_coasting")]
        mid_court = sum(1 for p in pls if 8.0 <= float(p["court_ft"][1]) <= 36.0)
        fast = sum(1 for p in pls if float(p.get("speed_mph") or 0.0) >= 5.5)
        if mid_court >= 3 or (mid_court >= 2 and fast >= 1):
            active_play_frames += 1
    return active_play_frames >= max(6, int(round(1.0 * fps)))


def find_all_serve_formations(
    frames: Dict[int, Dict[str, Any]],
    fps: float,
    *,
    min_duration_s: float = 1.15,
    clip_start_min_s: float = 0.20,
) -> List[Dict[str, Any]]:
    """Scan an entire clip chronologically for every distinct serve formation.

    Trims post-serve unstacking using outbound serve crossings, tolerates arbitrary
    between-rally ball gaps, rejects mid-rally coincidental alignments (e.g. deep lobs),
    and deduplicates repositioning pauses with no play between them.
    """
    if not frames or fps <= 0:
        return []
    min_f, max_f = min(frames), max(frames)
    net = CourtGeometry.NET_Y_FT

    by_side: Dict[str, List[int]] = {"A": [], "B": []}
    for f in range(min_f, max_f + 1):
        row = frames.get(f)
        if not row or row.get("camera_cut") or row.get("court_visible") is False:
            continue
        found = _doubles_formation_side(row)
        if found is not None:
            by_side[found[0]].append(f)

    raw_setups: List[Dict[str, Any]] = []
    for side in ("A", "B"):
        for clust in _all_clusters(by_side[side], frames, fps, max_flicker_s=0.35):
            if len(clust) < max(3, int(round(0.18 * fps))):
                continue
            is_clip_start = (clust[0] <= min_f + int(round(1.0 * fps)))
            cross_idx, found_launch = _find_outbound_serve_flight(frames, clust, side, fps)

            has_outbound = cross_idx is not None
            is_tail_only = False
            if cross_idx is not None:
                setup_clust = clust[:cross_idx]
                launch_frame = int(found_launch) if found_launch is not None else int(clust[cross_idx])
            else:
                setup_clust = clust
                launch_frame = int(clust[-1])
                if clust[-1] >= max_f - 2:
                    is_tail_only = True

            if len(setup_clust) < max(3, int(round(0.18 * fps))):
                continue
            dur = sample_time(frames[setup_clust[-1]], setup_clust[-1], fps) - sample_time(
                frames[setup_clust[0]], setup_clust[0], fps
            )
            req_dur = (
                clip_start_min_s if is_clip_start
                else (0.85 if is_tail_only else min_duration_s)
            )
            if dur < req_dur:
                continue

            if is_tail_only:
                if not _is_settled_doubles_cluster(frames, setup_clust, side, strict_baseline=True):
                    continue
            elif not is_clip_start:
                end_t = sample_time(frames[setup_clust[-1]], setup_clust[-1], fps)
                settled_slice = [
                    f for f in setup_clust
                    if end_t - sample_time(frames[f], f, fps) <= 2.5
                ] or setup_clust
                speeds = sorted(
                    float(p.get("speed_mph") or 0.0)
                    for f in settled_slice
                    for p in frames[f].get("players", [])
                    if not p.get("is_coasting")
                )
                if speeds:
                    p90 = speeds[min(len(speeds) - 1, int(0.90 * len(speeds)))]
                    if float(median(speeds)) > 4.5 or p90 > 8.5:
                        continue
                # Reject mid-rally coincidences where a fast live ball is flying inside mid-court
                # well before the supposed serve launch.
                fast_midcourt = sum(
                    1 for f in settled_slice
                    if f < launch_frame - max(2, int(round(0.15 * fps)))
                    and direct(frames[f]) is not None
                    and (frames[f].get("ball") or {}).get("court_ft")
                    and abs(float(frames[f]["ball"]["court_ft"][1]) - net) < 16.0
                    and float((frames[f].get("ball") or {}).get("speed_mph") or 0.0) >= 35.0
                )
                if fast_midcourt >= 2:
                    continue
                if not has_outbound and not _is_settled_doubles_cluster(
                    frames, settled_slice, side, strict_baseline=True
                ):
                    continue

            summary = _summarize_doubles_cluster(frames, setup_clust, side, fps)
            if summary is None:
                continue
            summary["setup_start"] = int(setup_clust[0])
            summary["setup_end"] = int(setup_clust[-1])
            summary["launch_frame"] = int(launch_frame)
            summary["has_outbound_flight"] = bool(has_outbound)
            summary["is_tail_only"] = bool(is_tail_only)
            raw_setups.append(summary)

    # Singles fallback when no doubles setups exist
    if not raw_setups:
        singles_frames: List[int] = []
        singles_boxes: Dict[int, str] = {}
        for f in range(min_f, max_f + 1):
            row = frames.get(f)
            if not row or row.get("camera_cut") or row.get("court_visible") is False:
                continue
            sf = _singles_formation_frame(row)
            if sf is not None:
                singles_frames.append(f)
                singles_boxes[f] = sf[2]
        for clust in _all_clusters(singles_frames, frames, fps, max_flicker_s=0.35):
            if len(clust) < max(3, int(round(0.20 * fps))):
                continue
            dur = sample_time(frames[clust[-1]], clust[-1], fps) - sample_time(frames[clust[0]], clust[0], fps)
            is_clip_start = (clust[0] <= min_f + int(round(1.0 * fps)))
            is_tail_only = (clust[-1] >= max_f - 2)
            req_dur = clip_start_min_s if is_clip_start else (0.85 if is_tail_only else min_duration_s)
            if dur < req_dur:
                continue
            summary = _summarize_singles_cluster(frames, clust, singles_boxes, fps)
            if summary is None:
                continue
            cross_idx, found_launch = _find_outbound_serve_flight(frames, clust, summary["team"], fps)
            summary["setup_start"] = int(clust[0])
            summary["setup_end"] = int(clust[cross_idx - 1]) if (cross_idx and cross_idx > 0) else int(clust[-1])
            summary["launch_frame"] = int(found_launch) if found_launch is not None else int(clust[-1])
            summary["has_outbound_flight"] = bool(cross_idx is not None)
            summary["is_tail_only"] = bool(is_tail_only and cross_idx is None)
            raw_setups.append(summary)

    raw_setups.sort(key=lambda s: (s["setup_start"], s["frame_idx"]))

    # Deduplicate adjacent setups that had NO play between them (e.g., server paused and reset)
    deduped: List[Dict[str, Any]] = []
    for setup in raw_setups:
        if not deduped:
            deduped.append(setup)
            continue
        prev = deduped[-1]
        cut_between = any(
            frames.get(k, {}).get("camera_cut") or frames.get(k, {}).get("court_visible") is False
            for k in range(prev["setup_end"] + 1, setup["setup_start"] + 1)
        )
        if not cut_between and not _has_play_between(
            frames, prev["launch_frame"], setup["setup_start"], fps, serving_team=prev["team"]
        ):
            if setup["has_outbound_flight"] or not prev["has_outbound_flight"]:
                deduped[-1] = setup
        else:
            deduped.append(setup)

    return deduped


def _image_net_y(
    frames: Dict[int, Dict[str, Any]],
    start_f: int,
    end_f: int,
    court: Optional[Dict[str, Any]] = None,
) -> Optional[float]:
    """Estimate image-space Y coordinate of the net midline for 3D-parallax-safe crossing checks."""
    corners = (court or {}).get("corners_px")
    if isinstance(corners, (list, tuple)) and len(corners) == 4:
        try:
            src = np.array([[0.0, 0.0], [20.0, 0.0], [20.0, 44.0], [0.0, 44.0]], dtype=np.float32)
            dst = np.array(corners, dtype=np.float32)
            H = cv2.getPerspectiveTransform(src, dst)
            v = H @ np.array([10.0, 22.0, 1.0], dtype=np.float64)
            if abs(float(v[2])) > 1e-6:
                return float(v[1] / v[2])
        except Exception:
            pass
    net = CourtGeometry.NET_Y_FT
    far_ys: List[float] = []
    near_ys: List[float] = []
    step = max(1, (end_f - start_f) // 30)
    for f in range(start_f, end_f + 1, step):
        row = frames.get(f)
        if not row:
            continue
        for p in row.get("players", []):
            if p.get("is_coasting") or not p.get("court_ft") or not p.get("box") or len(p["box"]) < 4:
                continue
            foot_y = float(p["box"][3])
            if float(p["court_ft"][1]) < net:
                far_ys.append(foot_y)
            else:
                near_ys.append(foot_y)
    if far_ys and near_ys:
        return 0.5 * (float(median(far_ys)) + float(median(near_ys)))
    return None


def _image_side_runs(
    obs: Sequence[Tuple[int, Tuple[float, float], Dict[str, Any]]],
    y_net_px: Optional[float],
    frames: Dict[int, Dict[str, Any]],
    fps: float,
    margin_px: float = 20.0,
) -> List[Tuple[str, int, int]]:
    """Collapse observed ball pixel Y into de-blipped image-space court-half runs ('A'/'B')."""
    if y_net_px is None:
        return []
    pts: List[Tuple[int, str]] = []
    for f, _, b in obs:
        px = b.get("pixel")
        if not px or len(px) < 2:
            continue
        py = float(px[1])
        if abs(py - y_net_px) >= margin_px:
            pts.append((f, "A" if py > y_net_px else "B"))
    cleaned: List[Tuple[int, str]] = []
    for idx_s, (f_s, s_s) in enumerate(pts):
        if (0 < idx_s < len(pts) - 1
                and pts[idx_s - 1][1] == pts[idx_s + 1][1] != s_s
                and sample_time(frames[pts[idx_s + 1][0]], pts[idx_s + 1][0], fps)
                - sample_time(frames[pts[idx_s - 1][0]], pts[idx_s - 1][0], fps) <= 0.25):
            continue
        cleaned.append((f_s, s_s))
    runs: List[Tuple[str, int, int]] = []
    for f_s, s_s in cleaned:
        if runs and runs[-1][0] == s_s:
            runs[-1] = (s_s, runs[-1][1], f_s)
        else:
            runs.append((s_s, f_s, f_s))
    return runs


def _first_disengagement_frame(
    frames: Dict[int, Dict[str, Any]],
    lo: int,
    hi: int,
    fps: float,
) -> Optional[int]:
    """Return the earliest frame in [lo, hi] where sustained post-rally player disengagement begins.

    Detects either:
      1. Confirmed teammate paddle-tap reach (`teammate_reach`),
      2. Sustained same-team teammate huddle (`dist <= 2.35 ft` for >= 0.25s), or
      3. Sustained group reset (`player_states == 'reset'` for >= 0.40s and >= 45% of span).
    """
    if hi < lo or fps <= 0:
        return None
    if teammate_reach(frames, lo, hi, fps) is not None:
        return lo

    net = CourtGeometry.NET_Y_FT
    min_huddle = max(3, int(round(0.25 * fps)))
    huddle_run = 0
    huddle_start: Optional[int] = None
    for f in range(lo, hi + 1):
        row = frames.get(f) or {}
        pls = [p["court_ft"] for p in row.get("players", []) if p.get("court_ft") and not p.get("is_coasting")]
        near = [pt for pt in pls if float(pt[1]) >= net]
        far = [pt for pt in pls if float(pt[1]) < net]
        is_huddle = (
            (len(near) >= 2 and any(dist(near[a], near[b]) <= 2.35 for a in range(len(near)) for b in range(a + 1, len(near))))
            or (len(far) >= 2 and any(dist(far[a], far[b]) <= 2.35 for a in range(len(far)) for b in range(a + 1, len(far))))
        )
        if is_huddle:
            if huddle_run == 0:
                huddle_start = f
            huddle_run += 1
            if huddle_run >= min_huddle:
                return huddle_start
        else:
            huddle_run = 0
            huddle_start = None

    pstates = list(player_states(frames, lo, hi, fps))
    if not pstates:
        return None
    reset_frames = [f for f, st in pstates if st == "reset"]
    min_reset = max(4, int(round(0.40 * fps)))
    if len(reset_frames) >= min_reset and (len(reset_frames) / float(len(pstates))) >= 0.45:
        return reset_frames[0]
    return None


def trim_post_rally_dead_ball(
    frames: Dict[int, Dict[str, Any]],
    start_f: int,
    end_f: int,
    fps: float,
    contacts: Sequence[Dict[str, Any]] = (),
    *,
    followed_by_serve: bool = False,
    next_serving_team: Optional[str] = None,
    court: Optional[Dict[str, Any]] = None,
) -> int:
    """Trim trailing dead-ball rolling, post-point juggling, or toss-backs from a rally window.

    Rule A (all rallies, including final rally): trims a slow rolling dead ball reappearing
    after an off-court exit gap while players disengage/paddle-tap/reset.
    Rule B (only when followed by a verified next serve formation): trims dead-ball handling
    and single toss-backs back to the next server ONLY after verified player disengagement
    and NEVER across active back-and-forth play (checked in both 3D court_ft and image space).
    """
    if not frames or fps <= 0 or end_f <= start_f:
        return end_f

    obs: List[Tuple[int, Tuple[float, float], Dict[str, Any]]] = []
    for f in range(start_f, end_f + 1):
        row = frames.get(f)
        if not row or direct(row) is None:
            continue
        b = row.get("ball") or {}
        pt = b.get("court_ft")
        if pt:
            obs.append((f, (float(pt[0]), float(pt[1])), b))
    if len(obs) < 4:
        return end_f

    net = CourtGeometry.NET_Y_FT
    y_net_px = _image_net_y(frames, start_f, end_f, court=court)
    paddle_hits = [
        int(c["frame_idx"]) for c in contacts
        if c.get("kind") in ("paddle_hit", "paddle_contact")
        and c.get("verified") is not False
        and start_f <= int(c.get("frame_idx", -1)) <= end_f
    ]
    eff_end = end_f

    def _tail_has_active_exchange(tail_obs: Sequence[Tuple[int, Tuple[float, float], Dict[str, Any]]], lo_f: int, hi_f: int) -> bool:
        # 1. Two-team verified paddle hits in the tail => live rally exchange
        hit_teams = {
            c.get("team") for c in contacts
            if c.get("kind") in ("paddle_hit", "paddle_contact")
            and c.get("verified") is not False
            and lo_f <= int(c.get("frame_idx", -1)) <= hi_f
            and c.get("team") in ("A", "B")
        }
        if len(hit_teams) >= 2:
            return True
        # 2. >1 net crossing in court_ft => back-and-forth exchange
        c_sides = ["A" if pt[1] >= net else "B" for _, pt, _ in tail_obs if abs(pt[1] - net) >= 2.5]
        if sum(1 for a, b in zip(c_sides, c_sides[1:]) if a != b) > 1:
            return True
        # 3. >1 net crossing in image-space pixel Y => immune to 3D ballistic lift drift!
        img_runs = _image_side_runs(tail_obs, y_net_px, frames, fps)
        if len(img_runs) >= 3:
            return True
        return False

    # --- Rule A: Post-rally slow dead-ball roll after an off-court exit gap ---
    for i in range(len(obs) - 1, 0, -1):
        f_prev, _, b_prev = obs[i - 1]
        f_next, _, b_next = obs[i]
        gap_s = sample_time(frames[f_next], f_next, fps) - sample_time(frames[f_prev], f_prev, fps)
        if gap_s < 0.40:
            continue
        if sample_time(frames[f_prev], f_prev, fps) - sample_time(frames[start_f], start_f, fps) < 0.60:
            break
        pre_exit = any(_outside_dist_ft(pt) >= 1.5 for _, pt, _ in obs[max(0, i - 3):i])
        if not pre_exit:
            continue
        tail = [o for o in obs[i:] if o[0] <= eff_end]
        if not tail:
            continue
        same_tid = (
            b_prev.get("track_id") is not None
            and b_next.get("track_id") is not None
            and b_prev.get("track_id") == b_next.get("track_id")
        )
        if same_tid and gap_s < 0.55:
            continue
        tail_sides = {"A" if pt[1] >= net else "B" for _, pt, _ in tail if abs(pt[1] - net) >= 2.0}
        if len(tail_sides) >= 2:
            continue
        if any(f_next <= hf <= eff_end for hf in paddle_hits):
            continue
        tail_speeds = [float(b["speed_mph"]) for _, _, b in tail if b.get("speed_mph") is not None]
        if tail_speeds and float(median(tail_speeds)) > 12.5:
            continue
        pstates = list(player_states(frames, f_prev, eff_end, fps))
        reset_cnt = sum(1 for _, st in pstates if st == "reset")
        has_tap = teammate_reach(frames, f_prev, eff_end, fps) is not None
        if has_tap or reset_cnt >= max(8, int(round(0.65 * fps))):
            eff_end = f_prev
            obs = [o for o in obs if o[0] <= eff_end]
            break

    if not followed_by_serve or len(obs) < 4:
        return eff_end

    # --- Rule B1: Trailing dead-ball pickup/pause gap (>= 0.35s) + optional single toss-back ---
    for i in range(len(obs) - 1, 0, -1):
        f_prev = obs[i - 1][0]
        f_next = obs[i][0]
        gap_s = sample_time(frames[f_next], f_next, fps) - sample_time(frames[f_prev], f_prev, fps)
        if gap_s < 0.35:
            continue
        if sample_time(frames[f_prev], f_prev, fps) - sample_time(frames[start_f], start_f, fps) < 0.60:
            break
        tail = [o for o in obs[i:] if o[0] <= eff_end]
        if not tail:
            continue
        if _tail_has_active_exchange(tail, f_next, eff_end):
            break
        # Require verified player disengagement either across the tail or spanning the pause gap
        dis_tail = _first_disengagement_frame(frames, f_next, eff_end, fps)
        pause_lo = max(start_f, f_prev - int(round(0.55 * fps)))
        pause_hi = min(eff_end, f_next + int(round(0.85 * fps)))
        dis_pause = _first_disengagement_frame(frames, pause_lo, pause_hi, fps)
        if dis_tail is None and dis_pause is None:
            continue
        # For shorter gaps (< 0.55s), require the ball right before the gap was already slowing/dead
        # or players were already huddling/resetting before the gap, so fast mid-rally dropouts are never trimmed.
        if gap_s < 0.55:
            pre_lo = max(start_f, f_prev - int(round(0.50 * fps)))
            pre_spds = [
                float(b["speed_mph"]) for f_o, _, b in obs[:i]
                if f_o >= pre_lo and b.get("speed_mph") is not None
            ]
            pre_slow = bool(pre_spds) and float(median(pre_spds)) <= 18.0
            pre_dis = _first_disengagement_frame(frames, pre_lo, f_prev, fps) is not None
            if not (pre_slow or pre_dis):
                continue
        eff_end = f_prev
        obs = [o for o in obs if o[0] <= eff_end]

    if len(obs) < 4:
        return eff_end

    # --- Rule B2: Sustained slow single-side dead-ball hold (>= 1.5s) WITH player disengagement ---
    # Never trims active fast volleys or 3D-parallax-drifted dink exchanges.
    side_pts = [(f, "A" if pt[1] >= net else "B") for f, pt, _ in obs if abs(pt[1] - net) >= 2.0]
    cleaned_sides: List[Tuple[int, str]] = []
    for idx_s, (f_s, s_s) in enumerate(side_pts):
        if (0 < idx_s < len(side_pts) - 1
                and side_pts[idx_s - 1][1] == side_pts[idx_s + 1][1] != s_s
                and sample_time(frames[side_pts[idx_s + 1][0]], side_pts[idx_s + 1][0], fps)
                - sample_time(frames[side_pts[idx_s - 1][0]], side_pts[idx_s - 1][0], fps) <= 0.25):
            continue
        cleaned_sides.append((f_s, s_s))

    runs: List[Tuple[str, int, int]] = []
    for f_s, s_s in cleaned_sides:
        if runs and runs[-1][0] == s_s:
            runs[-1] = (s_s, runs[-1][1], f_s)
        else:
            runs.append((s_s, f_s, f_s))

    if len(runs) >= 2:
        hold_idx = None
        last_side, last_lo, last_hi = runs[-1]
        last_dur = sample_time(frames[last_hi], last_hi, fps) - sample_time(frames[last_lo], last_lo, fps)
        if last_dur >= 1.5 and len(runs) >= 2:
            hold_idx = len(runs) - 1
        elif len(runs) >= 3 and (next_serving_team is None or last_side == next_serving_team):
            prev_side, prev_lo, prev_hi = runs[-2]
            prev_dur = sample_time(frames[prev_hi], prev_hi, fps) - sample_time(frames[prev_lo], prev_lo, fps)
            if prev_dur >= 1.5 and last_dur <= 3.0:
                hold_idx = len(runs) - 2

        if hold_idx is not None and hold_idx >= 1:
            _, hold_lo, hold_hi = runs[hold_idx]
            if sample_time(frames[hold_lo], hold_lo, fps) - sample_time(frames[start_f], start_f, fps) >= 0.75:
                hold_obs = [o for o in obs if hold_lo <= o[0] <= hold_hi]
                tail_obs = [o for o in obs if o[0] >= hold_lo]
                # Veto if image-space pixel Y shows active cross-net play during the supposed hold/tail!
                img_hold_runs = _image_side_runs(hold_obs, y_net_px, frames, fps)
                hold_speeds = [float(b["speed_mph"]) for _, _, b in hold_obs if b.get("speed_mph") is not None]
                hold_slow = (not hold_speeds) or (float(median(hold_speeds)) <= 18.0)
                dis_f = _first_disengagement_frame(frames, hold_lo, eff_end, fps)
                if (len(img_hold_runs) <= 1 and hold_slow and dis_f is not None
                        and not _tail_has_active_exchange(tail_obs, hold_lo + int(round(0.35 * fps)), eff_end)):
                    # Never trim earlier than verified player disengagement
                    cap_f = min(eff_end, max(hold_lo + int(round(0.45 * fps)), dis_f))
                    last_live = max((f for f, _, _ in obs if f <= cap_f), default=cap_f)
                    if last_live > start_f:
                        eff_end = last_live

    return eff_end


def _is_inter_rally_dead_ball_window(
    window: Tuple[int, int],
    next_setup: Dict[str, Any],
    frames: Dict[int, Dict[str, Any]],
    fps: float,
    contacts: Sequence[Dict[str, Any]],
) -> bool:
    """Return True when `window` is purely dead-ball handling / toss-back right before `next_setup`."""
    ws, we = window
    setup_start = int(next_setup["setup_start"])
    launch_f = int(next_setup["launch_frame"])
    # Must end before/at the next serve launch and overlap or sit close before the setup
    if we > launch_f + int(round(0.25 * fps)):
        return False
    gap_to_setup = sample_time(frames[setup_start], setup_start, fps) - sample_time(frames[we], we, fps) if we < setup_start else 0.0
    if gap_to_setup > 3.0:
        return False
    dur = sample_time(frames[we], we, fps) - sample_time(frames[ws], ws, fps)
    if dur > 4.5:
        return False

    net = CourtGeometry.NET_Y_FT
    sides = [
        "A" if float(frames[f]["ball"]["court_ft"][1]) >= net else "B"
        for f in range(ws, we + 1)
        if direct(frames.get(f, {})) is not None
        and (frames[f].get("ball") or {}).get("court_ft")
        and abs(float(frames[f]["ball"]["court_ft"][1]) - net) >= 2.5
    ]
    crossings = sum(1 for a, b in zip(sides, sides[1:]) if a != b)
    if crossings > 1:
        return False
    hit_teams = {
        c.get("team") for c in contacts
        if c.get("kind") in ("paddle_hit", "paddle_contact")
        and c.get("verified") is not False
        and ws <= int(c.get("frame_idx", -1)) <= we
        and c.get("team") in ("A", "B")
    }
    if len(hit_teams) >= 2:
        return False

    # Confirm players are resetting or already entering the next serve setup during this fragment
    pstates = list(player_states(frames, ws, we, fps))
    reset_frac = (sum(1 for _, st in pstates if st == "reset") / float(len(pstates))) if pstates else 0.0
    overlaps_setup = we >= setup_start
    return reset_frac >= 0.50 or (overlaps_setup and crossings == 0)


def reconcile_formation_rallies(
    windows: List[Tuple[int, int]],
    starts: Dict[int, str],
    observed_serves: set,
    frames: Dict[int, Dict[str, Any]],
    fps: float,
    *,
    contacts: Sequence[Dict[str, Any]] = (),
    service_links: Optional[Dict[Tuple[int, int], Dict[str, Any]]] = None,
    court: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Tuple[int, int]], Dict[int, str], set, Dict[Tuple[int, int], Dict[str, Any]]]:
    """Incrementally refine rally windows using detected serve formations without discarding
    already-separated real rallies.

    1. Splits merged windows when a settled mid-clip serve formation occurs inside a window.
    2. Drops pure inter-rally dead-ball fragments sitting inside a reset before a serve setup.
    3. Synthesizes a rally window when players clearly played a completely ball-less rally
       between two consecutive serve formations.
    4. Trims confirmed post-exit rolling dead balls at the tail of the final rally.
    """
    if not frames or fps <= 0:
        return windows, starts, observed_serves, {}

    all_setups = find_all_serve_formations(frames, fps)
    playable = [s for s in all_setups if not s.get("is_tail_only")]
    tail_setup = all_setups[-1] if (all_setups and all_setups[-1].get("is_tail_only")) else None

    min_f = min(frames)
    work = list(windows)
    new_starts = dict(starts)
    new_observed = set(observed_serves)

    # 1. Split any merged window that contains a settled mid-clip serve formation strictly inside it
    mid_setups = [s for s in playable if s["setup_start"] > min_f + int(round(1.0 * fps))]
    for setup in mid_setups:
        s_start = int(setup["setup_start"])
        s_launch = int(setup["launch_frame"])
        next_work: List[Tuple[int, int]] = []
        for ws, we in work:
            if (ws + int(round(0.75 * fps)) < s_start
                    and s_launch < we - int(round(0.35 * fps))):
                # Split merged window into [ws, prev_end] and [launch_start, we]
                prev_raw_end = max(
                    (f for f in range(ws, s_start)
                     if direct(frames.get(f, {})) is not None and (frames[f].get("ball") or {}).get("court_ft")),
                    default=s_start - 1,
                )
                prev_end = trim_post_rally_dead_ball(
                    frames, ws, prev_raw_end, fps, contacts,
                    followed_by_serve=True, next_serving_team=setup["team"], court=court,
                )
                prev_end = max(ws + 1, min(s_start - 1, prev_end))

                launch_start = s_launch
                if direct(frames.get(launch_start, {})) is None:
                    first_ball = next(
                        (f for f in range(launch_start, min(we, launch_start + int(round(0.6 * fps))) + 1)
                         if direct(frames.get(f, {})) is not None and (frames[f].get("ball") or {}).get("court_ft")),
                        None,
                    )
                    if first_ball is not None:
                        launch_start = first_ball

                next_work.append((ws, prev_end))
                if launch_start < we:
                    next_work.append((launch_start, we))
                    new_starts[launch_start] = setup["team"]
                if service_links and (ws, we) in service_links:
                    service_links.pop((ws, we), None)
            else:
                next_work.append((ws, we))
        work = next_work

    # 2. Drop pure inter-rally dead-ball fragments sitting right before a detected serve formation
    if mid_setups and len(work) >= 2:
        filtered: List[Tuple[int, int]] = []
        for idx_w, w in enumerate(work):
            ws, we = w
            if ws in new_starts or ws == min_f or idx_w == 0:
                filtered.append(w)
                continue
            following_setup = next(
                (s for s in mid_setups if s["launch_frame"] >= we - int(round(0.25 * fps))),
                None,
            )
            if (following_setup is not None
                    and _is_inter_rally_dead_ball_window(w, following_setup, frames, fps, contacts)):
                if service_links and w in service_links:
                    service_links.pop(w, None)
                continue
            filtered.append(w)
        work = filtered

    # 3. Synthesize a window for any completely ball-less rally between two consecutive serve setups
    if len(playable) >= 2:
        for s_curr, s_next in zip(playable, playable[1:]):
            lo = int(s_curr["launch_frame"])
            hi = int(s_next["setup_start"]) - 1
            if hi <= lo:
                continue
            covered = any(
                not (we < lo - int(round(0.5 * fps)) or ws > hi)
                for ws, we in work
            )
            if not covered and _has_play_between(frames, lo, hi, fps, serving_team=s_curr["team"]):
                win = (lo, hi)
                work.append(win)
                new_starts[lo] = s_curr["team"]
        work.sort(key=lambda item: item[0])

    # 4. Trim confirmed post-exit rolling dead balls on the final window (Rule A)
    if work:
        w0, w1 = work[-1]
        trimmed_end = trim_post_rally_dead_ball(
            frames, w0, w1, fps, contacts,
            followed_by_serve=False,
            next_serving_team=(tail_setup["team"] if tail_setup else None),
            court=court,
        )
        if w0 < trimmed_end < w1:
            work[-1] = (w0, trimmed_end)
            if service_links and (w0, w1) in service_links:
                service_links[(w0, trimmed_end)] = service_links.pop((w0, w1))

    # 5. Associate each detected serve formation with its corresponding rally window
    setups_by_window: Dict[Tuple[int, int], Dict[str, Any]] = {}
    used_setups = set()
    for idx_w, w in enumerate(work):
        ws, we = w
        prev_end = work[idx_w - 1][1] if idx_w > 0 else (min_f - 1)
        best_idx = None
        for idx_s, s in enumerate(playable):
            if idx_s in used_setups:
                continue
            s_start, s_launch = int(s["setup_start"]), int(s["launch_frame"])
            if s_launch < prev_end or s_start > we:
                continue
            # Setup precedes/starts this window cleanly. At clip start (ws == min_f), only
            # pre-bind a formation with an observed outbound serve flight so a mid-rally clip
            # opening doesn't override the opening team inferred from ball flight.
            if ws == min_f and not s.get("has_outbound_flight"):
                continue
            if (s_start <= ws + int(round(1.0 * fps))
                    and s_launch >= ws - int(round(1.0 * fps))
                    and s_launch <= we):
                best_idx = idx_s
                break
        if best_idx is not None:
            used_setups.add(best_idx)
            matched_setup = playable[best_idx]
            setups_by_window[w] = matched_setup
            if ws > min_f and ws not in new_starts and matched_setup.get("has_outbound_flight"):
                new_starts[ws] = matched_setup["team"]

    return work, new_starts, new_observed, setups_by_window
