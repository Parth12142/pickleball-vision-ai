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
        clust = _longest_cluster(by_side[side], frames, fps, prefer_latest=prefer_latest)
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
        # Trim any post-serve unstacking frames: once the ball has launched from the serving
        # half and crossed the net into the receiving half, players may slide/unstack while
        # still near the baseline waiting for the return.
        net = CourtGeometry.NET_Y_FT
        if not require_settled:
            seen_srv_side = False
            cross_idx = None
            for idx_c, fc in enumerate(best_cluster):
                row_c = frames[fc]
                ball_c = row_c.get("ball") or {}
                if direct(row_c) is not None and ball_c.get("court_ft"):
                    by = float(ball_c["court_ft"][1])
                    on_srv = (by >= net + 2.0) if best_team == "A" else (by <= net - 2.0)
                    on_rcv = (by <= net - 2.0) if best_team == "A" else (by >= net + 2.0)
                    if on_srv:
                        seen_srv_side = True
                    elif seen_srv_side and on_rcv:
                        cross_idx = idx_c
                        break
            if cross_idx is not None:
                trimmed = best_cluster[:cross_idx]
                if len(trimmed) >= max(3, int(round(0.20 * fps))):
                    dur_tr = sample_time(frames[trimmed[-1]], trimmed[-1], fps) - sample_time(frames[trimmed[0]], trimmed[0], fps)
                    if dur_tr >= min_duration_s:
                        best_cluster = trimmed
                else:
                    return None

        if require_settled:
            # Verify players settled into stationary/walking setup (not mid-rally running)
            speeds = [
                float(p.get("speed_mph") or 0.0)
                for f in best_cluster
                for p in frames[f].get("players", [])
                if not p.get("is_coasting")
            ]
            if speeds and float(median(speeds)) > 4.5:
                return None
            # Reject if active cross-net ball flight is happening during the tail setup
            ball_sides = [
                "A" if float(frames[f]["ball"]["court_ft"][1]) >= net else "B"
                for f in best_cluster
                if direct(frames[f]) is not None
                and (frames[f].get("ball") or {}).get("court_ft")
                and abs(float(frames[f]["ball"]["court_ft"][1]) - net) >= 2.5
            ]
            if len(set(ball_sides)) >= 2:
                return None

        return _summarize_doubles_cluster(frames, best_cluster, best_team, fps)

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
    lo = max(lo_floor, start - int(round(3.5 * fps)))
    is_clip_start = (start == min_f)
    min_dur = 0.16 if is_clip_start else 0.30

    net = CourtGeometry.NET_Y_FT
    length = CourtGeometry.LENGTH_FT
    if observed_launch:
        # Serve launch frame is known: strictly cap before any post-serve unstacking slide.
        hi = min(end, start + int(round(0.18 * fps)))
    else:
        # Inspect opening observed ball samples to find baseline launch & net crossing
        scan_hi = min(end, start + int(round(2.5 * fps)))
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
            if y0 >= length - 8.5:
                # Ball starts at Team A baseline: cap when it approaches/crosses net
                cross_f = next((f for f, y in first_balls if y <= net + 2.0), None)
                if cross_f is not None:
                    hi = min(end, cross_f)
                else:
                    hi = min(end, start + int(round(1.6 * fps)))
            elif y0 <= 8.5:
                # Ball starts at Team B baseline: cap when it approaches/crosses net
                cross_f = next((f for f, y in first_balls if y >= net - 2.0), None)
                if cross_f is not None:
                    hi = min(end, cross_f)
                else:
                    hi = min(end, start + int(round(1.6 * fps)))
            elif not is_clip_start and (f0 - start) <= int(round(0.25 * fps)):
                # Ball starts already in mid-court (between 8.5 and 35.5 ft): could be a
                # mid-rally resumption after a tracking gap, OR a pre-serve dead-ball toss.
                # Only trust formations established BEFORE or AT `start`, unless a slow
                # dead-ball roll brings the ball back toward a baseline.
                hi = min(end, start + int(round(0.20 * fps)))
                # Check if ball is returning to a baseline (dead-ball handoff to server)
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
    ball_near_srv: List[Tuple[float, float]] = []

    for f in cluster:
        row = frames[f]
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
                ball_near_srv.append(bxy)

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

    ball_xy = (
        (float(median(p[0] for p in ball_near_srv)), float(median(p[1] for p in ball_near_srv)))
        if ball_near_srv else None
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
        inner_in_box = 3.0 <= inner_xy[0] <= (CourtGeometry.WIDTH_FT - 3.0)
        if outer_at_sideline and inner_in_box and abs(inner_xy[0] - outer_xy[0]) >= 2.0:
            server_id = inner_id
            if service_box is None:
                service_box = _box_for_x(team, inner_xy[0])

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
    max_gap_s: float = 25.0,
) -> bool:
    """Validate uninterrupted court coverage between two adjacent rallies.

    Allows arbitrary ball blackouts (players holding/collecting the ball between points)
    while rejecting camera cuts, missing-court intervals, or a hidden live cross-net rally.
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
    last_ball_side: Optional[str] = None
    crossings: List[float] = []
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

        if end_frame < f < next_serve_frame:
            if direct(row) is not None and (row.get("ball") or {}).get("court_ft"):
                by = float(row["ball"]["court_ft"][1])
                if abs(by - net) >= 3.0:
                    side = "A" if by > net else "B"
                    if last_ball_side is not None and side != last_ball_side:
                        crossings.append(now)
                    last_ball_side = side
            # Detect sustained 4-player active kitchen play hidden in the gap
            pls = [p for p in row.get("players", []) if p.get("court_ft") and not p.get("is_coasting")]
            if len(pls) == 4 and all(12.0 <= float(p["court_ft"][1]) <= 32.0 for p in pls):
                if any(float(p.get("speed_mph") or 0.0) >= 6.5 for p in pls):
                    active_kitchen_frames += 1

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
