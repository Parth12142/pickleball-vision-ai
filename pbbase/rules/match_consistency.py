"""Cross-rally USAP match-state consistency and server-formation inference.

Uses observable next-rally serving evidence (serving team, service box parity,
tracked server ID, and partner side-switching) to uniquely resolve an otherwise
ambiguous rally outcome without guessing:

  - Singles:
      * next_team == serving  -> serving team won a point
      * next_team != serving  -> receiving team won (side-out)
  - Doubles, 2nd server:
      * next_team != serving  -> receiving team won (side-out)
      * next_team == serving  -> serving team won a point (provided box parity
                                 did not visibly repeat unchanged)
  - Doubles, 1st server:
      * next_team != serving  -> abstain (1st server cannot side-out in 1 rally)
      * next_team == serving  -> uniquely resolved ONLY when tracked player IDs
                                 and/or partner side-swap prove either:
                                   - same server moved even<->odd (and partners
                                     swapped sides if both tracked) -> point
                                   - partner took over in opposite box without
                                     partners swapping sides -> 2nd server
"""
from math import dist
from statistics import median
from typing import Any, Dict, Optional, Tuple

from pbbase.court.homography import CourtGeometry
from pbbase.rules.player_serve_scoring import (
    check_between_rally_continuity,
    detect_serve_formation_window,
    detect_window_serve_formation,
    verify_player_continuity,
)
from pbbase.rules.player_state import is_doubles_serve_formation
from pbbase.tracking.bounce_crops import direct
from pbbase.tracking.timing import sample_time


def service_box_for_position(team: str, court_x_ft: float, margin_ft: float = 0.75) -> Optional[str]:
    """Map court X coordinate to 'even' (right) or 'odd' (left) box from the server's view."""
    mid = CourtGeometry.WIDTH_FT / 2.0
    if abs(float(court_x_ft) - mid) < margin_ft:
        return None
    if team == "A":
        return "even" if float(court_x_ft) > mid else "odd"
    if team == "B":
        return "even" if float(court_x_ft) < mid else "odd"
    return None


def describe_serve_formation(
    frames: Dict[int, Dict[str, Any]],
    serve_frame: int,
    team: str,
    fps: float,
) -> Optional[Dict[str, Any]]:
    """Summarize the serving team's baseline server ID, service box, and partner layout."""
    if team not in ("A", "B") or not frames:
        return None
    span_pre = max(2, int(round(0.25 * fps)))
    span_post = max(1, int(round(0.15 * fps)))
    net_y = CourtGeometry.NET_Y_FT
    length_y = CourtGeometry.LENGTH_FT

    player_samples: Dict[int, list] = {}
    ball_launch_pts = []

    for f in range(serve_frame - span_pre, serve_frame + span_post + 1):
        row = frames.get(f)
        if not row:
            continue
        ball = row.get("ball") or {}
        if (
            f >= serve_frame - 1
            and f <= serve_frame + 2
            and ball.get("court_ft")
            and not ball.get("interpolated")
        ):
            ball_launch_pts.append((float(ball["court_ft"][0]), float(ball["court_ft"][1])))
        for p in row.get("players", []):
            if p.get("is_coasting") or not p.get("court_ft") or p.get("id") is None:
                continue
            px, py = float(p["court_ft"][0]), float(p["court_ft"][1])
            p_team = "A" if py >= net_y else "B"
            if p_team != team:
                continue
            player_samples.setdefault(int(p["id"]), []).append((px, py))

    if not player_samples:
        return None

    medians: Dict[int, Tuple[float, float]] = {
        pid: (float(median(p[0] for p in pts)), float(median(p[1] for p in pts)))
        for pid, pts in player_samples.items()
    }

    # Build partner left/right layout when two players on the team stand on opposite boxes
    partner_layout: Dict[int, str] = {}
    for pid, (mx, _) in medians.items():
        box = service_box_for_position(team, mx)
        if box is not None:
            partner_layout[pid] = box
    if len(partner_layout) == 2 and len(set(partner_layout.values())) < 2:
        partner_layout = {}

    # Identify baseline server candidate
    baseline_y = length_y if team == "A" else 0.0
    baseline_cands = [
        (pid, xy)
        for pid, xy in medians.items()
        if (xy[1] >= length_y - 6.5 if team == "A" else xy[1] <= 6.5)
    ]

    ball_xy = (
        (float(median(p[0] for p in ball_launch_pts)), float(median(p[1] for p in ball_launch_pts)))
        if ball_launch_pts
        else None
    )

    server_id: Optional[int] = None
    server_box: Optional[str] = None
    if len(baseline_cands) == 1:
        server_id, sxy = baseline_cands[0]
        server_box = service_box_for_position(team, sxy[0])
    elif len(baseline_cands) >= 2 and ball_xy is not None:
        ranked = sorted(baseline_cands, key=lambda item: dist(item[1], ball_xy))
        d0 = dist(ranked[0][1], ball_xy)
        d1 = dist(ranked[1][1], ball_xy)
        if d0 <= 6.5 and d1 - d0 >= 2.0:
            server_id, sxy = ranked[0]
            server_box = service_box_for_position(team, sxy[0])

    if server_box is None and ball_xy is not None:
        if abs(ball_xy[1] - baseline_y) <= 7.5:
            server_box = service_box_for_position(team, ball_xy[0])

    if server_id is None and server_box is None and not partner_layout:
        return None
    return {
        "team": team,
        "server_id": server_id,
        "box": server_box,
        "partner_layout": partner_layout,
    }


def _partners_swapped(
    prev_layout: Optional[Dict[Any, str]],
    next_layout: Optional[Dict[Any, str]],
) -> Optional[bool]:
    """Return True if the same two player IDs swapped even<->odd boxes, False if unchanged, None if unknown."""
    if not prev_layout or not next_layout:
        return None
    p1 = {int(k): v for k, v in prev_layout.items() if v in ("even", "odd")}
    p2 = {int(k): v for k, v in next_layout.items() if v in ("even", "odd")}
    shared = sorted(set(p1) & set(p2))
    if len(shared) != 2 or len(set(p1.values())) != 2 or len(set(p2.values())) != 2:
        return None
    if all(p1[pid] != p2[pid] for pid in shared):
        return True
    if all(p1[pid] == p2[pid] for pid in shared):
        return False
    return None


def _ready_server(frames, f, side, fps):
    """Require a stable doubles setup and the ball at the identified baseline player."""
    if not is_doubles_serve_formation(frames, f, side):
        return None
    form = describe_serve_formation(frames, f, side, fps)
    if not form or not form["box"] or form["server_id"] is None:
        return None
    seen = 0
    for k in range(f - max(2, round(.20 * fps)), f + 1):
        row = frames.get(k, {})
        ball = row.get("ball") or {}
        if (not is_doubles_serve_formation(frames, k, side) or not ball.get("court_ft") or not direct(row)):
            continue
        if any(p.get("id") == form["server_id"] and p.get("court_ft") and not p.get("is_coasting")
               and service_box_for_position(side, p["court_ft"][0]) == form["box"]
               and dist(p["court_ft"], ball["court_ft"]) <= 4 for p in row["players"]):
            seen += 1
    return form if seen >= max(2, round(.10 * fps)) else None


def _opening_hit(frames, contacts, start, end, side, fps):
    """Find a serve after baseline dribbles when fitted depth missed its crossing.

    Only used for score corroboration. Never split a rally on this evidence.
    """
    y = CourtGeometry.LENGTH_FT if side == "A" else 0
    for hit in contacts:
        f = hit.get("frame_idx")
        if (hit.get("kind") not in ("paddle_contact", "paddle_hit") or hit.get("team") != side
                or hit.get("verified") is False or hit.get("player_id") is None or f not in frames
                or not start <= f <= min(end, start + 5*fps)):
            continue
        form = _ready_server(frames, f, side, fps)
        if not form or form["server_id"] != hit["player_id"] or not direct(frames[f]):
            continue
        # Earlier play or a mid-rally baseline drive cannot establish an opening.
        if any(abs(b["court_ft"][1]-y) > 7 for k in range(start, f)
               if (b := frames.get(k, {}).get("ball")) and b.get("court_ft")
               and not b.get("interpolated")):
            continue
        last = None
        across = 0
        in_flight = 0
        for k in range(f, min(end, f + round(1.6*fps))+1):
            b = frames[k].get("ball") or {}
            if not b.get("court_ft") or not direct(frames[k]):
                continue
            x, depth = b["court_ft"]
            progress = (depth-y) * (1 if side == "B" else -1)
            t = sample_time(frames[k], k, fps)
            if not last and (k != f or abs(progress) > 7):
                break
            if last and (not 0 < t-last[0] <= .22 or progress < last[1]-1
                         or dist(b["court_ft"], last[2]) > 300*(t-last[0])):
                break
            last = t, progress, b["court_ft"]
            if 7 < progress < CourtGeometry.NET_Y_FT:
                in_flight += 1
            if progress > CourtGeometry.NET_Y_FT + 2 and 0 <= x <= CourtGeometry.WIDTH_FT:
                across += 1
                if across >= 3 and in_flight >= 3:
                    return f
    return None


def continuous_service_interval(frames, start, end, following, contacts, fps):
    """Reject edits, time jumps and evidence of play between adjacent service windows."""
    if fps <= 0 or not start <= end < following:
        return False
    previous = None
    last_seen = end
    for k in range(start, following+1):
        row = frames.get(k)
        if (not row or row.get("camera_cut") or row.get("court_visible") is False
                or row.get("discontinuity") or row.get("missing_rally")):
            return False
        if k > end:
            if k-last_seen > 1.5*fps:
                return False
            if direct(row):
                last_seen = k
        now = sample_time(row, k, fps)
        if previous is not None and not 0 < now-previous <= 2.5/fps:
            return False
        previous = now
    gap = previous - sample_time(frames[end], end, fps)
    return .25 <= gap <= 12 and not any(
        end < e["frame_idx"] < following and e.get("kind") in ("paddle_contact", "paddle_hit", "serve")
        for e in contacts
    )


def link_service_changes(decisions, windows, starts, observed, serving, frames, contacts, fps, *, check_calls=False):
    """Attach score-only evidence after fault verification, before website guesses."""
    if not serving or fps <= 0 or len(windows) < 2:
        return
    for i, ((start, end), (following, _)) in enumerate(zip(windows, windows[1:])):
        if following not in observed or following not in starts or not start <= end < following:
            continue
        rows = [r for r in decisions if start <= r["frame_idx"] < following]
        if len(rows) != 1 or not any((r.get("rally_window") or (None,))[0] == following for r in decisions):
            continue
        row = rows[0]
        # The configured-score pass can put the marker on the first
        # missing frame instead of the last observation. Only reconcile
        # that case for an explicitly unverified, isolated tracking gap.
        options = row.get("hypotheses") or []
        gap_marker = (row["frame_idx"] == end + 1 and len(options) == 1
                      and options[0].get("verified") is False and options[0].get("reason") == "NET_FAULT"
                      and options[0].get("frame_idx") == end + 1
                      and (options[0].get("evidence_span") or [None])[0] == end + 1)
        existing = row.get("next_serve")
        called = check_calls and row.get("winner_team") in ("A", "B")
        window = row.get("tracking_window") if called and row.get("tracking_window") else row.get("rally_window")
        if (not called and (row.get("winner_team") or row.get("fault_type") != "REVIEW")
                or row.get("source") in ("manual", "reviewed") or row.get("rule_review_required")
                or row.get("same_rally_review_frame") is not None or row.get("close_landing")
                or row.get("competing_out_landing") or (row.get("low_signal") and not called)
                or tuple(window or ()) != (start, end)
                or (not called and row["frame_idx"] != end and not gap_marker)
                or (existing and (existing.get("frame_idx") != following or existing.get("team") != starts[following]))
                or (not called and any(h.get("verified") for h in options))
                or (not called and (row.get("serve_landing") or {}).get("status") not in (None, "legal"))):
            continue
        if not continuous_service_interval(frames, start, end, following, contacts, fps):
            continue
        team = starts.get(start, serving if i == 0 else None)
        if not team:
            continue
        if row.get("serve_team") and row["serve_team"] != team:
            continue
        launch = start if start in observed else None
        if launch is None and i == 0 and start not in starts:
            launch = _opening_hit(frames, contacts, start, end, team, fps)
        if launch is None:
            continue
        current = _ready_server(frames, launch, team, fps)
        upcoming = _ready_server(frames, following, starts[following], fps)
        if not current or not upcoming:
            continue
        if team == upcoming["team"]:
            if (current["box"] == upcoming["box"]
                    or upcoming["server_id"] not in current["partner_layout"]
                    or current["server_id"] not in upcoming["partner_layout"]):
                continue
            # A slot reappearing after a long occlusion may belong to the partner.
            last = launch
            for k in range(launch, following+1):
                if k-last > max(2, round(.30*fps)):
                    break
                if any(p.get("id") == current["server_id"] and not p.get("is_coasting")
                       for p in frames[k].get("players", ())):
                    last = k
            if following-last > max(2, round(.30*fps)):
                continue
        row.update(frame_idx=row["frame_idx"] if called else end, serve_frame=launch, serve_team=team,
                   next_serve={"team": upcoming["team"], "frame_idx": following, "tracked_doubles": True},
                   serve_formation={"current": current, "next": upcoming})


def link_formation_service_changes(
    decisions,
    windows,
    starts,
    observed,
    serving,
    frames,
    contacts,
    fps,
    *,
    video_path=None,
    allow_tail_formation=True,
    precomputed_setups=None,
):
    """Attach formation-first next-serve transitions across consecutive rallies or clip tail.

    Works independently of ball detection at serve contact, tolerates 0.2-25s between-rally
    ball blackouts (while rejecting camera cuts or hidden live rallies), verifies player
    identities across rallies (continuous tracking + 2x2 HSV kit Re-ID), and never alters
    manual or human-reviewed calls.
    """
    if not frames or fps <= 0 or not windows or not decisions:
        return

    min_f = min(frames)
    max_f = max(frames)

    def _fallback_clip_start_setup(w_start, w_end, team_hint):
        if team_hint not in ("A", "B"):
            return None
        form = describe_serve_formation(frames, w_start, team_hint, fps)
        if not form or (form.get("box") is None and form.get("server_id") is None):
            return None
        lay = form.get("partner_layout") or {}
        srv_ids = sorted(int(k) for k in lay)
        if not srv_ids and form.get("server_id") is not None:
            srv_ids = [int(form["server_id"])]
        return {
            "mode": "doubles" if len(srv_ids) >= 2 else "singles",
            "team": team_hint,
            "server_id": form.get("server_id"),
            "box": form.get("box"),
            "partner_layout": lay,
            "serving_ids": srv_ids,
            "stacked": False,
            "frame_idx": w_start,
            "span": (w_start, min(w_end, w_start + max(2, int(round(0.25 * fps))))),
            "duration_s": 0.0,
            "ball_corroborated": False,
        }

    # 1. Detect serve formations for every rally window (reusing precomputed full-clip setups when available)
    pre_map = precomputed_setups or {}
    setups = []
    for i, w in enumerate(windows):
        team_hint = starts.get(w[0], serving if i == 0 else None)
        setup = pre_map.get(tuple(w))
        if setup is not None and i == 0 and team_hint in ("A", "B") and setup.get("team") != team_hint:
            setup = None
        if setup is None:
            prev_end = windows[i - 1][1] if i > 0 else None
            setup = detect_window_serve_formation(
                frames,
                w,
                fps,
                prev_end=prev_end,
                observed_launch=(w[0] in observed),
                preferred_team=team_hint if (i == 0 and w[0] == min_f) else None,
            )
            if setup is None and i == 0 and w[0] == min_f:
                setup = _fallback_clip_start_setup(w[0], w[1], team_hint)
        setups.append(setup)

    def _row_for_window(w_start, w_end, upper_bound):
        rows = [
            r for r in decisions
            if (
                tuple(r.get("rally_window") or ()) == (w_start, w_end)
                or tuple(r.get("tracking_window") or ()) == (w_start, w_end)
                or w_start <= r["frame_idx"] < upper_bound
            )
        ]
        # Ignore superseded/linked serve-review pairs if multiple entries exist in the same window
        if len(rows) != 1:
            return None
        return rows[0]

    # 2. Link consecutive rally windows i -> i+1
    for i in range(len(windows) - 1):
        start, end = windows[i]
        following, _ = windows[i + 1]
        if not start <= end < following:
            continue
        row = _row_for_window(start, end, following)
        if row is None:
            continue
        if (row.get("source") in ("manual", "reviewed")
                or row.get("same_rally_review_frame") is not None):
            continue
        existing = row.get("next_serve")
        if isinstance(existing, dict) and (existing.get("tracked_doubles") or existing.get("tracked_formation")):
            continue
        c1, c2 = setups[i], setups[i + 1]
        if not c1 or not c2:
            continue
        # Ensure next_serve anchor is strictly after the decision frame for score_timeline ordering
        anchor_next = max(int(c2["frame_idx"]), int(following)) if int(c2["frame_idx"]) <= int(row["frame_idx"]) else int(c2["frame_idx"])
        if not (int(row["frame_idx"]) < anchor_next <= max_f):
            continue
        c2_setup_start = c2.get("setup_start", (c2.get("span") or (anchor_next,))[0])
        if not check_between_rally_continuity(frames, end, anchor_next, contacts, fps, setup_start=c2_setup_start):
            continue
        # When the same team continues serving in doubles with stacked partners, do not attach an
        # incomplete formation link (missing server_id and partner_layout) that could shadow a
        # flight-verified serve link from `service_sequence.py`.
        if (c1["team"] == c2["team"] and c1.get("mode") == "doubles"
                and (c1.get("server_id") is None or c2.get("server_id") is None)
                and not (c1.get("partner_layout") and c2.get("partner_layout"))):
            continue
        cont = verify_player_continuity(frames, c1, c2, fps, video_path=video_path)
        c2_linked = {**c2, "frame_idx": anchor_next}
        if not row.get("serve_team"):
            row["serve_team"] = c1["team"]
        if row.get("serve_frame") is None:
            row["serve_frame"] = int(c1["frame_idx"])
        row["next_serve"] = {
            "team": c2["team"],
            "frame_idx": anchor_next,
            "tracked_formation": True,
            "tail_formation": False,
            "continuity": cont,
        }
        row["serve_formation"] = {"current": c1, "next": c2_linked}

    # 3. Single-rally / final-rally clip tail formation (when final rally is unresolved)
    if allow_tail_formation and windows:
        start, end = windows[-1]
        c1 = setups[-1]
        row = _row_for_window(start, end, max_f + 1)
        if (row is not None and c1 is not None and row.get("winner_team") is None
                and row.get("source") not in ("manual", "reviewed")
                and row.get("same_rally_review_frame") is None
                and not isinstance(row.get("next_serve"), dict)
                and max_f - end >= max(10, int(round(0.60 * fps)))):
            tail = detect_serve_formation_window(
                frames,
                end + 1,
                max_f,
                fps,
                min_duration_s=0.85,
                require_settled=True,
                prefer_latest=True,
            )
            if tail is not None and int(tail["frame_idx"]) > int(row["frame_idx"]):
                # Tail formation must reflect a genuine serve change (new team or opposite box)
                changed = (
                    tail["team"] != c1["team"]
                    or (c1.get("box") and tail.get("box") and tail["box"] != c1["box"])
                )
                tail_setup_start = tail.get("setup_start", (tail.get("span") or (int(tail["frame_idx"]),))[0])
                if changed and check_between_rally_continuity(
                    frames, end, int(tail["frame_idx"]), contacts, fps, setup_start=tail_setup_start
                ):
                    cont = verify_player_continuity(frames, c1, tail, fps, video_path=video_path)
                    if not row.get("serve_team"):
                        row["serve_team"] = c1["team"]
                    if row.get("serve_frame") is None:
                        row["serve_frame"] = int(c1["frame_idx"])
                    row["next_serve"] = {
                        "team": tail["team"],
                        "frame_idx": int(tail["frame_idx"]),
                        "tracked_formation": True,
                        "tail_formation": True,
                        "continuity": cont,
                    }
                    row["serve_formation"] = {"current": c1, "next": tail}

    # 4. Populate verified serve metadata on any rally window (including the final rally)
    #    whose opening serve formation was cleanly detected with an outbound flight.
    for i, (start, end) in enumerate(windows):
        c1 = setups[i]
        if not c1 or not c1.get("has_outbound_flight"):
            continue
        upper = windows[i + 1][0] if i + 1 < len(windows) else (max_f + 1)
        row = _row_for_window(start, end, upper)
        if row is None or row.get("source") in ("manual", "reviewed"):
            continue
        if not row.get("serve_team"):
            row["serve_team"] = c1["team"]
        if row.get("serve_frame") is None:
            row["serve_frame"] = int(c1.get("launch_frame", c1["frame_idx"]))


def infer_outcome_from_next_serve(
    scoring: str,
    serving_team: str,
    server_number: Optional[int],
    next_serve: Optional[Dict[str, Any]],
    *,
    serve_formation: Optional[Dict[str, Any]] = None,
    use_serve_positions: bool = True,
) -> Optional[Tuple[str, str]]:
    """Infer an unresolved rally's winner from the next verified serve under USAP rules."""
    if scoring not in ("doubles", "singles") or serving_team not in ("A", "B"):
        return None
    if not isinstance(next_serve, dict):
        return None
    next_team = next_serve.get("team")
    next_frame = next_serve.get("frame_idx")
    if next_team not in ("A", "B") or type(next_frame) is not int:
        return None

    opponent = "B" if serving_team == "A" else "A"
    curr_f = (serve_formation or {}).get("current") if isinstance(serve_formation, dict) else None
    next_f = (serve_formation or {}).get("next") if isinstance(serve_formation, dict) else None
    if not use_serve_positions:
        # A measured launch is independent of which service box the partners occupy.
        if not next_serve.get("verified_flight"):
            return None
        if scoring == "doubles" and next_team == serving_team:
            if not isinstance(curr_f, dict) or not isinstance(next_f, dict):
                return None
            first_id, second_id = curr_f.get("server_id"), next_f.get("server_id")
            if (curr_f.get("team") != serving_team or next_f.get("team") != next_team
                    or first_id is None or second_id is None):
                return None
            if str(first_id) == str(second_id):
                return serving_team, f"Same player serves again for Team {serving_team} at frame {next_frame}"
            if server_number == 1:
                return opponent, f"Partner serves next for Team {serving_team} at frame {next_frame}"
            return None
        if scoring == "doubles" and server_number != 2:
            return None
        return next_team, f"Verified next serve by Team {next_team} at frame {next_frame}"

    prev_box = curr_f.get("box") if isinstance(curr_f, dict) else None
    next_box = next_f.get("box") if isinstance(next_f, dict) else None

    # 1. Singles: serving continues -> point; serving flips -> side-out.
    if scoring == "singles":
        if next_team != serving_team:
            return (
                next_team,
                f"Side-out inferred from Team {next_team} serving next at frame {next_frame}",
            )
        if prev_box and next_box and prev_box == next_box:
            return None
        return (
            serving_team,
            f"Point inferred from Team {serving_team} continuing to serve at frame {next_frame}",
        )

    # 2. Doubles, Server 2: losing ALWAYS causes side-out; keeping serve ALWAYS means point.
    if server_number == 2:
        if next_team != serving_team:
            return (
                next_team,
                f"Side-out inferred from Team {next_team} serving next at frame {next_frame}",
            )
        if prev_box and next_box and prev_box == next_box:
            return None
        if isinstance(curr_f, dict) and isinstance(next_f, dict):
            previous_id, next_id = curr_f.get("server_id"), next_f.get("server_id")
            if ((previous_id is not None and next_id is not None and str(previous_id) != str(next_id))
                    or _partners_swapped(curr_f.get("partner_layout"), next_f.get("partner_layout")) is False):
                return None
            if next_serve.get("tracked_doubles"):
                return (serving_team, f"Point inferred from Server 2 (P{previous_id}) switching "
                        f"{prev_box}->{next_box} at frame {next_frame}")
        return (
            serving_team,
            f"Point inferred from Team {serving_team} (2nd server) continuing to serve at frame {next_frame}",
        )

    # 3. Doubles, Server 1: losing goes to Server 2 (same team, partner serves without swap);
    #    winning stays Server 1 (same server moves even<->odd and partners swap sides).
    if server_number == 1:
        if next_team != serving_team:
            return None
        if not (isinstance(curr_f, dict) and isinstance(next_f, dict)):
            return None
        if not prev_box or not next_box or prev_box == next_box:
            return None
        prev_sid = curr_f.get("server_id")
        next_sid = next_f.get("server_id")
        swapped = _partners_swapped(curr_f.get("partner_layout"), next_f.get("partner_layout"))

        same_server = prev_sid is not None and next_sid is not None and int(prev_sid) == int(next_sid)
        partner_took_over = prev_sid is not None and next_sid is not None and int(prev_sid) != int(next_sid)

        if same_server and swapped is not False:
            return (
                serving_team,
                f"Point inferred from Server 1 (P{prev_sid}) switching {prev_box}->{next_box} at frame {next_frame}",
            )
        if partner_took_over and swapped is not True:
            return (
                opponent,
                f"2nd server inferred from partner (P{next_sid}) taking serve at frame {next_frame}",
            )
        if swapped is True and not partner_took_over:
            return (
                serving_team,
                f"Point inferred from Team {serving_team} swapping service sides at frame {next_frame}",
            )
        if swapped is False and not same_server:
            return (
                opponent,
                f"2nd server inferred from Team {serving_team} holding sides for next serve at frame {next_frame}",
            )

    return None
