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


def infer_outcome_from_next_serve(
    scoring: str,
    serving_team: str,
    server_number: Optional[int],
    next_serve: Optional[Dict[str, Any]],
    *,
    serve_formation: Optional[Dict[str, Any]] = None,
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
