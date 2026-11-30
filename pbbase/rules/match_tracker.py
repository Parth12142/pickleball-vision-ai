"""
match_tracker.py - Week 4 (W4-02, Day 15): Side-Out Tracking & Telemetry Score Progression.

Bridges sequential perception telemetry frames & bounce/hit events with ScoringFSM so
individual rally clips and full multi-inning rally streams emit per-frame USAP scoreboard states,
diagonal serve verification status, and terminal side-out / point transitions.
"""
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from pbbase.court.homography import CourtGeometry
from pbbase.rules.nvz_detector import NVZFootFaultDetector
from pbbase.rules.scoring_fsm import SERVICE_QUADRANT_BOUNDS_FT, ScoringFSM, ServeContext, SequenceEvent
from pbbase.rules.two_bounce import TwoBounceEnforcer, infer_serve_start_from_telemetry


@dataclass
class FrameRuleSnapshot:
    """Frame-aligned USAP scoreboard and serving state overlay for video/HUD rendering."""
    frame_idx: int
    timestamp_s: float
    rally_state: str               # SERVE_IN_FLIGHT | RALLY_LIVE | RALLY_ENDED_SIDE_OUT | RALLY_ENDED_POINT
    score_call: str
    score_a: int
    score_b: int
    serving_team: str
    receiving_team: str
    server_number: int
    active_server_id: str
    active_receiver_id: str
    server_box: str
    target_receiver_box: str
    target_quadrant_ft: Tuple[float, float, float, float]
    side_out_count: int
    rally_count: int
    serve_valid_quadrant: Optional[bool]
    status_banner: str
    two_bounce_phase: str = "AWAITING_SERVE_BOUNCE"
    two_bounce_count: int = 0
    two_bounce_text: str = ""
    nvz_status_text: str = ""
    nvz_players_in_zone: Optional[List[str]] = None
    nvz_player_states: Optional[Dict[str, Any]] = None
    fault_type: Optional[str] = None
    event_emitted: Optional[Dict[str, Any]] = None
    score_unverified: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "frame_idx": self.frame_idx,
            "timestamp_s": round(self.timestamp_s, 4),
            "rally_state": self.rally_state,
            "score_call": self.score_call,
            "score_a": self.score_a,
            "score_b": self.score_b,
            "serving_team": self.serving_team,
            "receiving_team": self.receiving_team,
            "server_number": self.server_number,
            "active_server_id": self.active_server_id,
            "active_receiver_id": self.active_receiver_id,
            "server_box": self.server_box,
            "target_receiver_box": self.target_receiver_box,
            "target_quadrant_ft": [round(v, 2) for v in self.target_quadrant_ft],
            "side_out_count": self.side_out_count,
            "rally_count": self.rally_count,
            "serve_valid_quadrant": self.serve_valid_quadrant,
            "status_banner": self.status_banner,
            "two_bounce_phase": self.two_bounce_phase,
            "two_bounce_count": self.two_bounce_count,
            "two_bounce_text": self.two_bounce_text,
            "nvz_status_text": self.nvz_status_text,
            "nvz_players_in_zone": self.nvz_players_in_zone or [],
            "nvz_player_states": self.nvz_player_states or {},
            "fault_type": self.fault_type,
            "event_emitted": self.event_emitted,
            "score_unverified": self.score_unverified,
        }


def _point_in_bounds(x_ft: float, y_ft: float, bounds: Tuple[float, float, float, float]) -> bool:
    x_min, x_max, y_min, y_max = bounds
    return (x_min <= x_ft <= x_max) and (y_min <= y_ft <= y_max)


def _resolve_fps(telemetry_data: Dict[str, Any]) -> float:
    """Resolve clip FPS from telemetry metadata or frame timestamps, defaulting to 30.0."""
    raw_fps = telemetry_data.get("fps")
    if raw_fps is not None:
        try:
            fps_val = float(raw_fps)
            if 5.0 <= fps_val <= 240.0:
                return fps_val
        except (TypeError, ValueError):
            pass
    stream = telemetry_data.get("telemetry_stream", [])
    if len(stream) >= 2:
        t0 = stream[0].get("timestamp_s")
        t1 = stream[-1].get("timestamp_s")
        if t0 is not None and t1 is not None and float(t1) > float(t0):
            est = (len(stream) - 1) / (float(t1) - float(t0))
            if 5.0 <= est <= 240.0:
                return est
    return 30.0


def _infer_net_stall_winner(telemetry_data: Dict[str, Any]) -> Tuple[Optional[int], Optional[str], str]:
    """Detect a post-last-contact net-stall / dead-ball ending independent of ground bounces."""
    stream = telemetry_data.get("telemetry_stream", [])
    total_frames = len(stream)
    fps = _resolve_fps(telemetry_data)
    min_clip_frames = max(12, int(round(fps * 1.0)))
    if total_frames < min_clip_frames:
        return None, None, ""

    valid_ball_frames: List[Tuple[int, float, float, Optional[float]]] = []
    for idx_s, fr in enumerate(stream):
        b_rec = fr.get("ball")
        if b_rec and b_rec.get("court_ft") and not b_rec.get("interpolated", False):
            cx, cy = float(b_rec["court_ft"][0]), float(b_rec["court_ft"][1])
            spd = float(b_rec["speed_mph"]) if b_rec.get("speed_mph") is not None else None
            valid_ball_frames.append((int(fr.get("frame_idx", idx_s)), cx, cy, spd))

    if len(valid_ball_frames) < 2:
        return None, None, ""

    last_f, end_x, end_y, _ = valid_ball_frames[-1]
    min_trailing = max(10, int(round(fps * (25.0 / 30.0))))
    trailing_absent = (int(stream[-1].get("frame_idx", total_frames - 1)) - last_f) >= min_trailing
    near_net = abs(end_y - CourtGeometry.NET_Y_FT) <= 3.0 and (-1.0 <= end_x <= CourtGeometry.WIDTH_FT + 1.0)
    if not (trailing_absent and near_net):
        return None, None, ""

    max_lookback = max(15, int(round(fps * 1.5)))
    min_pre_gap = max(3, int(round(fps * 0.2)))
    hitting_side: Optional[str] = None
    for bf, _, by_pre, _ in reversed(valid_ball_frames[:-1]):
        if last_f - bf > max_lookback:
            break
        if last_f - bf >= min_pre_gap:
            if by_pre >= CourtGeometry.NET_Y_FT + 2.0:
                hitting_side = "A"
                break
            elif by_pre <= CourtGeometry.NET_Y_FT - 2.0:
                hitting_side = "B"
                break

    on_hitting_side = (
        (hitting_side == "A" and end_y >= CourtGeometry.NET_Y_FT - 0.5)
        or (hitting_side == "B" and end_y <= CourtGeometry.NET_Y_FT + 0.5)
    )
    tail_win = max(3, int(round(fps * 0.2)))
    tail_pts = [pt for pt in valid_ball_frames if last_f - pt[0] <= tail_win]
    tail_disp = (
        ((tail_pts[-1][1] - tail_pts[0][1]) ** 2 + (tail_pts[-1][2] - tail_pts[0][2]) ** 2) ** 0.5
        if len(tail_pts) >= 2 else None
    )
    observed_speeds = [pt[3] for pt in tail_pts[-3:] if pt[3] is not None]
    low_disp = (tail_disp is not None) and (tail_disp <= 2.5)
    low_speed = bool(observed_speeds) and (min(observed_speeds) < 12.0)
    # Require observed motion evidence: either low displacement across >=2 tail observations
    # or an observed (non-missing) low speed, never treating missing speed as 0.0.
    stalled = low_disp or low_speed

    if hitting_side in ("A", "B") and on_hitting_side and stalled:
        winner = "B" if hitting_side == "A" else "A"
        detail = f"Net fault / dead ball by Team {hitting_side} @ ({end_x:.1f}, {end_y:.1f})ft on f.{last_f} -> Team {winner} wins rally"
        return last_f, winner, detail

    return None, None, ""


def _ball_crosses_after(telemetry_data: Dict[str, Any], frame: int, landing_y: float) -> bool:
    """Reject a proposed terminal event if observed play promptly crosses the net."""
    limit = frame + max(1, int(round(2.0 * _resolve_fps(telemetry_data))))
    landing_far = landing_y < CourtGeometry.NET_Y_FT
    for rec in telemetry_data.get("telemetry_stream", []):
        fi = int(rec.get("frame_idx", -1))
        if not frame < fi <= limit:
            continue
        ball = rec.get("ball") or {}
        court = ball.get("court_ft")
        if court and not ball.get("interpolated", False):
            if (float(court[1]) < CourtGeometry.NET_Y_FT) != landing_far:
                return True
    return False


def _infer_rally_terminal_winner(
    telemetry_data: Dict[str, Any],
    fsm: ScoringFSM,
) -> Tuple[Optional[int], Optional[str], str]:
    """
    Determine whether the clip exhibits a terminal rally outcome from the final ground bounce
    or from a post-last-contact net-stall / dead-ball ending.
    """
    bounces = telemetry_data.get("bounces", [])
    ground_bounces = [b for b in bounces if b.get("is_ground_bounce", True)]
    if not ground_bounces:
        return _infer_net_stall_winner(telemetry_data)

    # An out ball ends the rally immediately, even if tracking continues and
    # detects later bounces while players retrieve it or another rally begins.
    for bounce in sorted(ground_bounces, key=lambda b: int(b["frame_idx"])):
        point = bounce.get("court_ft")
        if point is None:
            continue
        x, y = float(point[0]), float(point[1])
        if not (0.0 <= x <= CourtGeometry.WIDTH_FT and 0.0 <= y <= CourtGeometry.LENGTH_FT):
            frame = int(bounce["frame_idx"])
            landing_is_far = y < CourtGeometry.NET_Y_FT
            # An out-of-bounds location alone can be a warm-up bounce, a
            # serve preparation, or a bad projection at a clip cut. Require
            # observed ball positions on the opposite court during this shot.
            # This is still an estimate: it does not establish the last hit.
            lookback = max(1, int(round(_resolve_fps(telemetry_data) * 1.5)))
            origin_seen = False
            for fr in telemetry_data.get("telemetry_stream", []):
                fi = int(fr.get("frame_idx", -1))
                if not frame - lookback <= fi < frame:
                    continue
                ball = fr.get("ball") or {}
                court = ball.get("court_ft")
                if not court or ball.get("interpolated", False):
                    continue
                if (float(court[1]) >= CourtGeometry.NET_Y_FT) == landing_is_far:
                    origin_seen = True
                    break
            if not origin_seen or _ball_crosses_after(telemetry_data, frame, y):
                continue
            winner = "B" if landing_is_far else "A"
            detail = f"Shot landed out-of-bounds @ ({x:.1f}, {y:.1f})ft on f.{frame} -> Team {winner} wins rally"
            return frame, winner, detail

    # Unsupported out-of-bounds candidates must not be reinterpreted below
    # as an in-court double bounce or unreturned winner.
    ground_bounces = [b for b in ground_bounces if b.get("court_ft")
                      and 0.0 <= float(b["court_ft"][0]) <= CourtGeometry.WIDTH_FT
                      and 0.0 <= float(b["court_ft"][1]) <= CourtGeometry.LENGTH_FT]
    if not ground_bounces:
        return _infer_net_stall_winner(telemetry_data)
    last_gb = ground_bounces[-1]
    c_ft = last_gb["court_ft"]
    bx, by = float(c_ft[0]), float(c_ft[1])
    b_frame = int(last_gb["frame_idx"])

    # Check for a terminal Double-Bounce (two consecutive ground bounces on the same side
    # within <= ~0.83s and <= 7.0 ft without being returned)
    fps = _resolve_fps(telemetry_data)
    min_db_frames = max(3, int(round(4.0 * fps / 30.0)))
    max_db_frames = max(8, int(round(25.0 * fps / 30.0)))
    pre_lookback = max(15, int(round(45.0 * fps / 30.0)))
    pre_skip = max(2, int(round(4.0 * fps / 30.0)))
    if len(ground_bounces) >= 2:
        b_prev = ground_bounces[-2]
        b_prev_f = int(b_prev["frame_idx"])
        b_prev_ft = b_prev.get("court_ft") or [10.0, 22.0]
        px_prev, py_prev = float(b_prev_ft[0]), float(b_prev_ft[1])
        df_db = b_frame - b_prev_f
        dist_db = float(((bx - px_prev) ** 2 + (by - py_prev) ** 2) ** 0.5)
        same_side = (py_prev < CourtGeometry.NET_Y_FT) == (by < CourtGeometry.NET_Y_FT)
        if (same_side and min_db_frames <= df_db <= max_db_frames and dist_db <= 7.0
                and not _ball_crosses_after(telemetry_data, b_frame, by)):
            stream = telemetry_data.get("telemetry_stream", [])
            total_frames = len(stream)
            hitting_side = None
            for f_pre in range(max(0, b_prev_f - pre_lookback), max(0, b_prev_f - pre_skip)):
                b_pre = (stream[f_pre].get("ball") or {}) if f_pre < total_frames else {}
                if b_pre.get("court_ft"):
                    py_pre = float(b_pre["court_ft"][1])
                    if py_pre >= CourtGeometry.NET_Y_FT + 1.5:
                        hitting_side = "A"
                        break
                    elif py_pre <= CourtGeometry.NET_Y_FT - 1.5:
                        hitting_side = "B"
                        break
            landing_side = "B" if by < CourtGeometry.NET_Y_FT else "A"
            winner = hitting_side if hitting_side in ("A", "B") else ("A" if landing_side == "B" else "B")
            detail = f"Double-bounce winner @ ({bx:.1f}, {by:.1f})ft on f.{b_frame} -> Team {winner} wins rally"
            return b_frame, winner, detail

    # Check if the final ground bounce ends the point inside the court (e.g. dead net drop or unreturned winner)
    has_later_play = any(int(b["frame_idx"]) > b_frame + pre_skip for b in bounces)
    stream = telemetry_data.get("telemetry_stream", [])
    total_frames = len(stream)
    min_end_frames = max(10, int(round(25.0 * fps / 30.0)))
    min_unreturned_frames = max(12, int(round(32.0 * fps / 30.0)))
    pre_opp_skip = max(4, int(round(8.0 * fps / 30.0)))
    if (not has_later_play) and (total_frames - b_frame >= min_end_frames):
        landing_side = "B" if by < CourtGeometry.NET_Y_FT else "A"
        crossed_after = False
        post_speeds = []
        for fr in stream[b_frame + 1 :]:
            b_rec = fr.get("ball")
            if b_rec and b_rec.get("court_ft"):
                cy = float(b_rec["court_ft"][1])
                side_now = "B" if cy < CourtGeometry.NET_Y_FT else "A"
                if side_now != landing_side:
                    crossed_after = True
                    break
                if b_rec.get("speed_mph") is not None:
                    post_speeds.append(float(b_rec["speed_mph"]))

        if not crossed_after:
            # Check whether the shot originated from the opposite side within the prior ~1.5s
            opposite_side = "A" if landing_side == "B" else "B"
            came_from_opposite = False
            for f_pre in range(max(0, b_frame - pre_lookback), max(0, b_frame - pre_opp_skip)):
                b_pre = (stream[f_pre].get("ball") or {}) if f_pre < total_frames else {}
                if b_pre.get("court_ft"):
                    py_ft = float(b_pre["court_ft"][1])
                    side_pre = "B" if py_ft < CourtGeometry.NET_Y_FT else "A"
                    if side_pre == opposite_side:
                        came_from_opposite = True
                        break

            if (not came_from_opposite) and post_speeds and min(post_speeds) < 8.0:
                # Net fault: ball failed to cross net and dropped dead on hitting team's own side
                winner = opposite_side
                detail = f"Net fault / dead ball on Team {landing_side} side @ ({bx:.1f}, {by:.1f})ft on f.{b_frame} -> Team {winner} wins rally"
                return b_frame, winner, detail
            elif came_from_opposite and (total_frames - b_frame) >= min_unreturned_frames:
                # Unreturned winner bounce on receiving side
                winner = opposite_side
                detail = f"Unreturned winner bounce @ ({bx:.1f}, {by:.1f})ft on f.{b_frame} -> Team {winner} wins rally"
                return b_frame, winner, detail

    return _infer_net_stall_winner(telemetry_data)


def _is_serve_contact_verifiable(
    stream: List[Dict[str, Any]],
    serving_team: str,
) -> bool:
    """
    Check whether the opening serve strike and server formation are actually visible
    at the start of the clip (vs. a clip that begins mid-flight after serve contact
    or with the server occluded behind a broadcast scorebug).
    """
    if not stream:
        return False

    f0_players = stream[0].get("players", [])
    n_near_f0 = sum(
        1 for p in f0_players
        if ((float(p["court_ft"][1]) >= CourtGeometry.NET_Y_FT) if p.get("court_ft") else (p.get("side") == "near"))
    )
    n_far_f0 = len(f0_players) - n_near_f0
    n_srv_f0 = n_near_f0 if serving_team == "A" else n_far_f0
    if n_srv_f0 < 2:
        return False

    first_ball_ft: Optional[Tuple[float, float]] = None
    for fr in stream[:6]:
        b = fr.get("ball")
        if b and b.get("court_ft"):
            first_ball_ft = (float(b["court_ft"][0]), float(b["court_ft"][1]))
            break

    if first_ball_ft is not None:
        by0 = first_ball_ft[1]
        # Airborne balls projected far beyond the baseline do not establish
        # a visible serve contact and often indicate a clip cut mid-flight.
        if by0 < -8.0 or by0 > CourtGeometry.LENGTH_FT + 8.0:
            return False
        if serving_team == "A" and by0 < CourtGeometry.LENGTH_FT - 10.0:
            return False
        if serving_team == "B" and by0 > 10.0:
            return False

    return True


class MatchScoreTracker:
    """
    Week 4 (W4-02 to W4-04): Autonomous Side-Out, Score Progression, Two-Bounce & NVZ Rule Engine.
    Maps sequential frames + bounce events onto USAP scoreboard progression, side-out ledger,
    Two-Bounce verification, and Kitchen (NVZ) volley foot-fault detection.
    """

    def __init__(self, fsm: Optional[ScoringFSM] = None) -> None:
        self.fsm: Optional[ScoringFSM] = fsm

    def analyze_clip_telemetry(
        self,
        telemetry_data: Dict[str, Any],
        forced_rally_winner: Optional[str] = None,
        assume_serve_start: Optional[bool] = None,
        nvz_detector: Optional[NVZFootFaultDetector] = None,
        apply_inferred_outcome: bool = True,
        initial_serving_team: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Process a full perception telemetry dictionary (from BasePerceptionPipeline) and emit:
          - Per-frame `FrameRuleSnapshot` entries for video overlay rendering.
          - Initial 0-0-2 state, diagonal serve bounce validation, Two-Bounce status (`W4-03`),
            NVZ kitchen monitoring & foot-faults (`W4-04`), and side-out / score progression.
        """
        stream = telemetry_data.get("telemetry_stream", [])
        if not stream:
            raise ValueError("telemetry_stream is empty; cannot track match scoring.")

        frame0 = stream[0]
        f0_players = frame0.get("players", [])
        f0_ball = frame0.get("ball") or {}
        f0_ball_ft = tuple(f0_ball["court_ft"]) if f0_ball.get("court_ft") else None

        # Scan forward if frame 0 is briefly occluded (e.g., player behind broadcast scorebug)
        seed_players = f0_players
        for fr_cand in stream[:90]:
            pls = fr_cand.get("players", [])
            n_near = sum(
                1 for p in pls
                if ((float(p["court_ft"][1]) >= CourtGeometry.NET_Y_FT) if p.get("court_ft") else (p.get("side") == "near"))
            )
            n_far = len(pls) - n_near
            if n_near >= 2 and n_far >= 2:
                seed_players = pls
                break

        if self.fsm is None:
            try:
                self.fsm = ScoringFSM.seed_from_telemetry_players(
                    seed_players, infer_initial_server=initial_serving_team is None,
                    default_serving_team=initial_serving_team or "A",
                    initial_ball_court_ft=f0_ball_ft,
                )
            except ValueError:
                # Singles and incomplete detections may not have four players.
                inferred_team = initial_serving_team or (
                    "A" if f0_ball_ft is None or f0_ball_ft[1] >= CourtGeometry.NET_Y_FT else "B")
                self.fsm = ScoringFSM(initial_serving_team=inferred_team)

        initial_serving_team = self.fsm.serving_team
        explicit_serve_flag = assume_serve_start is not None
        if assume_serve_start is None:
            assume_serve_start = infer_serve_start_from_telemetry(telemetry_data, initial_serving_team)
            serve_verifiable = bool(assume_serve_start) and _is_serve_contact_verifiable(stream, initial_serving_team)
        else:
            serve_verifiable = bool(assume_serve_start)

        tb_enforcer = TwoBounceEnforcer(
            serving_team=initial_serving_team,
            assume_serve_start=assume_serve_start and serve_verifiable,
        )
        nvz = nvz_detector if nvz_detector is not None else NVZFootFaultDetector()
        nvz.reset()

        bounces = telemetry_data.get("bounces", [])
        ground_bounces = [b for b in bounces if b.get("is_ground_bounce", True)]
        first_ground_bounce = ground_bounces[0] if ground_bounces else None
        serve_bounce_frame = int(first_ground_bounce["frame_idx"]) if (assume_serve_start and serve_verifiable and first_ground_bounce) else None

        serve_valid: Optional[bool] = None
        override_serve_box: Optional[str] = None
        if assume_serve_start and serve_verifiable and first_ground_bounce is not None and first_ground_bounce.get("court_ft"):
            ctx0 = self.fsm.get_serve_context()
            sx, sy = float(first_ground_bounce["court_ft"][0]), float(first_ground_bounce["court_ft"][1])
            serve_valid = _point_in_bounds(sx, sy, ctx0.target_quadrant_ft)
            # A serve landing on the kitchen line is a fault. The center,
            # sideline and baseline are otherwise included in the service box.
            if ctx0.receiving_team == "A" and sy <= CourtGeometry.NET_Y_FT + CourtGeometry.NVZ_DEPTH_FT:
                serve_valid = False
            if ctx0.receiving_team == "B" and sy >= CourtGeometry.NET_Y_FT - CourtGeometry.NVZ_DEPTH_FT:
                serve_valid = False

        # Pre-pass Two-Bounce & NVZ detectors to capture earliest rule violation frame if any
        bounces_by_frame = {int(b["frame_idx"]): b for b in bounces}
        tb_states: Dict[int, Dict[str, Any]] = {}
        nvz_states: Dict[int, Dict[str, Any]] = {}
        for fr in stream:
            f_idx = int(fr["frame_idx"])
            ts = float(fr.get("timestamp_s", f_idx / 30.0))
            bounce = fr.get("bounce") or bounces_by_frame.get(f_idx)
            tb_st = tb_enforcer.update(
                frame_idx=f_idx,
                timestamp_s=ts,
                ball=fr.get("ball"),
                bounce=bounce,
                players=fr.get("players", []),
            )
            nvz_st = nvz.update(
                frame_idx=f_idx,
                timestamp_s=ts,
                players=fr.get("players", []),
                ball=fr.get("ball"),
                bounce=bounce,
            )
            tb_states[f_idx] = tb_st.to_dict()
            nvz_states[f_idx] = nvz_st

        # Resolve earliest terminal rally outcome (W4-03 Two-Bounce fault, W4-04 NVZ fault, or OOB/Net/Double-Bounce/Winner)
        terminal_frame, inferred_winner, terminal_reason = _infer_rally_terminal_winner(telemetry_data, self.fsm)
        inferred_fault_type: Optional[str] = None
        if terminal_frame is not None:
            if terminal_reason.startswith("Net fault"):
                inferred_fault_type = "NET_FAULT"
            elif terminal_reason.startswith("Double-bounce"):
                inferred_fault_type = "DOUBLE_BOUNCE"
            elif terminal_reason.startswith("Unreturned winner"):
                inferred_fault_type = "UNRETURNED_WINNER"
            else:
                inferred_fault_type = "OUT_OF_BOUNDS"
        terminal_fault_type: Optional[str] = inferred_fault_type

        candidates: List[Tuple[int, str, str, str]] = []
        if serve_valid is False and serve_bounce_frame is not None:
            candidates.append((serve_bounce_frame, self.fsm.receiving_team,
                               "Serve landed outside the diagonal service court", "SERVE_FAULT"))
        if tb_enforcer.fault_event is not None:
            fe = tb_enforcer.fault_event
            candidates.append((fe.frame_idx, fe.rally_winner_team or "A", fe.reason, fe.event_type))
        if nvz.fault_event is not None:
            fe_n = nvz.fault_event
            candidates.append((fe_n.frame_idx, fe_n.rally_winner_team, fe_n.reason, fe_n.fault_type))
        if terminal_frame is not None and inferred_winner is not None and inferred_fault_type is not None:
            candidates.append((terminal_frame, inferred_winner, terminal_reason, inferred_fault_type))

        if candidates:
            candidates.sort(key=lambda item: item[0])
            terminal_frame, inferred_winner, terminal_reason, terminal_fault_type = candidates[0]

        suggested_outcome = None
        if terminal_frame is not None and inferred_winner is not None:
            suggested_outcome = {"frame_idx": terminal_frame, "winner_team": inferred_winner,
                                 "reason": terminal_reason, "fault_type": terminal_fault_type}
        if not apply_inferred_outcome:
            terminal_frame, inferred_winner, terminal_reason, terminal_fault_type = None, None, "", None

        if forced_rally_winner in ("A", "B"):
            # A manually confirmed winner has no known event time; do not
            # display the score change before the end of the supplied clip.
            terminal_frame = int(stream[-1]["frame_idx"])
            inferred_winner = forced_rally_winner
            terminal_reason = f"Explicit rally winner: Team {forced_rally_winner}"
            terminal_fault_type = "EXPLICIT_OUTCOME"

        snapshots: List[FrameRuleSnapshot] = []
        transition_applied = False
        contact_count = 0
        max_concurrent_nvz = 0

        for fr in stream:
            f_idx = int(fr["frame_idx"])
            ts = float(fr.get("timestamp_s", f_idx / 30.0))

            if f_idx in bounces_by_frame:
                contact_count += 1

            emitted_dict: Optional[Dict[str, Any]] = None
            frame_fault: Optional[str] = None
            if (not transition_applied) and (terminal_frame is not None) and (f_idx >= terminal_frame) and (inferred_winner is not None):
                ev = self.fsm.advance_rally(inferred_winner, notes=terminal_reason)
                emitted_dict = ev.to_dict()
                transition_applied = True
                frame_fault = terminal_fault_type

            ctx = self.fsm.get_serve_context()
            tb_f = tb_states[f_idx]
            nvz_f = nvz_states[f_idx]
            max_concurrent_nvz = max(max_concurrent_nvz, len(nvz_f["players_in_nvz"]))

            disp_srv_box = ctx.server_box
            disp_rcv_box = ctx.target_receiver_box
            disp_srv_id = ctx.active_server_id
            disp_rcv_id = ctx.active_receiver_id
            disp_quad = ctx.target_quadrant_ft
            if (not transition_applied) and override_serve_box is not None:
                disp_srv_box = override_serve_box
                disp_rcv_box = override_serve_box
                disp_srv_id = self.fsm.teams[ctx.serving_team].player_in_box(override_serve_box)
                disp_rcv_id = self.fsm.teams[ctx.receiving_team].player_in_box(override_serve_box)
                disp_quad = SERVICE_QUADRANT_BOUNDS_FT[(ctx.receiving_team, override_serve_box)]

            if transition_applied:
                ev_last = self.fsm.history[-1]
                prefix = ""
                if terminal_fault_type in ("SERVE_VOLLEY_FAULT", "RETURN_VOLLEY_FAULT"):
                    prefix = "2-BOUNCE FAULT! "
                elif terminal_fault_type and terminal_fault_type.startswith("NVZ_"):
                    prefix = "KITCHEN FOOT-FAULT! "

                if ev_last.event_type == "SIDE_OUT":
                    rally_state = "RALLY_ENDED_SIDE_OUT"
                    banner = f"{prefix}SIDE-OUT! {ev_last.prev_score_call} -> {ctx.score_call} (Next: Team {ctx.serving_team} {ctx.active_server_id} RIGHT)"
                elif ev_last.event_type == "GAME_WON":
                    rally_state = "MATCH_OVER"
                    banner = f"{prefix}GAME OVER! Team {ctx.winner_team} wins ({ctx.score_call})"
                elif ev_last.event_type == "SECOND_SERVER":
                    rally_state = "RALLY_ENDED_SECOND_SERVER"
                    banner = f"{prefix}SECOND SERVER: {ctx.active_server_id} ({ctx.score_call})"
                else:
                    rally_state = "RALLY_ENDED_POINT"
                    banner = f"{prefix}POINT TEAM {ctx.serving_team}! {ev_last.prev_score_call} -> {ctx.score_call}"
            elif serve_bounce_frame is not None and f_idx < serve_bounce_frame:
                rally_state = "SERVE_IN_FLIGHT"
                banner = f"SERVE {ctx.score_call}: {disp_srv_id} ({disp_srv_box}) -> {disp_rcv_id} ({disp_rcv_box})"
            else:
                rally_state = "RALLY_LIVE"
                if serve_valid is True and first_ground_bounce is not None:
                    sx, sy = first_ground_bounce["court_ft"]
                    banner = f"RALLY LIVE ({ctx.score_call}) • Serve IN [{sx:.1f},{sy:.1f}]ft • Contacts: {contact_count}"
                else:
                    banner = f"RALLY LIVE ({ctx.score_call}) • Contacts: {contact_count}"

            score_unverified_flag = (not explicit_serve_flag) and (not serve_verifiable)
            snapshots.append(
                FrameRuleSnapshot(
                    frame_idx=f_idx,
                    timestamp_s=ts,
                    rally_state=rally_state,
                    score_call=ctx.score_call,
                    score_a=self.fsm.teams["A"].score,
                    score_b=self.fsm.teams["B"].score,
                    serving_team=ctx.serving_team,
                    receiving_team=ctx.receiving_team,
                    server_number=ctx.server_number,
                    active_server_id=disp_srv_id,
                    active_receiver_id=disp_rcv_id,
                    server_box=disp_srv_box,
                    target_receiver_box=disp_rcv_box,
                    target_quadrant_ft=disp_quad,
                    side_out_count=self.fsm.side_out_count,
                    rally_count=self.fsm.rally_count,
                    serve_valid_quadrant=serve_valid if serve_bounce_frame is not None and f_idx >= serve_bounce_frame else None,
                    status_banner=banner,
                    two_bounce_phase=tb_f["phase"],
                    two_bounce_count=tb_f["bounces_completed"],
                    two_bounce_text=tb_f["status_text"],
                    nvz_status_text=nvz_f["status_text"],
                    nvz_players_in_zone=nvz_f["players_in_nvz"],
                    nvz_player_states=nvz_f["player_states"],
                    fault_type=terminal_fault_type if transition_applied else None,
                    event_emitted=emitted_dict,
                    score_unverified=score_unverified_flag,
                )
            )

        return {
            "phase": "Week 4 Day 3 (W4-01 to W4-04)",
            "video_path": telemetry_data.get("video_path"),
            "total_frames": len(snapshots),
            "serve_verifiable": serve_verifiable,
            "serve_bounce_frame": serve_bounce_frame,
            "serve_valid_diagonal": serve_valid,
            "terminal_event_frame": terminal_frame,
            "terminal_fault_type": terminal_fault_type,
            "suggested_outcome": suggested_outcome,
            "fsm_summary": self.fsm.to_dict(),
            "two_bounce_summary": {
                "assume_serve_start": assume_serve_start,
                "final_phase": tb_enforcer.phase,
                "bounces_completed": tb_enforcer.bounces_completed,
                "serve_bounce_frame": tb_enforcer.serve_bounce_frame,
                "return_bounce_frame": tb_enforcer.return_bounce_frame,
                "satisfied_frame": tb_enforcer.satisfied_frame,
                "fault_event": tb_enforcer.fault_event.to_dict() if tb_enforcer.fault_event else None,
            },
            "nvz_summary": {
                "fault_detected": nvz.fault_event is not None,
                "fault_event": nvz.fault_event.to_dict() if nvz.fault_event else None,
                "max_concurrent_nvz_players": max_concurrent_nvz,
            },
            "frame_rules": [s.to_dict() for s in snapshots],
        }
