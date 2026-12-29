"""Unit tests for the general Dead-Ball Watchdog and Last-Hit Best-Guess Resolver."""

import numpy as np

from pbbase.rules.dead_ball_watchdog import (
    detect_dead_ball_stall,
    detect_player_disengagement,
    estimate_rally_shot_rhythm,
    resolve_dead_ball_outcome,
)
from pbbase.rules.rally_state_machine import build_rally_state_timeline
from pbbase.rules.rally_boundaries import refine_unresolved_windows
from pbbase.rules.score_timeline import apply_score_timeline
from frontend import clip_score_review as lab

CORNERS = [[437.0, 192.0], [891.0, 192.0], [1088.0, 646.0], [243.0, 646.0]]
COURT = {"calibrated": True, "corners_px": CORNERS}
NET_PROJ = (((420.0, 350.0), (920.0, 350.0)), ((420.0, 270.0), (920.0, 270.0)))


def _players_active():
    return [
        {"id": 1, "court_ft": [6.0, 31.0], "box": [440, 310, 510, 460], "is_coasting": False, "speed_mph": 3.5},
        {"id": 2, "court_ft": [14.5, 31.5], "box": [730, 310, 800, 460], "is_coasting": False, "speed_mph": 3.0},
        {"id": 3, "court_ft": [14.0, 12.0], "box": [710, 140, 760, 250], "is_coasting": False, "speed_mph": 3.5},
        {"id": 4, "court_ft": [6.0, 12.0], "box": [470, 140, 520, 250], "is_coasting": False, "speed_mph": 3.0},
    ]


def _players_team_b_tap(step_frac: float):
    # Team B (P3, P4) walk together to tap paddles (dist drops 8.0 -> 3.0 ft), Team A stands still
    x3 = 14.0 - 2.5 * step_frac
    x4 = 6.0 + 2.5 * step_frac
    return [
        {"id": 1, "court_ft": [6.0, 31.0], "box": [440, 310, 510, 460], "is_coasting": False, "speed_mph": 0.8, "walking": True},
        {"id": 2, "court_ft": [14.5, 31.5], "box": [730, 310, 800, 460], "is_coasting": False, "speed_mph": 0.5, "walking": True},
        {"id": 3, "court_ft": [x3, 11.0], "box": [660, 140, 710, 250], "is_coasting": False, "speed_mph": 2.5, "walking": True},
        {"id": 4, "court_ft": [x4, 11.0], "box": [540, 140, 590, 250], "is_coasting": False, "speed_mph": 2.5, "walking": True},
    ]


def _make_net_drop_roll_clip(fps=24):
    """Build a realistic rally where Team A hits into the net at f=90, ball drops and rolls
    slowly sideways on the near floor (f=96..135) while 3D court_ft drifts and Team B taps paddles."""
    stream = []
    contacts = []
    # f.0..84: normal cross-net exchanges every ~20 frames (~0.83s)
    for f in range(85):
        phase = (f // 20) % 2
        frac = (f % 20) / 19.0
        if phase == 0:
            py = 420.0 - frac * 220.0
            by = 34.0 - frac * 24.0
        else:
            py = 200.0 + frac * 220.0
            by = 10.0 + frac * 24.0
        stream.append({
            "frame_idx": f, "timestamp_s": f / float(fps),
            "players": _players_active(),
            "ball": {"pixel": [660.0, py], "court_ft": [10.0, by], "speed_mph": 38.0, "height_ft": 3.0, "interpolated": False},
        })
        if f in (20, 60):
            contacts.append({"frame_idx": f, "kind": "paddle_hit", "team": "B", "player_id": 3})
        if f in (40, 80):
            contacts.append({"frame_idx": f, "kind": "paddle_hit", "team": "A", "player_id": 1})

    # f.85..95: Team A (P1) strikes at f=85 -> hits net tape at f=90 (py=278) -> drops to net foot at f=95 (py=335)
    contacts.append({"frame_idx": 85, "kind": "paddle_hit", "team": "A", "player_id": 1})
    net_traj = [
        (85, 580.0, 340.0, 55.0),
        (86, 605.0, 318.0, 48.0),
        (87, 630.0, 298.0, 44.0),
        (88, 650.0, 286.0, 32.0),
        (89, 662.0, 280.0, 22.0),
        (90, 668.0, 278.0, 12.0),  # hits net tape
        (91, 675.0, 288.0, 18.0),
        (92, 682.0, 300.0, 16.0),
        (93, 688.0, 312.0, 15.0),
        (94, 694.0, 324.0, 14.0),
        (95, 700.0, 334.0, 12.0),  # touches floor at net foot
    ]
    for f, px, py, spd in net_traj:
        stream.append({
            "frame_idx": f, "timestamp_s": f / float(fps),
            "players": _players_active(),
            "ball": {"pixel": [px, py], "court_ft": [11.0, 21.0], "speed_mph": spd, "height_ft": 2.0, "interpolated": False},
        })

    # f.96..135 (1.67s): slow sideways diminishing roll on near floor (1-9 mph), 3D lift drifts height=3.5 ft!
    for f in range(96, 136):
        k = f - 96
        px = 702.0 + k * 2.2
        py = 334.0 + k * 0.8 + (4.0 * np.sin(k * 0.9) * max(0.0, 1.0 - k / 35.0))
        step_frac = min(1.0, k / 24.0)
        stream.append({
            "frame_idx": f, "timestamp_s": f / float(fps),
            "players": _players_team_b_tap(step_frac),
            "ball": {"pixel": [float(px), float(py)], "court_ft": [12.0, 30.0], "speed_mph": 4.5, "height_ft": 3.5, "interpolated": False},
        })

    telem = {
        "fps": float(fps),
        "court": COURT,
        "telemetry_stream": stream,
        "bounces": [{"frame_idx": 95, "pixel": [700.0, 334.0], "court_ft": [11.2, 20.1], "is_ground_bounce": True}],
        "contact_timeline": contacts,
    }
    frames = {r["frame_idx"]: r for r in stream}
    return telem, frames, contacts


def test_review_window_trims_a_dead_ball_without_awarding_a_point():
    telem, frames, contacts = _make_net_drop_roll_clip()
    window = (0, 135)
    dead = detect_dead_ball_stall(telem, window, frames, contacts, 24, projection=NET_PROJ)
    row = dict(frame_idx=135, rally_window=window, winner_team=None, fault_type="REVIEW")
    refine_unresolved_windows([row], telem, frames, 24, projection=NET_PROJ)
    assert row["frame_idx"] == dead["dead_start"]
    assert row["rally_window"] == (0, dead["dead_start"])
    assert row["tracking_window"] == window
    assert row["winner_team"] is None and row["fault_type"] == "REVIEW"


def test_watchdog_detects_net_drop_sideways_roll_and_switches_hud_to_dead_ball():
    """Slow sideways-rolling dead ball at net foot (with 3D height drift) is detected as dead ball,
    attributed to Team A's last hit as NET_FAULT (Team B wins), and transitions HUD to DEAD_BALL."""
    telem, frames, contacts = _make_net_drop_roll_clip(fps=24)
    dead = detect_dead_ball_stall(telem, (0, 135), frames, contacts, 24.0, projection=NET_PROJ)
    assert dead is not None
    assert dead["mode"] == "in_frame_stall"
    # Dead start must NEVER precede P1's hit at f=85 or fast live approach frames (f=85..88)
    assert 89 <= dead["dead_start"] <= 98
    assert "partner_tap_B" in dead["disengagement"]["methods"]

    res = resolve_dead_ball_outcome(telem, (0, 135), frames, contacts, 24.0, dead_info=dead, projection=NET_PROJ)
    assert res is not None
    assert res["winner_team"] == "B"
    assert res["reason"] == "NET_FAULT"
    assert res["dead_ball_watchdog"] is True
    assert 88 <= res["frame_idx"] <= 98

    # End-to-end through Clip Lab predict_rally_calls + 12-state timeline:
    # Play state must switch to DEAD_BALL right after the net drop (NOT stay LIVE through f=135!)
    review_row = {
        "frame_idx": 135, "winner_team": None, "fault_type": "REVIEW",
        "reason": "REVIEW: rally ending could not be determined",
        "rally_window": (0, 135), "low_signal": False,
    }
    promoted = lab.predict_rally_calls(telem, [review_row])
    assert len(promoted) == 1
    assert promoted[0]["winner_team"] == "B"
    assert promoted[0]["fault_type"] == "NET_FAULT"
    assert promoted[0]["rally_window"][1] <= 98
    assert promoted[0]["tracking_window"] == (0, 135)

    tl = build_rally_state_timeline(telem, promoted, fps=24.0)
    states = dict(tl["states"])
    assert states[84] == "ACTIVE_RALLY"
    assert all(states[f] in lab._NON_LIVE_PLAY_STATES for f in range(100, 136))
    assert states[105] in {"DEAD_BALL", "BALL_COLLECTION"}
    assert states[130] in {"DEAD_BALL", "BALL_COLLECTION"}


def test_watchdog_never_triggers_on_high_lob_or_resumed_live_play():
    """A high slow lob above the net tape or a slow kitchen pause followed by resumed play
    must NEVER be flagged as a dead ball."""
    fps = 24
    telem, frames, contacts = _make_net_drop_roll_clip(fps=fps)

    # Case 1: Replace tail f=90..135 with a high slow lob ABOVE the net tape (py = 140..210 < top_y=270)
    lob_stream = [dict(r) for r in telem["telemetry_stream"]]
    for f in range(90, 136):
        lob_stream[f] = {
            **lob_stream[f],
            "ball": {"pixel": [660.0, 180.0], "court_ft": [10.0, 12.0], "speed_mph": 6.0, "height_ft": 14.0, "interpolated": False},
        }
    lob_telem = {**telem, "telemetry_stream": lob_stream}
    lob_frames = {r["frame_idx"]: r for r in lob_stream}
    assert detect_dead_ball_stall(lob_telem, (0, 135), lob_frames, contacts, float(fps), projection=NET_PROJ) is None

    # Case 2: Look-ahead live play resumes right after window end (f=136..170 has two-team hits)
    ext_stream = [dict(r) for r in telem["telemetry_stream"]]
    for f in range(136, 172):
        py = 220.0 if ((f - 136) // 10) % 2 == 0 else 440.0
        ext_stream.append({
            "frame_idx": f, "timestamp_s": f / float(fps),
            "players": _players_active(),
            "ball": {"pixel": [660.0, py], "court_ft": [10.0, 12.0 if py < 300 else 34.0], "speed_mph": 42.0, "interpolated": False},
        })
    ext_contacts = list(contacts) + [
        {"frame_idx": 142, "kind": "paddle_hit", "team": "A", "player_id": 1},
        {"frame_idx": 155, "kind": "paddle_hit", "team": "B", "player_id": 3},
    ]
    ext_telem = {**telem, "telemetry_stream": ext_stream, "contact_timeline": ext_contacts}
    ext_frames = {r["frame_idx"]: r for r in ext_stream}
    assert detect_dead_ball_stall(ext_telem, (0, 135), ext_frames, ext_contacts, float(fps), projection=NET_PROJ) is None


def test_watchdog_borderline_baseline_best_guess_is_symmetric_and_overridable():
    """A tight +0.24 ft baseline bounce with off-court exit uses symmetric single-team partner tap
    as best guess, stays None if neither/both tap, and remains overridable by verified next serve."""
    fps = 24
    stream = []
    # f.0..55: Team B hits blazing drive from far side across net -> bounces right on near baseline at f=52
    for f in range(95):
        if f <= 35:
            py = 210.0 if (f // 15) % 2 == 0 else 430.0
            by = 10.0 if py < 300 else 34.0
            ball = {"pixel": [670.0, py], "court_ft": [10.0, by], "speed_mph": 40.0, "interpolated": False}
            pls = _players_active()
        elif f <= 56:
            frac = (f - 36) / 20.0
            py = 180.0 + frac * 550.0  # crosses net and passes baseline (y_px=646) at f=52 -> exits at f=56
            by = 13.0 + frac * 37.0
            ball = {"pixel": [820.0, py], "court_ft": [13.8, by], "speed_mph": 45.0, "interpolated": False}
            pls = _players_active()
        else:
            ball = None
            pls = _players_team_b_tap(min(1.0, (f - 57) / 16.0))
        stream.append({"frame_idx": f, "timestamp_s": f / float(fps), "players": pls, "ball": ball})

    contacts = [
        {"frame_idx": 15, "kind": "paddle_hit", "team": "A", "player_id": 1},
        {"frame_idx": 36, "kind": "paddle_hit", "team": "B", "player_id": 4},
    ]
    # Bounce at px=[834, 650.7] -> raw homography ≈ [13.97, 44.24] (+0.24 ft past near baseline)
    telem = {
        "fps": float(fps), "court": COURT, "telemetry_stream": stream,
        "bounces": [{"frame_idx": 52, "pixel": [834.0, 650.7], "court_ft": [13.97, 44.24], "is_ground_bounce": True}],
        "contact_timeline": contacts,
    }
    frames = {r["frame_idx"]: r for r in stream}
    dead = detect_dead_ball_stall(telem, (0, 56), frames, contacts, float(fps), projection=NET_PROJ)
    assert dead is not None and dead["mode"] == "post_bounce_exit"

    # Team B immediately taps paddles -> Best-guess UNRETURNED_WINNER for Team B
    res = resolve_dead_ball_outcome(telem, (0, 56), frames, contacts, float(fps), dead_info=dead, projection=NET_PROJ)
    assert res is not None
    assert res["winner_team"] == "B"
    assert res["reason"] == "UNRETURNED_WINNER"
    assert res["best_guess"] is True

    # If NO team taps (everyone stands still at normal spacing), borderline call stays unresolved (None)
    neutral_stream = []
    for r in stream:
        if r["frame_idx"] > 56:
            pls_still = [{**p, "speed_mph": 0.5, "walking": True} for p in _players_active()]
            neutral_stream.append({**r, "players": pls_still})
        else:
            neutral_stream.append(r)
    neutral_frames = {r["frame_idx"]: r for r in neutral_stream}
    neutral_telem = {**telem, "telemetry_stream": neutral_stream}
    res_neutral = resolve_dead_ball_outcome(neutral_telem, (0, 56), neutral_frames, contacts, float(fps), projection=NET_PROJ)
    assert res_neutral is None

    # A best-guess inferred call is STILL automatically overridden by a verified next-serve formation
    rule_frames = [{"frame_idx": f} for f in range(120)]
    ev = {
        "frame_idx": 56, "winner_team": "B", "source": "inferred", "reason": "UNRETURNED_WINNER",
        "serve_team": "B",
        "next_serve": {
            "team": "B", "frame_idx": 100, "tracked_formation": True,
            "continuity": {"verified": True, "id_map": {3: 3, 4: 4}, "swapped": False,
                           "same_server": False, "partner_took_over": True, "method": "continuous_track"},
        },
        "serve_formation": {
            "current": {"mode": "doubles", "team": "B", "server_id": 4, "box": "odd", "partner_layout": {3: "even", 4: "odd"}, "frame_idx": 5},
            "next": {"mode": "doubles", "team": "B", "server_id": 3, "box": "even", "partner_layout": {3: "even", 4: "odd"}, "frame_idx": 100},
        },
    }
    audit = apply_score_timeline(rule_frames, [0, 0], "B", 1, "doubles", [ev], allow_server_calibration=False, use_serve_positions=True)
    assert audit[0]["winner_team"] == "A"
    assert audit[0]["overridden_by_next_serve"] is True
    assert audit[0]["after"] == {"score": [0, 0], "serving_team": "B", "server_number": 2}
