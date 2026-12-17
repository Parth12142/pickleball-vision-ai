"""Comprehensive regression tests for rally reliability upgrades (Tasks 1–11).

All tests are synthetic and self-contained; none depend on private video clips or
hardcoded filenames/timestamps.
"""

import json
import math
from pathlib import Path

import pytest

from frontend import clip_score_review as review
from pbbase.court.homography import CourtCalibrator
from pbbase.models.audit_and_mine import (
    HARD_FRAME_CATEGORIES,
    export_hard_frame_dataset,
    identify_hard_frames,
)
from pbbase.rules.basic_scoring import _rally_fault, _recover_ending, score_clip_rallies
from pbbase.rules.dead_ball import (
    detect_post_rally_collection,
    detect_rolling_ball,
    diminishing_rebounds,
    is_pre_serve_preparation,
)
from pbbase.rules.decision_arbitrator import (
    arbitrate_hypotheses,
    explain_unresolved_rally,
    score_decision_evidence,
)
from pbbase.rules.double_bounce import detect_double_bounce, detect_unreturned_winner
from pbbase.rules.general_scoring import general_rally_windows
from pbbase.rules.multipass_analyzer import MultiPassRallyAnalyzer, ReplayFrameCache
from pbbase.rules.net_dead_ball import far_side_net_fault, straight_on_net_fault
from pbbase.rules.player_state import (
    analyze_player_behavior,
    is_doubles_serve_formation,
    post_event_relaxation,
)
from pbbase.rules.rally_state_machine import RallyState, build_rally_state_timeline
from pbbase.tracking.contacts import last_touch
from pbbase.tracking.trajectory_physics import (
    classify_shot_type,
    fit_parabolic_flight,
    forward_backward_gap_consistency,
    recover_incoming_flight_from_pixels,
)

NET = ([(200.0, 350.0), (1000.0, 350.0)], [(200.0, 270.0), (1000.0, 270.0)])
CORNERS = [(360.0, 200.0), (960.0, 200.0), (1120.0, 620.0), (200.0, 620.0)]


def _calibrated_court():
    cal = CourtCalibrator(CORNERS, image_size=(1334, 754))
    return cal, {
        "calibrated": True,
        "pose_calibrated": cal.result.pose_calibrated,
        "corners_px": [list(c) for c in CORNERS],
        "dimensions_ft": {"width": 20.0, "length": 44.0, "net_y": 22.0, "nvz_depth": 7.0},
    }


# ---------------------------------------------------------------------------
# Task 1: Straight-on net fault detection & legal tape-graze rejection
# ---------------------------------------------------------------------------

def _straight_on_net_scene(*, legal_let=False):
    near_p = {"id": 1, "court_ft": [10.0, 29.0], "box": [590.0, 290.0, 690.0, 440.0]}
    far_p = {"id": 3, "court_ft": [10.0, 15.0], "box": [600.0, 160.0, 670.0, 265.0]}
    # Incoming descent from far -> hit by near player at f=5 -> straight-on rise (dx ~ 0!)
    pts = [
        (0, (660.0, 220.0)), (1, (656.0, 245.0)), (2, (652.0, 275.0)),
        (3, (648.0, 305.0)), (4, (646.0, 330.0)), (5, (645.0, 354.0)),
        # Straight-on vertical rise toward tape (y=270, x barely moves!)
        (6, (645.0, 332.0)), (7, (644.0, 310.0)), (8, (644.0, 290.0)),
        (9, (644.0, 278.0)),  # Net impact just below tape (rel=0.10)
    ]
    if legal_let:
        # Grazes tape and clears over into far court (y < 270!)
        pts += [
            (10, (644.0, 260.0)), (11, (644.0, 248.0)), (12, (644.0, 242.0)),
            (13, (644.0, 244.0)), (14, (644.0, 252.0)), (15, (644.0, 262.0)),
        ]
    else:
        # Drops straight down to base of net (f=13, y=332), rebounds to 305 (rise=27px),
        # drops to f=20 (y=350), rebounds to 338 (rise=12px < 27px!), drops to 362
        ys_drop = [
            296, 312, 326, 333, 325, 315, 308, 305, 309, 318,
            330, 344, 352, 346, 341, 339, 343, 350, 358, 364,
        ]
        for k, yv in enumerate(ys_drop, 10):
            pts.append((k, (645.0 + 0.5 * (k - 9), float(yv))))

    frames = {}
    track = []
    for f, px in pts:
        cft = [10.0, 14.0 + 2.0 * f] if f < 5 else [10.0, 29.0]
        frames[f] = {
            "frame_idx": f,
            "timestamp_s": f / 24.0,
            "players": [near_p, far_p],
            "ball": {"pixel": list(px), "court_ft": cft, "track_id": 7, "interpolated": False},
        }
        track.append((f, cft))
    return track, frames


def test_straight_on_net_fault_detected_with_minimal_horizontal_motion():
    track, frames = _straight_on_net_scene(legal_let=False)
    res = straight_on_net_fault(track, [], frames, NET, 24.0)
    assert res is not None
    hit, impact, first_reb, second_reb, ev = res
    assert hit == 5
    assert impact == 9
    assert 12 <= first_reb <= 14
    assert 20 <= second_reb <= 23
    assert ev["straight_on"] is True


def test_legal_tape_graze_shot_clearing_net_is_not_called_net_fault():
    track, frames = _straight_on_net_scene(legal_let=True)
    assert straight_on_net_fault(track, [], frames, NET, 24.0) is None


# ---------------------------------------------------------------------------
# Task 2: Ballistic trajectory physics, VFR, gap consistency & incoming flight
# ---------------------------------------------------------------------------

def test_parabolic_fit_handles_variable_frame_rates_and_shot_types():
    # Simulate a high lob at non-uniform timestamps
    ts = [0.0, 0.04, 0.09, 0.14, 0.22, 0.30, 0.41, 0.52, 0.65, 0.80, 0.95]
    frames = {}
    samples = []
    for idx, t in enumerate(ts):
        u = 600.0 - 380.0 * t
        v = 210.0 - 300.0 * t + 0.5 * 820.0 * (t ** 2)
        frames[idx] = {"frame_idx": idx, "timestamp_s": t}
        samples.append((idx, (u, v)))
    fit = fit_parabolic_flight(samples, frames, 24.0)
    assert fit is not None
    assert fit["rmse_px"] < 1.0
    assert 790.0 <= fit["gravity_px_s2"] <= 850.0
    assert classify_shot_type(fit, 85.0) == "lob"


def test_forward_backward_gap_consistency_separates_continuous_from_broken_arcs():
    frames = {f: {"frame_idx": f, "timestamp_s": f / 30.0} for f in range(20)}
    pts = [(f, (200.0 + 12.0 * f, 150.0 + 4.0 * f + 0.5 * 500.0 * ((f / 30.0) ** 2))) for f in range(20)]
    pre, post = pts[:7], pts[11:]  # 4-frame (~0.13s) gap
    ok = forward_backward_gap_consistency(pre, post, frames, 30.0, 80.0)
    assert ok is not None and ok["consistent"] is True

    # Discontinuous deflected arc after gap must fail consistency
    post_broken = [(f, (p[0] - 80.0, p[1] - 70.0)) for f, p in post]
    bad = forward_backward_gap_consistency(pre, post_broken, frames, 30.0, 80.0)
    assert bad is not None and bad["consistent"] is False


def test_incoming_flight_recovery_resolves_diagonal_lob_when_3d_stayed_on_near_side():
    cal, court = _calibrated_court()
    b_land = cal.court_to_pixel(-2.0, 36.0)
    # Build a clean parabolic lob from far player (above tape, v~170) down to (-2.0, 36.0)
    # while deliberately corrupting `court_ft` to stay on Team A's half (simulating missed far anchor).
    n_pts = 18
    t_end = (n_pts - 1) / 24.0
    u0, v0 = 560.0, 175.0
    u1, v1 = b_land
    g = 850.0
    vy0 = (v1 - v0 - 0.5 * g * (t_end ** 2)) / t_end
    vx = (u1 - u0) / t_end

    frames = {}
    track = []
    far_p = {"id": 4, "court_ft": [6.0, 2.0], "box": [520.0, 120.0, 595.0, 210.0]}
    near_p = {"id": 2, "court_ft": [6.0, 34.0], "box": [360.0, 360.0, 440.0, 520.0]}
    for f in range(n_pts):
        t = f / 24.0
        px = (u0 + vx * t, v0 + vy0 * t + 0.5 * g * (t ** 2))
        frames[f] = {
            "frame_idx": f,
            "timestamp_s": t,
            "players": [far_p, near_p],
            "ball": {"pixel": list(px), "court_ft": [5.0, 34.0], "track_id": 3, "interpolated": False},
        }
        track.append((f, [5.0, 34.0]))

    bounce = {"frame_idx": n_pts - 1, "pixel": list(b_land), "court_ft": [-2.0, 36.0], "is_ground_bounce": True}
    phys = recover_incoming_flight_from_pixels(track, bounce, -1, frames, court, NET, 24.0)
    assert phys is not None
    assert phys["crossed"] is True
    assert phys["hitter_team"] == "B"
    assert phys["winner_team"] == "A"


# ---------------------------------------------------------------------------
# Task 3 & Task 9: Dead ball, rolling ball, pre-serve prep, 12-state FSM
# ---------------------------------------------------------------------------

def test_detect_rolling_ball_and_reject_high_bounce():
    frames = {f: {"frame_idx": f, "timestamp_s": f / 24.0} for f in range(15)}
    rolling = [(f, (500.0 + 3.0 * f, 360.0 + 0.5 * f)) for f in range(12)]
    assert detect_rolling_ball(rolling, frames, 24.0, 80.0) is not None

    bouncing = [(f, (500.0 + 3.0 * f, 360.0 - 50.0 * abs(math.sin(f * 0.6)))) for f in range(12)]
    assert detect_rolling_ball(bouncing, frames, 24.0, 80.0) is None


def test_pre_serve_preparation_filtered_in_doubles_without_extra_rally():
    # Server holds/bounces ball behind near baseline for 2.2s (f=0..52), pauses 1.2s,
    # then serves across the net at f=82..106.
    frames = []
    for f in range(108):
        players = [
            {"id": 1, "court_ft": [12.0, 46.5], "box": [700, 480, 780, 660]},
            {"id": 2, "court_ft": [4.0, 45.5], "box": [350, 480, 430, 660]},
            {"id": 3, "court_ft": [14.0, 14.5], "box": [760, 180, 820, 290]},
            {"id": 4, "court_ft": [5.0, 1.0], "box": [480, 110, 540, 220]},
        ]
        ball = None
        if f <= 52:
            # Sustained baseline bouncing behind baseline (y=47..52) beside P1
            y_ft = 47.0 + 5.0 * abs(math.sin(f * 0.25))
            ball = {"pixel": [740.0, 580.0 + 20.0 * math.sin(f * 0.25)], "court_ft": [12.0, y_ft],
                    "track_id": 1, "interpolated": False}
        elif f >= 82:
            # Real serve crossing net from near baseline to far court
            frac = (f - 82) / 24.0
            ball = {"pixel": [740.0 - 200.0 * frac, 540.0 - 340.0 * frac],
                    "court_ft": [12.0 - 7.0 * frac, 44.0 - 38.0 * frac],
                    "track_id": 2, "interpolated": False}
        frames.append({"frame_idx": f, "timestamp_s": f / 24.0, "players": players, "ball": ball})

    telem = {"fps": 24.0, "telemetry_stream": frames, "bounces": []}
    windows = general_rally_windows(telem)
    assert len(windows) == 1
    assert windows[0][0] >= 82


def test_rally_state_machine_distinguishes_all_lifecycle_phases():
    frames = []
    for f in range(90):
        players = [
            {"id": 1, "court_ft": [12.0, 44.5 if f < 15 or f > 72 else 30.0], "box": [700, 400, 780, 560]},
            {"id": 2, "court_ft": [5.0, 44.5 if f < 15 or f > 72 else 30.0], "box": [400, 400, 480, 560]},
            {"id": 3, "court_ft": [14.0, 15.0], "box": [760, 180, 820, 290]},
            {"id": 4, "court_ft": [5.0, 1.0 if f < 15 or f > 72 else 14.0], "box": [480, 110, 540, 220]},
        ]
        ball = None
        if 5 <= f <= 70:
            y_ft = 44.0 if f < 15 else max(6.0, 44.0 - (f - 15) * 0.9)
            px = [740.0, 480.0] if f >= 60 else [640.0, 300.0]
            ball = {"pixel": px, "court_ft": [10.0, y_ft], "track_id": 1, "interpolated": False}
        frames.append({"frame_idx": f, "timestamp_s": f / 24.0, "players": players, "ball": ball})

    telem = {
        "fps": 24.0,
        "telemetry_stream": frames,
        "bounces": [{"frame_idx": 30, "is_ground_bounce": True, "court_ft": [10.0, 10.0]}],
        "contact_timeline": [{"frame_idx": 35, "kind": "paddle_hit", "team": "B"}],
    }
    decisions = [{
        "frame_idx": 50,
        "winner_team": "A",
        "fault_type": "NET_FAULT",
        "serve_frame": 15,
        "net_drop_frame": 54,
        "rally_window": (15, 54),
        "tracking_window": (15, 70),
    }]
    tl = build_rally_state_timeline(telem, decisions, fps=24.0)
    seen = set(tl["summary"])
    assert RallyState.SERVE_PREPARATION.value in seen
    assert RallyState.SERVE_CONTACT.value in seen
    assert RallyState.ACTIVE_RALLY.value in seen
    assert RallyState.GROUND_BOUNCE.value in seen
    assert RallyState.PADDLE_CONTACT.value in seen
    assert RallyState.NET_CONTACT.value in seen
    assert RallyState.CONFIRMED_RALLY_ENDING.value in seen
    assert RallyState.DEAD_BALL.value in seen
    assert RallyState.BALL_COLLECTION.value in seen


# ---------------------------------------------------------------------------
# Task 4: Far-side net fault detection
# ---------------------------------------------------------------------------

def test_far_side_net_fault_detects_mesh_stop_and_vetoes_clear_shot(monkeypatch):
    import pbbase.rules.net_dead_ball as ndb

    frames = {}
    track = []
    # Ball descends from far court (y=12..21) into net mesh (y_px=200..305), then stalls & disappears
    pts = [
        (0, (510.0, 180.0), 10.0), (1, (515.0, 196.0), 12.0), (2, (520.0, 214.0), 14.0),
        (3, (525.0, 234.0), 16.0), (4, (530.0, 256.0), 18.0), (5, (534.0, 278.0), 19.5),
        (6, (533.0, 292.0), 20.3), (7, (531.0, 305.0), 21.0), (8, (531.0, 305.0), 21.1),
    ]
    for f in range(36):
        # Players walk away / relax after f=8
        away = f > 10
        players = [
            {"id": 1, "court_ft": [6.0, 30.0 + (0.2 * (f - 10) if away else 0)], "facing_net": not away},
            {"id": 2, "court_ft": [14.0, 30.0 + (0.2 * (f - 10) if away else 0)], "facing_net": not away},
        ]
        frames[f] = {"frame_idx": f, "timestamp_s": f / 24.0, "players": players, "ball": None}
    for f, px, cy in pts:
        frames[f]["ball"] = {"pixel": list(px), "court_ft": [6.0, cy], "track_id": 5, "interpolated": False}
        track.append((f, [6.0, cy]))

    # Case 1: High-res replay confirms mesh drop / no crossing
    monkeypatch.setattr(
        ndb, "_highres_far_mesh_check",
        lambda *a, **kw: {"cleared_to_near": False, "mesh_drop_confirmed": True, "tape_pulse": False, "spots_found": 3},
    )
    res = far_side_net_fault(track, [], frames, NET, 24.0, "dummy.mp4")
    assert res is not None and res[0] == 8 and res[1] == "B"

    # Case 2: High-res replay sees ball clearing onto near court -> MUST VETO!
    monkeypatch.setattr(
        ndb, "_highres_far_mesh_check",
        lambda *a, **kw: {"cleared_to_near": True, "mesh_drop_confirmed": False, "tape_pulse": False, "spots_found": 0},
    )
    assert far_side_net_fault(track, [], frames, NET, 24.0, "dummy.mp4") is None


# ---------------------------------------------------------------------------
# Task 5: Player behavior analysis (strictly supplementary)
# ---------------------------------------------------------------------------

def test_player_behavior_captures_celebration_retreat_and_serve_formation():
    frames = {}
    for f in range(30):
        # First 10 frames active spread; then teammates converge & walk back
        if f < 10:
            p1, p2 = [6.0, 29.0], [14.0, 29.0]
            away = False
        else:
            t = (f - 10) / 19.0
            p1 = [7.5 + 1.4 * t, 29.0 + 2.4 * t]
            p2 = [12.5 - 1.4 * t, 29.0 + 2.4 * t]
            away = True
        frames[f] = {
            "frame_idx": f,
            "timestamp_s": f / 24.0,
            "players": [
                {"id": 1, "court_ft": p1, "box": [400, 350, 480, 520], "facing_net": not away},
                {"id": 2, "court_ft": p2, "box": [700, 350, 780, 520], "facing_net": not away},
                {"id": 3, "court_ft": [5.0, 14.0], "box": [450, 150, 510, 260], "facing_net": not away},
                {"id": 4, "court_ft": [15.0, 14.0], "box": [750, 150, 810, 260], "facing_net": not away},
            ],
            "ball": None,
        }
    score, summary = post_event_relaxation(frames, 10, 29, 24.0)
    assert score >= 0.5
    assert summary["celebration_frames"] >= 3
    assert summary["retreat_to_serve_frames"] >= 3

    # Serve formation check
    form_frames = {
        0: {
            "players": [
                {"id": 1, "court_ft": [15.0, 44.5]},
                {"id": 2, "court_ft": [5.0, 44.5]},
                {"id": 3, "court_ft": [5.0, 1.0]},
                {"id": 4, "court_ft": [15.0, 15.0]},
            ]
        }
    }
    assert is_doubles_serve_formation(form_frames, 0) == "A"


# ---------------------------------------------------------------------------
# Task 7: Double-bounce & unreturned winner with back-wall barrier rebound
# ---------------------------------------------------------------------------

def test_unreturned_winner_beats_subsequent_back_wall_barrier_rebound():
    cal, court = _calibrated_court()
    frames = {}
    track = []
    # Shot from Team B crosses net -> lands IN BOUNDS at f=16 (12.5, 40.5) ->
    # escapes past near baseline f=17..22 (43..55) on tid=8 -> disappears ->
    # new track tid=9 bounces back off back wall at f=38 (19.0, 47.2)!
    near_players = [
        {"id": 1, "court_ft": [5.0, 30.0], "box": [400, 340, 480, 500]},
        {"id": 2, "court_ft": [16.0, 31.0], "box": [820, 340, 900, 500]},
    ]
    pts = [(f, [10.0 + 0.15 * f, 12.0 + 1.8 * f], 8) for f in range(17)]
    pts += [(17 + k, [12.7 + 0.2 * k, 43.2 + 2.6 * k], 8) for k in range(6)]
    pts += [(35 + k, [18.5 + 0.15 * k, 49.0 - 0.35 * k], 9) for k in range(7)]
    for f in range(42):
        frames[f] = {"frame_idx": f, "timestamp_s": f / 24.0, "players": near_players, "ball": None}
    for f, cft, tid in pts:
        px = cal.court_to_pixel(*cft)
        frames[f]["ball"] = {"pixel": list(px), "court_ft": cft, "track_id": tid, "interpolated": False}
        track.append((f, cft))

    bounces = [
        {"frame_idx": 16, "court_ft": [12.4, 40.8], "pixel": list(cal.court_to_pixel(12.4, 40.8)), "is_ground_bounce": True},
        {"frame_idx": 38, "court_ft": [19.0, 47.2], "pixel": list(cal.court_to_pixel(19.0, 47.2)), "is_ground_bounce": True},
    ]
    fault_ev = {}
    fault = _rally_fault(track, bounces, frames, court, NET, 24.0, extra_evidence=fault_ev)
    assert fault is not None
    assert fault[1] == "B"
    assert fault[2] == "UNRETURNED_WINNER"
    assert fault[0] <= 22
    assert fault_ev[fault]["ignored_wall_rebound"] is True


def test_double_bounce_detects_passive_hop_and_rejects_paddle_reversal():
    _, court = _calibrated_court()
    receivers = [{"id": 3, "court_ft": [16.0, 8.0], "box": [820, 150, 890, 260]}]
    frames = {}
    track = []
    # Shot from Team A crosses net to Team B (6.0, 14.0) at f=14, hops forward to (4.5, 9.0) at f=26
    for f in range(34):
        if f <= 14:
            cft = [10.0 - 4.0 * (f / 14.0), 34.0 - 20.0 * (f / 14.0)]
        elif f <= 26:
            frac = (f - 14) / 12.0
            cft = [6.0 - 1.5 * frac, 14.0 - 5.0 * frac]
        else:
            frac = (f - 26) / 8.0
            cft = [4.5 - 0.4 * frac, 9.0 - 1.2 * frac]
        frames[f] = {
            "frame_idx": f, "timestamp_s": f / 24.0, "players": receivers,
            "ball": {"pixel": [500.0, 240.0], "court_ft": cft, "track_id": 1, "interpolated": False},
        }
        track.append((f, cft))
    bounces = [
        {"frame_idx": 14, "court_ft": [6.0, 14.0], "pixel": [500.0, 240.0], "is_ground_bounce": True},
        {"frame_idx": 26, "court_ft": [4.5, 9.0], "pixel": [470.0, 220.0], "is_ground_bounce": True},
    ]
    res = detect_double_bounce(track, bounces, frames, court, NET, 24.0)
    assert res is not None and res[0] == 26 and res[1] == "A"

    # Reversing direction back toward net after f=14 (a paddle return!) MUST BE REJECTED
    bounces_rev = [
        {"frame_idx": 14, "court_ft": [6.0, 14.0], "pixel": [500.0, 240.0], "is_ground_bounce": True},
        {"frame_idx": 26, "court_ft": [13.0, 18.5], "pixel": [700.0, 260.0], "is_ground_bounce": True},
    ]
    assert detect_double_bounce(track, bounces_rev, frames, court, NET, 24.0) is None


# ---------------------------------------------------------------------------
# Task 8: last_touch net-crossing volley guard & first-out-bounce fallback
# ---------------------------------------------------------------------------

def test_last_touch_rejects_earlier_hit_after_ball_crossed_and_returned():
    # Team A hit at f=10 -> ball crossed deep into Team B (y=14..18) at f=15..18 ->
    # returned to Team A's side (y=36) at f=25 -> must NOT attribute f=10 (Team A) as last touch!
    frames = {}
    ys = [36, 33, 29, 25, 21, 17, 15, 16, 19, 23, 27, 31, 35, 38, 40, 41]
    for idx, y in enumerate(ys, 10):
        frames[idx] = {
            "frame_idx": idx, "timestamp_s": idx / 24.0,
            "ball": {"pixel": [400.0, 300.0], "court_ft": [8.0, float(y)], "track_id": 6, "interpolated": False},
        }
    hits = [{"frame_idx": 10, "timestamp_s": 10 / 24.0, "kind": "paddle_hit", "team": "A", "track_id": 6}]
    assert last_touch(hits, frames, 0, 25, 24.0) is None


def test_fallback_uses_first_out_bounce_and_true_hitter_not_second_dead_bounce():
    # Team B hits wide right at f=15 -> 1st out bounce at f=24 (21.8, 20.5) -> 2nd bounce at f=34 (25.2, 19.6)
    frames = []
    for f in range(38):
        if f < 15:
            cft = [12.0, 30.0 - f]
        else:
            cft = [14.0 + 0.6 * (f - 15), 16.0 + 0.3 * (f - 15)]
        frames.append({
            "frame_idx": f, "timestamp_s": f / 24.0, "players": [],
            "ball": {"pixel": [900.0 + 6.0 * f, 320.0], "court_ft": cft, "track_id": 4, "interpolated": False},
        })
    telem = {
        "fps": 24.0,
        "telemetry_stream": frames,
        "bounces": [
            {"frame_idx": 5, "court_ft": [12.0, 25.0], "is_ground_bounce": True},
            {"frame_idx": 24, "court_ft": [21.8, 20.5], "is_ground_bounce": True},
            {"frame_idx": 34, "court_ft": [25.2, 19.6], "is_ground_bounce": True},
        ],
        "contact_timeline": [
            {"frame_idx": 15, "timestamp_s": 15 / 24.0, "kind": "paddle_hit", "team": "B", "track_id": 4},
        ],
    }
    pred = review._fallback_rally_prediction(
        telem, (0, 37), {r["frame_idx"]: r for r in frames}, 24.0, opening_supported=True,
    )
    assert pred is not None
    assert pred["frame_idx"] == 24
    assert pred["winner_team"] == "A"
    assert pred["reason"] == "OUT_OF_BOUNDS"


# ---------------------------------------------------------------------------
# Task 6 & Task 10: Decision arbitrator & Multi-pass analyzer
# ---------------------------------------------------------------------------

def test_decision_arbitrator_prefers_causal_earlier_winner_and_abstains_on_tie():
    frames = {f: {"frame_idx": f, "timestamp_s": f / 24.0, "players": []} for f in range(50)}
    track = [(f, [10.0, 30.0]) for f in range(50)]

    # Earlier verified UNRETURNED_WINNER beats later dead-ball OOB > 0.45s later
    early_win = {"frame_idx": 20, "winner_team": "B", "fault_type": "UNRETURNED_WINNER",
                 "observed_in_bounds": True, "first_landing_frame": 16}
    late_oob = {"frame_idx": 40, "winner_team": "A", "fault_type": "OUT_OF_BOUNDS",
                "confirmed_out_landing": True}
    chosen = arbitrate_hypotheses([late_oob, early_win], track, [], frames, {}, NET, 24.0)
    assert chosen is not None and chosen["winner_team"] == "B" and chosen["frame_idx"] == 20

    # Two simultaneous conflicting high-confidence hypotheses MUST abstain (return None)
    tie_a = {"frame_idx": 25, "winner_team": "A", "fault_type": "OUT_OF_BOUNDS", "confirmed_out_landing": True}
    tie_b = {"frame_idx": 26, "winner_team": "B", "fault_type": "OUT_OF_BOUNDS", "confirmed_out_landing": True}
    assert arbitrate_hypotheses([tie_a, tie_b], track, [], frames, {}, NET, 24.0) is None
    msg = explain_unresolved_rally(track, [], frames, NET, 24.0, competing=[tie_a, tie_b])
    assert "competing ending hypotheses" in msg


def test_multipass_analyzer_emits_confidence_evidence_and_6_pass_diagnostics():
    track, frames_dict = _straight_on_net_scene(legal_let=False)
    _, court = _calibrated_court()
    telem = {
        "fps": 24.0,
        "resolution": "1334x754",
        "court": court,
        "telemetry_stream": [frames_dict[k] for k in sorted(frames_dict)],
        "bounces": [],
    }
    res = MultiPassRallyAnalyzer().analyze(telem, automatic_doubles=True, starting_state_known=False)
    assert len(res["diagnostics"]["passes_executed"]) == 6
    assert res["rally_state_timeline"]["states"]
    assert res["decisions"]
    assert "confidence" in res["decisions"][0]
    assert "supporting_evidence" in res["decisions"][0]


# ---------------------------------------------------------------------------
# Task 11: Hard-frame mining & YOLO dataset export workflow
# ---------------------------------------------------------------------------

def test_hard_frame_mining_categorizes_and_exports_yolo_scaffold(tmp_path):
    _, court = _calibrated_court()
    stream = []
    for f in range(15):
        ball = {"pixel": [500.0 + f * 5.0, 290.0], "box": [495, 285, 505, 295],
                "court_ft": [10.0, 10.0], "conf": 0.18 if f == 3 else 0.70, "interpolated": False}
        if f == 6:
            ball = None  # missed_ball_gap
        elif f == 9:
            ball["pixel"] = [700.0, 290.0]  # fast_motion_blur + false_positive_jump
        stream.append({
            "frame_idx": f,
            "timestamp_s": f / 24.0,
            "players": [{"id": 1, "box": [490, 260, 540, 340], "court_ft": [10.0, 28.0]}],
            "ball": ball,
        })
    telem = {"fps": 24.0, "resolution": "1334x754", "court": court, "telemetry_stream": stream}
    mined = identify_hard_frames(telem)
    assert set(mined.keys()) == set(HARD_FRAME_CATEGORIES)
    assert mined["missed_ball_gap"]
    assert mined["low_confidence"]
    assert mined["player_occlusion"]
    assert mined["distant_far_ball"]
    assert mined["fast_motion_blur"]
    assert mined["false_positive_jump"]

    telem_file = tmp_path / "sample_base_telemetry.json"
    telem_file.write_text(json.dumps(telem), encoding="utf-8")
    out_dir = tmp_path / "mined_ds"
    manifest = export_hard_frame_dataset(
        [(str(tmp_path / "sample.mp4"), str(telem_file))],
        str(out_dir),
        export_images=False,
    )
    assert manifest["total_hard_frames"] > 0
    assert (out_dir / "data.yaml").is_file()
    assert (out_dir / "hard_frames_manifest.json").is_file()


def test_diminishing_rebounds_accepts_terminal_second_touchdown_at_clip_end():
    """A dead net drop with 1 full rebound followed by a 2nd floor touchdown at clip end resolves cleanly."""
    from pbbase.rules.dead_ball import diminishing_rebounds

    top, h = 270.0, 80.0
    # Impact f0 at +0.10h -> 1st floor drop f4 at +0.76h -> apex f10 at +0.43h -> 2nd floor touchdown f18..19 at +1.04h
    depths = [
        0.10, 0.21, 0.34, 0.48, 0.76,  # initial drop to 1st rebound
        0.71, 0.62, 0.55, 0.50, 0.44, 0.43,  # diminishing rebound to apex
        0.49, 0.54, 0.60, 0.66, 0.85, 0.97, 0.98, 1.04, 1.04,  # 2nd descent ending at floor
    ]
    tail = [(169 + i, (644.0 + 0.8 * i, top + d * h)) for i, d in enumerate(depths)]
    frames = {f: {"frame_idx": f, "timestamp_s": f / 24.0, "players": []} for f, _ in tail}
    res = diminishing_rebounds(tail, frames, 24.0, top, h, min_bounces=2, max_lateral_drift_h=0.95)
    assert res is not None
    assert res["rebound_frames"] == (173, 187) or res["rebound_frames"] == (173, 188)


def test_continuous_tail_track_allows_brief_apex_id_reset_but_rejects_teleport():
    from pbbase.rules.net_dead_ball import _continuous_tail_track

    pixels = [
        (10, (640.0, 300.0)),
        (11, (642.0, 295.0)),
        (14, (646.0, 298.0)),  # brief 2-frame gap (0.125s at 24fps), only 5 px away
        (15, (647.0, 310.0)),
    ]
    frames = {
        10: {"frame_idx": 10, "timestamp_s": 10 / 24.0, "ball": {"track_id": 1}},
        11: {"frame_idx": 11, "timestamp_s": 11 / 24.0, "ball": {"track_id": 1}},
        14: {"frame_idx": 14, "timestamp_s": 14 / 24.0, "ball": {"track_id": 3}},
        15: {"frame_idx": 15, "timestamp_s": 15 / 24.0, "ball": {"track_id": 3}},
    }
    assert _continuous_tail_track(pixels, frames, 10, 15, height=80.0, fps=24.0) is True

    # Teleport across 90 px on track_id switch MUST be rejected
    pixels_bad = [(10, (640.0, 300.0)), (11, (642.0, 295.0)), (14, (735.0, 298.0)), (15, (736.0, 310.0))]
    assert _continuous_tail_track(pixels_bad, frames, 10, 15, height=80.0, fps=24.0) is False
