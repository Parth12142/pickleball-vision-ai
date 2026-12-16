"""Regression tests for rally perception, contact, serve, net-fault, and HUD upgrades."""

from unittest.mock import patch

import cv2
import numpy as np

from pbbase.court.broadcast_fx import BroadcastAnimator
from pbbase.court.homography import CourtCalibrator
from pbbase.rules.net_recovery import net_projection, observed_net_mesh_bounce_out
from pbbase.rules.serve_landing import serve_landing_suggestion
from pbbase.tracking.bounce_detector import SavitzkyGolayBounceAnalyzer
from pbbase.tracking.contacts import paddle_contacts

CORNERS = [(436.0, 192.0), (892.0, 192.0), (1090.0, 645.0), (241.0, 645.0)]


def _calibrator():
    return CourtCalibrator(CORNERS, image_size=(1338, 754))


def test_waist_high_paddle_block_volley_is_not_ground_bounce():
    """A waist-high volley with sharp horizontal speed collapse near a player is a paddle hit."""
    cal = _calibrator()
    pts = [
        (626.0, 282.9),
        (656.6, 305.8),
        (672.9, 321.5),
        (689.3, 337.2),
        (718.6, 357.0),  # P2 waist-high block volley (dx drops 23.4 -> 5.3 px/step)
        (725.3, 340.6),
        (731.8, 323.8),
        (739.6, 309.9),
        (753.9, 284.7),
    ]
    p2 = {"id": 2, "box": [522.7, 291.3, 715.6, 449.1], "court_ft": [9.5, 29.0]}
    stream = [
        {
            "frame_idx": i,
            "timestamp_s": i / 24.0,
            "players": [p2],
            "ball": {"pixel": [x, y], "track_id": 5, "interpolated": False},
        }
        for i, (x, y) in enumerate(pts)
    ]
    res = SavitzkyGolayBounceAnalyzer().analyze_stream(stream, cal, fps=24.0)
    assert res["bounces"] == []
    hits = paddle_contacts({r["frame_idx"]: r for r in stream}, res["bounces"], 24.0)
    assert any(h["frame_idx"] == 4 and h["team"] == "A" for h in hits)


def test_low_energy_dead_ball_bounce_detected_even_with_stale_height():
    """Gentle 2-frame-dwell dead-ball bounces away from players are recovered cleanly."""
    cal = _calibrator()
    pts = [
        (597.1, 307.8),
        (593.8, 305.3),
        (585.5, 302.8),
        (581.7, 302.9),
        (578.2, 304.4),
        (570.2, 310.3),
        (566.7, 314.9),
        (562.0, 319.6),
        (558.9, 324.0),  # nadir (index 8)
        (558.9, 323.1),
        (551.7, 322.9),
        (544.1, 314.0),
        (540.3, 311.1),
        (532.7, 309.3),
        (529.4, 309.3),
    ]
    far_player = {"id": 2, "box": [420.0, 255.0, 505.0, 444.0], "court_ft": [5.0, 31.0]}
    stream = [
        {
            "frame_idx": i,
            "timestamp_s": i / 24.0,
            "players": [far_player],
            "ball": {"pixel": [x, y], "track_id": 9, "interpolated": False, "height_ft": 5.5},
        }
        for i, (x, y) in enumerate(pts)
    ]
    res = SavitzkyGolayBounceAnalyzer().analyze_stream(stream, cal, fps=24.0)
    assert [b["frame_idx"] for b in res["bounces"]] == [8]


def test_paddle_contacts_detects_post_bounce_apex_strike():
    """A player hitting a ball momentarily slow at bounce apex still registers a paddle_hit."""
    p2 = {"id": 2, "box": [380.0, 320.0, 500.0, 500.0], "court_ft": [4.0, 33.0]}
    # Slow apex arrival at frame 2 -> fast cross-court acceleration off paddle
    pts = [
        (430.0, 412.0),
        (431.0, 410.0),
        (432.0, 409.5),  # strike at apex
        (465.0, 385.0),
        (502.0, 358.0),
    ]
    frames = {
        i: {
            "frame_idx": i,
            "timestamp_s": i / 24.0,
            "players": [p2],
            "ball": {"pixel": [x, y], "track_id": 1, "interpolated": False},
        }
        for i, (x, y) in enumerate(pts)
    }
    hits = paddle_contacts(frames, [], 24.0)
    assert [h["frame_idx"] for h in hits] == [2]
    assert hits[0]["team"] == "A"


def test_serve_landing_supports_deep_baseline_server_and_pre_serve_toss():
    """A server standing 5 ft behind baseline with a 0.5s toss still validates as legal."""
    court = {"calibrated": True, "corners_px": CORNERS}
    cal = _calibrator()
    # 12-frame toss beside P1 at (18.2, 49.0), then cross-court serve to (7.5, 5.0)
    track = [(i, (18.3, 49.5 - 0.05 * i)) for i in range(13)]
    for step in range(1, 16):
        frac = step / 15.0
        track.append((12 + step, (18.3 + frac * (7.5 - 18.3), 48.9 + frac * (5.0 - 48.9))))
    server = {"id": 1, "court_ft": [18.0, 49.0], "is_coasting": False}
    frames = {f: {"players": [server]} for f, _ in track}
    landing_px = list(cal.court_to_pixel(7.5, 5.0))
    res = serve_landing_suggestion(
        court,
        {"frame_idx": 27, "pixel": landing_px, "court_ft": [7.5, 5.0]},
        track,
        frames,
        24.0,
    )
    assert res["opening_supported"] is True
    assert res["status"] == "legal"
    assert res["receiving_team"] == "B"


def test_observed_net_mesh_bounce_out_detects_glancing_net_fault():
    """A cross-court shot hitting the net and bouncing twice below the tape calls NET_FAULT."""
    cal = _calibrator()
    telem = {"court": {"corners_px": CORNERS}, "resolution": "1338x754"}
    proj = net_projection(telem)
    assert proj is not None

    # P4 (far-right, Team B) hits cross-court into the net at f=10, then ball bounces
    # repeatedly strictly below top net cord (~269 px) above net base (~350 px).
    p4 = {"id": 4, "box": [835.0, 145.0, 915.0, 290.0], "court_ft": [17.8, 16.0]}
    px_seq = [
        (883.6, 238.6), (884.2, 232.2), (853.4, 225.5), (837.1, 229.7), (818.4, 230.0),
        (801.7, 231.9), (767.1, 240.6), (749.2, 245.3), (731.2, 252.2), (714.0, 259.4),
        (664.5, 284.5), (657.4, 289.2), (647.0, 299.8), (641.6, 306.2), (630.8, 319.6),
        (610.1, 319.3), (604.7, 315.3), (599.9, 309.7), (597.1, 307.8), (593.8, 305.3),
        (585.5, 302.8), (581.7, 302.9), (578.2, 304.4), (570.2, 310.3), (566.7, 314.9),
        (562.0, 319.6), (558.9, 324.0), (558.9, 323.1), (551.7, 322.9), (544.1, 314.0),
        (540.3, 311.1), (532.7, 309.3), (526.0, 310.0), (518.8, 315.7), (515.4, 320.3),
        (504.6, 313.6),
    ]
    frames = {}
    track = []
    for i, (x, y) in enumerate(px_seq):
        cft = list(cal.pixel_to_court_ft(x, y))
        frames[i] = {
            "frame_idx": i,
            "timestamp_s": i / 24.0,
            "players": [p4],
            "ball": {"pixel": [x, y], "court_ft": cft, "track_id": 6, "interpolated": False},
        }
        track.append((i, cft))

    res = observed_net_mesh_bounce_out(track, [], frames, proj, 24.0)
    assert res == (10, "B")

    # If the ball instead rises back above the net tape at the end, do NOT call net fault.
    frames_live = {k: {**v, "ball": dict(v["ball"])} for k, v in frames.items()}
    frames_live[len(px_seq) - 1]["ball"]["pixel"] = [504.6, 240.0]
    assert observed_net_mesh_bounce_out(track, [], frames_live, proj, 24.0) is None


def test_broadcast_hud_avoids_top_left_scorebug_and_formats_nvz_badge():
    """Top-left TV scorebugs move the telemetry HUD to top-center; NVZ badge stays clear."""
    # Plain dark frame -> stays top-left
    plain = np.zeros((754, 1338, 3), dtype=np.uint8)
    anim_plain = BroadcastAnimator(calibrator=None, fps=24.0, clip_lab=True)
    with patch("pbbase.court.broadcast_fx.cv2.rectangle", return_value=plain) as rect:
        anim_plain._draw_telemetry_header_hud(plain, 0, [], None, timestamp_s=0.0)
        x1_plain = rect.call_args_list[0].args[1][0]
    assert x1_plain == 14

    # Synthetic broadcast scorebug in top-left -> auto-docks top-center
    tv = np.full((754, 1338, 3), 25, dtype=np.uint8)
    cv2.rectangle(tv, (20, 45), (300, 125), (245, 245, 245), -1)
    for row_y in range(55, 120, 12):
        cv2.putText(tv, "PBTV 0-0 WATERS", (30, row_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (10, 10, 10), 2)
    anim_tv = BroadcastAnimator(calibrator=None, fps=24.0, clip_lab=True)
    with patch("pbbase.court.broadcast_fx.cv2.rectangle", return_value=tv) as rect:
        anim_tv._draw_telemetry_header_hud(tv, 0, [], None, timestamp_s=0.0)
        x1_tv = rect.call_args_list[0].args[1][0]
    assert x1_tv > 400

    # NVZ badge formatting
    anim_sb = BroadcastAnimator(calibrator=None, fps=24.0, clip_lab=True)
    for nvz_list, expected in [([], "|  NVZ: CLEAR"), (["P4"], "|  NVZ: P4"), (["P3", "P4"], "|  NVZ: 2 PLY")]:
        with patch("pbbase.court.broadcast_fx.cv2.putText", return_value=plain) as put_text:
            anim_sb._draw_scoreboard_overlay(plain, {"nvz_players_in_zone": nvz_list})
            labels = [c.args[1] for c in put_text.call_args_list]
        assert expected in labels


def test_dead_ball_baseline_dribble_windows_suppressed_between_rallies():
    """Baseline-only dribbles between rallies are never treated as playable rally windows."""
    from pbbase.rules.general_scoring import general_rally_windows

    stream = []
    # Rally 1 (f=0..30): crosses from near (40) to far (6)
    for f in range(31):
        y = 40.0 - f * 1.1
        stream.append({"frame_idx": f, "timestamp_s": f / 24.0, "players": [],
                       "ball": {"court_ft": [10.0, y], "interpolated": False}})
    # Gap f=31..70 (40 frames > 24 fps)
    for f in range(31, 71):
        stream.append({"frame_idx": f, "timestamp_s": f / 24.0, "players": [], "ball": None})
    # Dead-ball baseline dribbles behind near baseline (f=71..95, y in [44.2, 46.5], NEVER crosses net)
    for f in range(71, 96):
        stream.append({"frame_idx": f, "timestamp_s": f / 24.0, "players": [],
                       "ball": {"court_ft": [15.5, 45.0 + (f % 3) * 0.4], "interpolated": False}})
    # Gap f=96..135
    for f in range(96, 136):
        stream.append({"frame_idx": f, "timestamp_s": f / 24.0, "players": [], "ball": None})
    # Rally 2 (f=136..170): crosses from far (2) to near (38)
    for f in range(136, 171):
        y = 2.0 + (f - 136) * 1.05
        stream.append({"frame_idx": f, "timestamp_s": f / 24.0, "players": [],
                       "ball": {"court_ft": [8.0, y], "interpolated": False}})
    telem = {
        "fps": 24.0,
        "telemetry_stream": stream,
        "bounces": [
            {"frame_idx": 25, "court_ft": [10.0, 12.5], "is_ground_bounce": True},
            {"frame_idx": 80, "court_ft": [15.5, 45.4], "is_ground_bounce": True},
            {"frame_idx": 90, "court_ft": [15.5, 44.6], "is_ground_bounce": True},
            {"frame_idx": 165, "court_ft": [8.0, 32.5], "is_ground_bounce": True},
        ],
    }
    assert general_rally_windows(telem) == [(0, 30), (136, 170)]


def test_serve_change_and_out_of_box_serve_fault_updates_scoreboard_and_two_bounce():
    """After a side-out, a wrong-box/out serve fault updates the scorecard and resets 2-BOUNCE."""
    from pbbase.rules.basic_scoring import basic_doubles_decisions
    from pbbase.rules.general_scoring import inferred_timeline_events
    from pbbase.rules.score_timeline import apply_score_timeline, sync_multi_rally_two_bounce

    cal = _calibrator()
    court = {"calibrated": True, "corners_px": CORNERS}
    stream = []
    # Rally 1 (f=0..30): Team A serves from near right (16, 45) -> lands far out (16, -3.5) -> Side-out to B!
    for f in range(31):
        frac = f / 25.0 if f <= 25 else 1.0 + (f - 25) * 0.04
        x, y = 16.0, 45.0 + frac * (-3.5 - 45.0)
        px = list(cal.court_to_pixel(x, y))
        p_a = {"id": 1, "court_ft": [16.0, 46.0], "box": [850, 500, 960, 720], "is_coasting": False}
        p_b = {"id": 3, "court_ft": [4.0, 1.0], "box": [440, 60, 510, 190], "is_coasting": False}
        stream.append({"frame_idx": f, "timestamp_s": f / 24.0, "players": [p_a, p_b],
                       "ball": {"pixel": px, "court_ft": [x, y], "track_id": 1, "interpolated": False}})
    # Gap f=31..75
    for f in range(31, 76):
        stream.append({"frame_idx": f, "timestamp_s": f / 24.0, "players": [], "ball": None})
    # Rally 2 (f=76..106): Serve changed to Team B! Team B serves from far-right (x=4, y=-1)
    # straight into the WRONG service box (x=4, y=35 instead of diagonal right box x=10..20) -> SERVE_FAULT!
    for f in range(76, 107):
        step = f - 76
        frac = min(1.0, step / 22.0)
        x = 4.0
        y = -1.0 + frac * 36.0
        px = list(cal.court_to_pixel(x, y))
        p_b = {"id": 3, "court_ft": [4.0, -1.0], "box": [440, 60, 510, 190], "is_coasting": False}
        p_a = {"id": 1, "court_ft": [16.0, 44.0], "box": [850, 500, 960, 720], "is_coasting": False}
        stream.append({"frame_idx": f, "timestamp_s": f / 24.0, "players": [p_a, p_b],
                       "ball": {"pixel": px, "court_ft": [x, y], "track_id": 2, "interpolated": False}})

    telem = {
        "fps": 24.0,
        "resolution": "1338x754",
        "court": court,
        "telemetry_stream": stream,
        "bounces": [
            {"frame_idx": 25, "pixel": list(cal.court_to_pixel(16.0, -3.5)), "court_ft": [16.0, -3.5], "is_ground_bounce": True},
            {"frame_idx": 98, "pixel": list(cal.court_to_pixel(4.0, 35.0)), "court_ft": [4.0, 35.0], "is_ground_bounce": True},
        ],
    }
    serving, decisions = basic_doubles_decisions(telem)
    assert serving == "A"
    assert [(d["frame_idx"], d["winner_team"], d["fault_type"]) for d in decisions] == [
        (25, "B", "OUT_OF_BOUNDS"),
        (98, "A", "SERVE_FAULT"),
    ]
    rules = [{"frame_idx": i, "two_bounce_count": 2, "two_bounce_verified": True} for i in range(len(stream))]
    audit = apply_score_timeline(rules, [0, 0], serving, 2, "doubles", inferred_timeline_events(decisions))
    sync_multi_rally_two_bounce(rules, telem["bounces"], audit)
    # Rally 1: Team A (server 2) faults -> SIDE-OUT to Team B (0-0-1)
    assert audit[0]["state"] == "RALLY_ENDED_SIDE_OUT"
    assert audit[0]["after"] == {"score": [0, 0], "serving_team": "B", "server_number": 1}
    # Rally 2: Team B (server 1) serves into wrong box -> SERVE_FAULT -> 2ND SERVER (0-0-2)
    assert audit[1]["state"] == "RALLY_ENDED_SECOND_SERVER"
    assert audit[1]["after"] == {"score": [0, 0], "serving_team": "B", "server_number": 2}
    # 2-BOUNCE pips reset to 0 after Rally 1 ended and advance to 1 on Rally 2's serve landing
    assert rules[40]["two_bounce_count"] == 0
    assert rules[98]["two_bounce_count"] == 1


def test_practice_bounces_anchor_3d_reconstruction_near_baseline():
    """Filtered pre-serve dribbles still anchor 3D fitting at Z=0 without drifting across the net."""
    from pbbase.rules.general_scoring import general_rally_windows
    from pbbase.tracking.ball_3d_tracker import Ball3DReconstructor

    cal = _calibrator()
    stream = []
    # Rally 1 (f=0..24): real cross-court serve landing at far court (f=20, y=10)
    for f in range(25):
        y = 42.0 - f * 1.6 if f <= 20 else 10.0 - (f - 20) * 1.2
        px = list(cal.court_to_pixel(10.0, y))
        stream.append({
            "frame_idx": f, "timestamp_s": f / 24.0, "players": [],
            "ball": {"pixel": px, "court_ft": [10.0, y], "track_id": 1, "interpolated": False},
        })
    rally1_bounce = {
        "frame_idx": 20, "timestamp_s": 20 / 24.0,
        "pixel": list(cal.court_to_pixel(10.0, 10.0)), "court_ft": [10.0, 10.0],
        "is_ground_bounce": True,
    }
    # Dead-ball gap f=25..65
    for f in range(25, 66):
        stream.append({"frame_idx": f, "timestamp_s": f / 24.0, "players": [], "ball": None})
    # Far-baseline double dribble (f=66..84) by P3 standing behind far baseline (x=4, y=-2)
    p3_box = [485.0, 60.0, 545.0, 178.0]
    p3 = {"id": 3, "box": p3_box, "court_ft": [4.0, -2.0], "speed_mph": 1.2, "is_coasting": False}
    dribble_ys = [95, 108, 125, 148, 168, 177, 165, 146, 130, 124, 135, 160, 175, 162, 142, 128, 118, 110, 104]
    for i, py in enumerate(dribble_ys):
        f = 66 + i
        px = [515.0, float(py)]
        cft = list(cal.pixel_to_court_ft(*px))
        stream.append({
            "frame_idx": f, "timestamp_s": f / 24.0, "players": [p3],
            "ball": {"pixel": px, "court_ft": cft, "track_id": 2, "interpolated": False},
        })
    # Gap after dribble so hold_gap >= 0.35s
    for f in range(85, 115):
        stream.append({"frame_idx": f, "timestamp_s": f / 24.0, "players": [p3], "ball": None})

    sg = SavitzkyGolayBounceAnalyzer().analyze_stream(stream, cal, fps=24.0)
    assert sg["bounces"] == []
    assert len(sg["practice_bounces"]) >= 1
    out_stream, out_bounces = Ball3DReconstructor().reconstruct_stream(
        sg["smoothed_stream"], [rally1_bounce], cal, practice_bounces=sg["practice_bounces"]
    )
    assert [b["frame_idx"] for b in out_bounces] == [20]
    # Every frame of the far-baseline dribble stays near the far baseline (never drifts past net!)
    dribble_court_ys = [out_stream[f]["ball"]["court_ft"][1] for f in range(66, 85) if out_stream[f].get("ball")]
    assert max(dribble_court_ys) < 9.0
    # Between-rally far-baseline dribble window is cleanly suppressed
    wins = general_rally_windows({"fps": 24.0, "telemetry_stream": out_stream, "bounces": out_bounces})
    assert len(wins) == 1 and wins[0][1] <= 24


def test_bounce_replay_rejects_outstretched_volley_and_dropped_peak():
    """bounce_replay rejects both shoulder-height outstretched volleys and shifted non-bottom peaks."""
    from pbbase.tracking import bounce_replay

    cal = _calibrator()
    times = [i / 24.0 for i in range(8)]
    p2 = {"id": 2, "box": [784.5, 309.0, 960.8, 476.9], "court_ft": [15.77, 33.40]}
    # Ball descends into P2's outstretched right paddle at f=4 (y=345.1) then rises at f=5 (y=318.9)
    obs = [
        (0, (944.6, 259.5)),
        (1, (965.5, 281.6)),
        (2, (987.6, 311.7)),
        (3, (998.2, 329.8)),
        (4, (1008.3, 345.1)),
        (5, (1012.8, 318.9)),
        (6, (1014.1, 305.5)),
        (7, (1015.0, 294.0)),
    ]
    stream = [
        {"frame_idx": f, "timestamp_s": times[f], "players": [p2],
         "ball": {"pixel": list(pt), "interpolated": False}}
        for f, pt in obs
    ]
    # Case A: patch recheck dropped true peak f=4 and tried f=3 -> rejected (f=4 is strictly lower)
    dropped_samples = [item for item in obs if item[0] != 4]
    ev_shifted = bounce_replay._replay_event(stream, cal, times, 3, obs[3][1], 19.0, dropped_samples)
    assert ev_shifted is None

    # Case B: evaluating true peak f=4 inside P2's outstretched reach projecting past net -> rejected
    ev_volley = bounce_replay._replay_event(stream, cal, times, 4, obs[4][1], 24.0, obs)
    assert ev_volley is None


