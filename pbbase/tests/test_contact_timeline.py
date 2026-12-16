"""Regression coverage for VFR contact timing and rally evidence."""

import pytest

from frontend import clip_score_review as review
from pbbase.court.homography import CourtCalibrator
from pbbase.models import detector
from pbbase.rules.basic_scoring import basic_doubles_decisions
from pbbase.rules.general_scoring import general_rally_windows, rally_contact_timelines
from pbbase.rules.player_state import resetting
from pbbase.tracking.ball_3d_tracker import Ball3DReconstructor
from pbbase.tracking.bounce_detector import BallBounceDetector, SavitzkyGolayBounceAnalyzer
from pbbase.tracking.contacts import contact_timeline

CORNERS = [(0, 0), (200, 0), (200, 440), (0, 440)]


@pytest.mark.parametrize("duplicate", [False, True])
def test_vfr_intersection_uses_both_legs_and_preserves_the_observed_pixel(duplicate):
    # Contact is between timestamps .16 and .21. Image y continues increasing
    # at .16, even though most of the downward velocity is already gone.
    times = [0, .036, .074, .124, .16, .21, .244, .29, .34, .38, .42]
    when = .177
    stream = []
    for i, t in enumerate(times):
        dt = t - when
        pixel = [100 + 140 * dt, 440 + (820 if dt < 0 else -270) * dt]
        stream.append({"frame_idx": i, "timestamp_s": t, "players": [],
                       "ball": {"pixel": pixel, "track_id": 1}})
    if duplicate:
        stream.insert(3, {**stream[2], "timestamp_s": .09})
        for i, row in enumerate(stream):
            row["frame_idx"] = i
    cal = CourtCalibrator(CORNERS)
    detector = BallBounceDetector()
    for r in stream:
        detector.update(r["ball"], r["frame_idx"], r["timestamp_s"], cal)
    analysis = SavitzkyGolayBounceAnalyzer().analyze_stream(stream, cal, fps=30)
    assert len(analysis["bounces"]) == len(detector.detected_bounces) == 1
    for b in (analysis["bounces"][0], detector.detected_bounces[0].to_dict()):
        assert b["frame_idx"] == 5 + duplicate
        assert b["timestamp_s"] == pytest.approx(when)
        assert b["sub_frame_offset"] == pytest.approx(-.66)
        assert b["pixel"] == pytest.approx([100, 440])
        assert b["court_ft"] == pytest.approx([10, 44])
    ball = analysis["smoothed_stream"][5 + duplicate]["ball"]
    assert ball["pixel"] == stream[5 + duplicate]["ball"]["pixel"]
    assert ball["trail_pixel"] == [100, 440]


def _shank(condition):
    stream = []
    for i in range(20):
        py = 150 - abs(i - 10) * 10
        p = {"id": 8, "court_ft": [10, 12], "box": [78, 100, 122, 200]}
        if condition == "shoes":
            p["box"] = [78, 60, 122, 152]
        if condition == "coast":
            p["is_coasting"] = True
        ball = {"pixel": [100 + i, py], "court_ft": [10, 36 - i * 2],
                "track_id": 2 if condition == "switch" and i >= 13 else 1}
        if condition == "interpolated" and i == 10:
            ball["interpolated"] = True
        if condition == "straight":
            ball["pixel"][1] = 100 + i * 5
        stream.append({"frame_idx": i, "timestamp_s": i/25, "ball": ball,
                       "players": [p] if i == 10 else []})
    return {"fps": 25, "court": {"calibrated": True, "corners_px": CORNERS}, "telemetry_stream": stream,
            "bounces": [{"frame_idx": 19, "court_ft": [10, -2], "pixel": [100, -20]}]}


@pytest.mark.parametrize("case", ["shank", "straight", "switch", "shoes", "coast", "interpolated"])
def test_receiver_touch_needs_both_a_kink_and_a_connected_player(case):
    t = _shank(case)
    _, (row,) = basic_doubles_decisions(t)
    assert row["fault_type"] == "OUT_OF_BOUNDS"
    assert row["winner_team"] == ("A" if case == "shank" else "B")
    if case == "shank":
        assert row["last_touch"]["frame_idx"] == 10
        assert row["last_touch"]["team"] == "B"


def test_alternating_volley_contacts_split_3d_without_ground_bounces():
    stream = []
    for f in range(49):
        y = 100 + 10 * abs((f % 16) - 8)
        player = {"id": f // 8 % 2, "box": [60, y-45, 130, y+55],
                  "court_ft": [10, 30 if y == 180 else 14]}
        stream.append({"frame_idx": f, "timestamp_s": f/30,
                       "players": [player] if f % 8 == 0 else [],
                       "ball": {"pixel": [100, y], "track_id": 1}})
    contacts = contact_timeline(stream, [], 30)
    assert [c["team"] for c in contacts] == ["B", "A", "B", "A", "B"]
    recon = Ball3DReconstructor()
    anchors, _ = recon._find_shot_anchors(stream, recon._scrub_outliers(stream), [], CourtCalibrator(CORNERS))
    assert [a.frame_idx for a in anchors if a.kind == "paddle_hit"] == [8, 16, 24, 32, 40]
    score = {"frame_idx": 48, "rally_window": (0, 48), "winner_team": "A", "fault_type": "NET_FAULT",
             "serve_frame": 0, "serve_team": "A"}
    graph, = rally_contact_timelines({"fps": 30, "telemetry_stream": stream}, [score])
    assert [e["kind"] for e in graph["events"]] == ["serve", *(["volley"] * 5), "net_fault"]


@pytest.mark.parametrize("case", ["unsupported", "walking", "off_court", "huddle", "away", "active", "coasting"])
def test_mid_clip_toss_guard_with_or_without_low_signal(monkeypatch, case):
    monkeypatch.setattr(review, "score_decisions", lambda _: [])
    monkeypatch.setattr(review, "unverified_net_suggestions", lambda *_: {})
    stream = []
    for f in range(100):
        players = [{"id": i, "court_ft": [5 + 10*(i % 2), 13 if i < 2 else 31]} for i in range(4)]
        for i, p in enumerate(players):
            if case == "off_court":
                p["court_ft"][0] += 20
            if case == "huddle" and i == 1:
                p["court_ft"][0] = 6
            if case in ("walking", "coasting"):
                p["court_ft"][1] += (-1 if i < 2 else 1) * f * 0.14
                p["is_coasting"] = case == "coasting"
            if case == "away":
                p["facing_net"] = False
        stream.append({"frame_idx": f, "players": players, "timestamp_s": f/30, "ball":
                       {"court_ft": [9, 32]} if 50 <= f <= 85 or f <= 10 else None})
    t = {"fps": 30, "telemetry_stream": stream, "bounces": [{"frame_idx": f, "court_ft": [9, 32]} for f in (5, 70)]}
    row = {"frame_idx": 85, "winner_team": None, "fault_type": "REVIEW", "rally_window": (50, 85),
           "serve_landing": {"opening_supported": case != "unsupported"}, "low_signal": False}
    result, = review.predict_rally_calls(t, [row])
    assert result["winner_team"] == ("B" if case in ("active", "coasting") else None)
    dead = case in ("walking", "off_court", "huddle", "away")
    assert resetting(dict(enumerate(stream)), (50, 85), 30) is dead
    assert ((50, 85) in general_rally_windows(t)) is not dead


def test_worker_device_selection(monkeypatch):
    monkeypatch.setattr(detector.torch.cuda, "is_available", lambda: False)
    assert detector.inference_device() == "cpu"
    with pytest.raises(RuntimeError, match="unavailable"):
        detector.inference_device("cuda")
    monkeypatch.setattr(detector.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(detector.torch.cuda, "device_count", lambda: 1)
    assert detector.inference_device() == "cuda:0"
    assert detector.inference_device("cpu") == "cpu"
    with pytest.raises(RuntimeError):
        detector.inference_device("cuda:1")


def test_close_vfr_landing_is_reviewed_at_impact_even_after_an_airborne_exit():
    t = _shank("straight")
    for f, row in enumerate(t["telemetry_stream"]):
        row["ball"]["court_ft"][1] = 29 - f * 2
    bounce = {"frame_idx": 15, "court_ft": [10, 0.17], "pixel": [100, 1.7],
              "timestamp_s": .59, "sub_frame_offset": -.25}
    t["bounces"] = [bounce]
    _, (row,) = basic_doubles_decisions(t)
    assert row["frame_idx"] == 15
    assert row["close_landing"] == bounce
    assert review.predict_rally_calls(t, [row])[0]["winner_team"] is None
    assert review._fallback_rally_prediction(t, (0, 19), dict(enumerate(t["telemetry_stream"])), 25) is None


def test_vfr_3d_chord_uses_elapsed_time_during_occlusion():
    cal = CourtCalibrator(CORNERS)
    frames = [{"frame_idx": i, "timestamp_s": t, "players": [],
               "ball": None if i == 4 else {"pixel": [40 + 200*t, 200], "track_id": 1}}
              for i, t in enumerate([0, .033, .067, .10, .125, .20, .235, .27, .3])]
    output, _ = Ball3DReconstructor().reconstruct_stream(frames, [], cal)
    assert output[4]["ball"]["pixel"] == pytest.approx([65, 200])


@pytest.mark.parametrize("fps", [23, 30, 60])
@pytest.mark.parametrize("scale", [.5, 1, 2])
@pytest.mark.parametrize("missing", [False, True])
def test_same_ground_contact_across_cadences_resolutions_and_dropped_frames(fps, scale, missing):
    corners = [(400, 150), (840, 150), (1050, 600), (190, 600)]
    cal = CourtCalibrator([(scale*x, scale*y) for x, y in corners])
    cx, cy = cal.court_to_pixel(13, 41)
    stream = []
    for i in range(-5, 6):
        dt = (i + (0.08 if i % 2 else 0) - 0.3) / fps
        x = cx + scale * (230 if dt < 0 else 160) * dt
        y = cy + scale * (740 if dt < 0 else -380) * dt
        ball = None if missing and i == 0 else {"pixel": [x, y], "track_id": 9}
        stream.append({"frame_idx": i+5, "timestamp_s": 1+dt, "ball": ball})
    # The nominal container cadence may disagree with actual presentation times.
    result = SavitzkyGolayBounceAnalyzer().analyze_stream(stream, cal, 30)
    event, = result["bounces"]
    assert event["timestamp_s"] == pytest.approx(1.0, abs=.0001)
    assert event["court_ft"] == pytest.approx([13, 41], abs=.01)
    assert stream[event["frame_idx"]]["ball"] is not None


@pytest.mark.parametrize("mirror", [True, False])
def test_shank_attribution_consistent_with_fallback_and_different_court_ends(mirror):
    t = _shank("shank")
    if mirror:
        for row in t["telemetry_stream"]:
            for item in (row["ball"], *row["players"]):
                item["court_ft"][1] = 44 - item["court_ft"][1]
        t["bounces"][0].update(court_ft=[10, 46], pixel=[100, 460])
    _, (row,) = basic_doubles_decisions(t)
    fallback = review._fallback_rally_prediction(t, (0, 19), dict(enumerate(t["telemetry_stream"])), 25)
    assert row["winner_team"] == fallback["winner_team"] == ("B" if mirror else "A")


@pytest.mark.parametrize("case", ["track_change", "long_gap", "straight", "duplicate"])
def test_discontinuous_or_straight_flight_never_yields_subframe_turn(case):
    stream = []
    for i in range(11):
        px = [70 + i*2, 250 - abs(i-5) * 20 if case in ("track_change", "long_gap") else 100 + i*15]
        if case == "duplicate" and i == 6:
            px = stream[-1]["ball"]["pixel"]
        t = i/30 + (0.8 if case == "long_gap" and i > 5 else 0)
        stream.append({"frame_idx": i, "timestamp_s": t, "ball": {"pixel": px,
                       "track_id": 2 if case == "track_change" and i > 5 else 1}})
    assert not SavitzkyGolayBounceAnalyzer().analyze_stream(stream, CourtCalibrator(CORNERS))["bounces"]
