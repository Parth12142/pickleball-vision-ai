from types import SimpleNamespace

import pytest

from pbbase.pipeline import _baseline_ball_candidates
from pbbase.rules import rally_boundaries as boundaries
from pbbase.rules.basic_scoring import _end_rally_windows
from pbbase.rules.general_scoring import general_rally_windows
from pbbase.tracking.player_tracker import CanonicalPlayerTracker


def player(pid, depth):
    return {"id": pid, "box": [70, 100, 130, 200], "court_ft": [10, depth]}


def test_doubles_reserves_receiver_slot_and_rejects_cropped_spectator():
    # The far kitchen player's feet are below the image midpoint.
    depths = {50: 42, 150: 35, 250: 34, 350: 15, 450: -8.15, 550: 47, 650: -12}
    court = SimpleNamespace(result=SimpleNamespace(calibrated=True, corners_px=[]),
                            pixel_to_court_ft=lambda x, y: (10, depths[round(x)]))

    def detection(x, y, height=120, conf=0.85):
        return {"box": [x - 20, y - height, x + 20, y], "conf": conf, "foot_px": [x, y]}

    tracker = CanonicalPlayerTracker()
    people = [detection(550, 500, 45, 0.99), detection(50, 450), detection(150, 415),
              detection(250, 400), detection(350, 280), detection(650, 140)]
    slots = tracker.update(people + [detection(450, 150, conf=0.35)], (500, 800), 0, court)
    assert [(p["id"], p["foot_px"][0]) for p in slots] == [(1, 50), (2, 150), (3, 350)]
    slots = tracker.update(people + [detection(450, 150)], (500, 800), 0.1, court)
    assert [(p["id"], p["side"]) for p in slots] == [(1, "near"), (2, "near"), (3, "far"), (4, "far")]
    assert slots[-1]["foot_px"][0] == 450


def test_store_distinct_baseline_peaks_only():
    raw = [{"center_px": [x, 140], "conf": c} for x, c in
           [(200, 0.9), (100, 0.3), (101, 0.7), (82, 0.5), (116, 0.1), (105, 0.2)]]
    assert _baseline_ball_candidates(raw, [player(1, 42)]) == [(101, 140, 0.7), (82, 140, 0.5), (105, 140, 0.2)]
    assert not _baseline_ball_candidates(raw, [player(1, 22), dict(player(2, 44), is_coasting=True)])


@pytest.mark.parametrize("case", ["gap", "lob", "long_lob", "ordinary", "missing_time"])
def test_real_time_gaps_and_short_lob_occlusion(case):
    court = {"calibrated": True, "corners_px": [(100, 80), (300, 80), (400, 400), (0, 400)]}
    frames = {0: {"timestamp_s": 0, "ball": {"pixel": [160, 60]}},
              25: {"timestamp_s": 1.25, "ball": {"pixel": [170, 80]}}}
    if case == "gap":
        frames[25]["ball"]["pixel"][1] = 130
    if case == "long_lob":
        frames[25]["timestamp_s"] = 1.7
    if case == "ordinary":
        frames[25]["timestamp_s"] = 1
    if case == "missing_time":
        del frames[25]["timestamp_s"]
    assert boundaries.separate_tracks(0, 25, frames, 30, court) == (case in {"gap", "long_lob"})


@pytest.mark.parametrize("case", ["practice", "ordinary_court", "opponent", "to_net", "sparse"])
def test_bad_projection_alone_cannot_cancel_a_rally(case):
    court = {"calibrated": True, "corners_px": [(100, 80), (135, 80), (400, 400), (0, 400)]}
    frames = [{"frame_idx": f, "players": [player(1, 44), player(2, 45)],
               "ball": {"pixel": [100 + f, 300], "court_ft": [8, 43 - f / 5]}} for f in range(41)]
    if case == "ordinary_court":
        court["corners_px"][1] = (300, 80)
    if case == "opponent":
        frames[18]["players"].append(player(3, 6))
    if case == "to_net":
        frames[-1]["ball"]["court_ft"][1] = 28
    if case == "sparse":
        for row in frames[:20]:
            row["players"] = []
    telem = {"telemetry_stream": frames, "court": court, "fps": 30, "bounces": [{"frame_idx": 24}]}
    assert general_rally_windows(telem) == ([] if case == "practice" else [(0, 40)])


def test_stationary_held_ball_requires_same_visible_holder():
    group = [(f, (10, 43 - f / 2)) for f in range(10)]
    frames = {f: {"ball": {"pixel": [92, 135]}, "players": [player(1, 44)]} for f, _ in group}
    assert boundaries.held_setup(group, frames, 30)
    frames[5]["players"][0]["id"] = 2
    assert not boundaries.held_setup(group, frames, 30)
    frames[5]["players"][0]["id"] = 1
    frames[5]["ball"]["pixel"][0] += 12
    assert not boundaries.held_setup(group, frames, 30)


@pytest.mark.parametrize("case", ["near", "far", "no_receiver", "mixed_id", "ambiguous", "stationary",
                                   "weak", "no_crossing", "gap", "previous_rally"])
def test_toss_requires_a_single_server_receiver_and_continuous_flight(case):
    near = case != "far"
    frames = {f: {"players": [player(1, 44 if near else 0), player(3, 0 if near else 44)]}
              for f in range(55)}
    for f in (30, 31, 32):
        y = 135 if case == "stationary" else 130 + 5 * (f - 30)
        frames[f]["baseline_ball_candidates"] = [(112, y, 0.1 if case == "weak" else 0.6)]
    if case == "no_receiver":
        frames[31]["players"][1]["is_coasting"] = True
    if case == "mixed_id":
        frames[30]["players"][0]["id"] = 2
    if case == "ambiguous":
        frames[32]["baseline_ball_candidates"].append((135, 142, 0.3))
    if case == "gap":
        del frames[35]
    direction = -1 if near else 1
    group = [(f, (11, (30 if case == "no_crossing" else 22) + direction * (f - 40) * 2))
             for f in range(40, 45)]
    for f, point in group:
        frames[f]["ball"] = {"pixel": [125, 75 if near else 175], "court_ft": point}
    previous = 30 if case == "previous_rally" else -1
    start = boundaries.release_before_flight(group, frames, 30, previous)
    assert start == (32 if case in {"near", "far"} else None)


@pytest.mark.parametrize("case", ["failed_return", "winner", "hypothesis", "linked", "over_net",
                                   "gap", "growing_arc", "no_player", "two_bounces"])
def test_only_visibly_dead_tail_of_unresolved_return_is_trimmed(monkeypatch, case):
    projection = ([(0, 100), (300, 100)], [(0, 50), (300, 50)])
    monkeypatch.setattr(boundaries, "net_projection", lambda _: projection)
    heights = [(12, 145), (21, 44 if case == "over_net" else 77), (30, 142),
               (37, 115), (45, 148), (50, 107 if case == "growing_arc" else 136), (55, 150), (60, 147)]
    frames = {}
    for (a, u), (b, v) in zip(heights, heights[1:]):
        for f in range(a, b + 1):
            frames[f] = {"players": [] if case == "no_player" else [player(1, 32)],
                         "ball": {"pixel": [100, u + (v - u) * (f - a) / (b - a)]}}
    if case == "gap":
        for f in range(34, 40):
            frames[f]["ball"]["interpolated"] = True
    row = {"frame_idx": 60, "rally_window": (12, 60), "winner_team": "A" if case == "winner" else None}
    if case == "hypothesis":
        row["hypotheses"] = [{"winner_team": "B"}]
    if case == "linked":
        row["same_rally_review_frame"] = 15
    bounces = [30, 45] if case == "two_bounces" else [30, 45, 55]
    boundaries.trim_dead_bounces([row], {"bounces": [{"frame_idx": f} for f in bounces]}, frames, 30)
    assert row["rally_window"] == (12, 30 if case == "failed_return" else 60)
    assert row["frame_idx"] == row["rally_window"][1]
    if case == "failed_return":
        assert row["tracking_window"] == (12, 60)
        assert row["winner_team"] is None


@pytest.mark.parametrize("next_start", [15, 16, 17])
def test_post_rebound_extends_only_playback_and_never_into_next_rally(next_start):
    call = {"frame_idx": 8, "rally_window": (0, 8), "net_mesh_contact": True,
            "fault_type": "NET_FAULT", "winner_team": "A", "net_drop_frame": 16}
    _end_rally_windows([call, {"frame_idx": 40, "rally_window": (next_start, 40), "winner_team": None}])
    assert call["rally_window"] == (0, 16 if next_start > 16 else 8)
    assert call["frame_idx"] == 8
    assert call["winner_team"] == "A"


def test_supported_ending_shortens_both_cards_without_resolving_the_opening():
    from pbbase.rules.general_scoring import PENDING_SERVE_REASON, inferred_timeline_events

    pending = {"frame_idx": 14, "rally_window": (3, 110), "fault_type": "REVIEW",
               "winner_team": None, "reason": PENDING_SERVE_REASON}
    provisional = {"frame_idx": 85, "rally_window": (3, 110), "fault_type": "NET_FAULT",
                   "winner_team": "A", "reason": "NET_FAULT", "same_rally_review_frame": 14}
    before = inferred_timeline_events([pending, provisional])
    result = _end_rally_windows([pending, provisional])
    assert inferred_timeline_events(result) == before
    assert all(d["tracking_window"] == (3, 110) and d["rally_window"] == (3, 85) for d in result)


@pytest.mark.parametrize("later_evidence", ["background", "return", "new_hit", "same_track", "camera_cut"])
def test_review_trims_a_detached_background_track_after_baseline_exit(later_evidence):
    frames = {f: dict(frame_idx=f) for f in range(71)}
    for f in range(30, 41):
        frames[f]["ball"] = dict(pixel=[120, 140+2*f], court_ft=[10, 34+1.2*(f-30)],
                                 height_ft=0.5, track_id=1)
    for f in range(64, 71):
        y = 2 if later_evidence == "return" else -2
        frames[f]["ball"] = dict(pixel=[170, 90], court_ft=[10, y], height_ft=0.5,
                                 track_id=1 if later_evidence == "same_track" else 2)
    if later_evidence == "camera_cut":
        frames[58]["camera_cut"] = True
    contacts = ([dict(frame_idx=64, kind="paddle_hit", team="B", verified=True)]
                if later_evidence == "new_hit" else [])
    telem = dict(court=dict(calibrated=True), telemetry_stream=list(frames.values()),
                 contact_timeline=contacts, bounces=[dict(frame_idx=30, court_ft=[10, 34])])
    row = dict(frame_idx=70, rally_window=(0, 70), winner_team=None, fault_type="REVIEW")
    boundaries.refine_unresolved_windows([row], telem, frames, 30)
    assert row["rally_window"] == ((0, 40) if later_evidence == "background" else (0, 70))
    assert row["winner_team"] is None


@pytest.mark.parametrize("case", ["near", "far", "unseen", "held", "reversal", "missing", "slow", "jump"])
def test_visible_return_survives_depth_jump_and_track_change(case):
    from pbbase.rules.rally_restart import _incoming_image_flight

    near = case != "far"
    frames = {}
    track = []
    for f in range(20):
        y = 115 + 10 * f if near else 305 - 10 * f
        if case == "held":
            y = 120
        if case == "reversal" and f == 12:
            y -= 25
        if case == "jump" and f >= 10:
            y += 80
        ball = {"pixel": (110, y), "track_id": 2 if f < 5 else 3}
        if case == "missing" and 4 <= f <= 10:
            ball["interpolated"] = True
        frames[f] = {"ball": ball, "players": [], "timestamp_s": f / (12 if case == "slow" else 30)}
        track.append((f, (10, 2 if (f < 5) == near else 44)))
    if case != "unseen":
        frames[1]["players"] = [dict(player(1, 2 if near else 44), box=(80, 100, 125, 310))]
    frames[28] = {"players": [dict(player(2, 44 if near else 2), box=(80, 100, 150, 310))],
                  "ball": {"pixel": (110, 200)}, "timestamp_s": frames[19]["timestamp_s"] + 0.3}
    detected = _incoming_image_flight(track, 19, 28, "A" if near else "B", frames, 30)
    assert detected == (case in {"near", "far"})


@pytest.mark.parametrize("case", ["serve", "short", "camera_cut", "sideways", "different_server"])
def test_baseline_dribble_before_serve_with_initial_depth_on_wrong_side(case):
    from pbbase.rules.general_scoring import _before_opening_serve

    frames = {}
    group = [(f, [6, 4 + 2 * f]) for f in range(7)]
    for f, point in group:
        frames[f] = {"ball": {"pixel": [100, 145 - abs(4 - f) * 5], "court_ft": point},
                     "players": [player(2, 0)]}
    following = [(f, [6, 25 + (f - 36)]) for f in range(36, 40 if case == "short" else 50)]
    for f, point in following:
        frames[f] = {"ball": {"pixel": [100, 130 if case == "sideways" else 130 + 10 * (f - 36)],
                              "court_ft": point, "track_id": 2 if case == "camera_cut" and f > 40 else 1},
                     "players": [player(3 if case == "different_server" else 2, 0)]}
    assert _before_opening_serve(group, following, frames, 30) == (case == "serve")


@pytest.mark.parametrize("case", ["net", "no_rebound", "lost", "nonstrike", "off_center", "joined", "rolling", "deep"])
def test_net_fault_landing_requires_visible_drop_to_base_and_rebound(case):
    projection = ([(0, 100), (300, 100)], [(0, 50), (300, 50)])
    heights = [60, 63, 70, 81, 94, 101, 98, 94, 91]
    if case == "no_rebound":
        heights[-3:] = [101, 102, 103]
    if case == "nonstrike":
        heights = [y - 16 for y in heights]
    if case == "rolling":
        heights.extend([96, 102, 110, 115, 112])
    if case == "deep":
        heights[5:] = [116, 112, 109, 105]
    frames = {f: {"ball": {"pixel": (100, y), "track_id": 1}} for f, y in enumerate(heights)}
    if case == "lost":
        for f in range(2, 6):
            frames[f]["ball"]["interpolated"] = True
    if case == "off_center":
        frames[6]["ball"]["pixel"] = (172, 98)
    if case == "joined":
        frames[6]["ball"]["track_id"] = 2
    expected = 5 if case in {"net", "rolling"} else None
    assert boundaries.visible_net_landing(0, len(frames) - 1, frames, projection, 30) == expected


@pytest.mark.parametrize("opposing", [True, False])
def test_pending_net_call_can_share_observed_landing_without_moving_its_review_marker(opposing):
    drop = {"rally_window": (5, 70), "frame_idx": 42, "winner_team": "A",
            "fault_type": "NET_FAULT", "net_drop_frame": 55}
    review = {"rally_window": (5, 70), "frame_idx": 70, "winner_team": None, "fault_type": "REVIEW",
              "hypotheses": [{"winner_team": "B" if opposing else "A", "reason": "NET_FAULT"}]}
    _end_rally_windows([review], [drop])
    assert review["winner_team"] is None and review["frame_idx"] == 70
    assert review["rally_window"] == (5, 70 if opposing else 55)
    _end_rally_windows([drop])
    assert drop["frame_idx"] == 42 and drop["rally_window"] == (5, 55)


@pytest.mark.parametrize("side", ["A", "B"])
@pytest.mark.parametrize("advancing", [True, False])
def test_a_player_running_in_during_setup_is_not_serving(side, advancing):
    from pbbase.rules.basic_scoring import _connected
    from pbbase.rules.rally_restart import serve_restarts

    baseline, direction = (44, -1) if side == "A" else (0, 1)
    frames, track = {}, []
    for f in range(30):
        depth = baseline + direction * (2 + max(0, f - 12) * 2)
        point = (10, depth)
        track.append((f, point))
        feet = baseline + direction * (min(f, 12) * 0.3 if advancing else 0)
        frames[f] = {"players": [player(2, feet)], "timestamp_s": f / 30,
                     "ball": {"pixel": (100, 145), "court_ft": point, "track_id": 1}}
    found = list(serve_restarts(track, frames, 30, connected=_connected))
    assert found == ([] if advancing else [(0, 12, side, True)])
