"""Step 5 regression cases. These do not establish real-match accuracy."""

import pytest

from pbbase.rules.double_bounce import detect_double_bounce
from pbbase.rules.general_scoring import report_score_decisions
from pbbase.rules.verified_faults import (
    NVZ_FAULT, apply_verified_rules, classify_service_landing, project_feet,
)
from pbbase.tracking.pose_state import extract_pose_cues


@pytest.mark.parametrize("receiver,box,x,y,expected", [
    ("A", "RIGHT", 15, 34, "legal"),
    ("A", "LEFT", 5, 34, "legal"),
    ("B", "RIGHT", 5, 8, "legal"),
    ("B", "LEFT", 15, 8, "legal"),
    ("A", "LEFT", 14, 36, "legal"),
    ("B", "LEFT", 5, 9, "legal"),
    ("A", "RIGHT", 14, 27, "fault"),
    ("B", "LEFT", 14, 17, "fault"),
    ("B", "RIGHT", 5, -0.5, "review"),
    ("B", "RIGHT", 5, -0.51, "fault"),
    ("A", "RIGHT", 20.51, 42, "fault"),
])
def test_service_geometry(receiver, box, x, y, expected):
    check = classify_service_landing(receiver, box, {"court_xy_ft": [x, y], "uncertainty_ft": 0.1})
    assert check["status"] == expected


@pytest.mark.parametrize("xy,inside", [([0, 8], True), ([10, 8], True), ([3, 0], True), ([4, 15], False)])
def test_painted_lines_have_different_legal_meanings(xy, inside):
    check = classify_service_landing("B", "RIGHT", {"court_xy_ft": xy, "uncertainty_ft": 0.3})
    assert check["inside_box"] is inside
    assert check["status"] == ("legal" if xy == [10, 8] else "review")


def _frames():
    # A serves to B, who returns to A. The third shot reaches B at the kitchen.
    frames = {}
    for f in range(31):
        if f <= 10:
            xy = [15 - f, 44 - 3.6 * f]
        elif f <= 20:
            xy = [5, 8 + (f - 10) * 2.6]
        else:
            xy = [5, 34 - (f - 20) * 1.9]
        frames[f] = {"frame_idx": f, "timestamp_s": f / 20,
                     "players": [{"id": 1, "court_ft": [15, 44] if f < 10 else [5, 34]},
                                 {"id": 2, "court_ft": [5, 8] if f <= 10 else [5, 16]}],
                     "ball": {"court_ft": xy, "pixel": [200 + f, 100 + f], "height_ft": 2, "track_id": 1}}
    return frames


def _hit(f, team):
    return {"frame_idx": f, "kind": "paddle_hit", "team": team, "player_id": 1 if team == "A" else 2}


def _ground(f):
    return {"frame_idx": f, "court_ft": [5, 12 if f == 9 else 31], "is_ground_bounce": True}


def _call(frames, hits, ground, *, observed=True, enabled=False, rows=None, fit=None):
    if rows is None:
        rows = [{"frame_idx": 30, "rally_window": (0, 30), "winner_team": None,
                 "fault_type": "REVIEW", "reason": "REVIEW"}]
    return apply_verified_rules({"court": {"calibrated": True}, "bounces": ground},
                                rows, frames, {0: "A"}, {0} if observed else set(), 20,
                                contacts=hits, fit=fit, enable_nvz_faults=enabled)


def test_two_bounces_require_different_sides_in_order():
    frames = _frames()
    hits = [_hit(10, "B"), _hit(20, "A")]
    first, = _call(frames, hits, [])
    assert (first["fault_type"], first["winner_team"], first["frame_idx"]) == ("SERVE_VOLLEY_FAULT", "A", 10)
    second, = _call(frames, hits, [_ground(9)])
    assert (second["fault_type"], second["winner_team"], second["frame_idx"]) == ("RETURN_VOLLEY_FAULT", "B", 20)
    legal, = _call(frames, hits, [_ground(9), _ground(19)])
    assert legal["winner_team"] is None
    assert [c["team"] for c in legal["rule_checks"]] == ["B", "A"]
    assert _call(frames, hits[1:], [_ground(9)])[0]["winner_team"] is None
    assert _call(frames, hits, [], observed=False)[0]["winner_team"] is None


@pytest.mark.parametrize("problem", ["gap", "switch", "cut", "shoe", "low", "coasting"])
def test_no_volley_on_unreliable_flight(problem):
    frames = _frames()
    if problem == "gap":
        for i in range(3, 7):
            frames[i]["ball"]["interpolated"] = True
    if problem == "switch":
        frames[7]["ball"]["track_id"] = 2
    if problem == "cut":
        frames[6]["camera_cut"] = True
    if problem == "shoe":
        frames[10]["ball"]["height_ft"] = 0.5
    if problem == "low":
        frames[9]["ball"]["height_ft"] = 0.12
    if problem == "coasting":
        frames[10]["players"][1]["is_coasting"] = True
    assert _call(frames, [_hit(10, "B")], [])[0]["winner_team"] is None


def test_kitchen_contact_only_at_verified_volley_and_only_for_hitter():
    frames = _frames()
    ground = [_ground(9), _ground(19)]
    hits = [_hit(10, "B"), _hit(20, "A"), _hit(30, "B")]
    actor = frames[30]["players"][1]
    actor.update(toes_ft=[[5, 15]], pose_frame_idx=30)
    review, = _call(frames, hits, ground)
    assert review["winner_team"] is None
    assert report_score_decisions([review])[0]["rule_checks"][-1]["status"] == "candidate"
    fault, = _call(frames, hits, ground, enabled=True)
    assert (fault["fault_type"], fault["winner_team"]) == (NVZ_FAULT, "A")
    bounced = ground + [{"frame_idx": 29, "court_ft": [5, 16]}]
    assert _call(frames, hits, bounced, enabled=True)[0]["winner_team"] is None
    actor["pose_frame_idx"] = 27
    assert _call(frames, hits, ground, enabled=True)[0]["winner_team"] is None
    actor.update(toes_ft=[[5, 14.95]], pose_frame_idx=30)
    frames[30]["players"].append({"id": 3, "court_ft": [6, 16], "ankles_ft": [[6, 16]]})
    assert _call(frames, hits, ground, enabled=True)[0]["winner_team"] is None


def test_3d_fault_replaces_linked_ending_once_and_respects_uncertainty():
    rows = [{"frame_idx": 9, "rally_window": (0, 30), "winner_team": None, "fault_type": "REVIEW"},
            {"frame_idx": 30, "rally_window": (0, 30), "winner_team": "A", "fault_type": "NET_FAULT",
             "same_rally_review_frame": 9, "net_drop_frame": 30}]

    def classify(x, sigma, t=0.45):
        def fit(f):
            return {"available": True, "frame_idx": f, "is_ground_contact_supported": True,
                    "landing_3d": {"court_xy_ft": [x, 10], "uncertainty_ft": sigma, "t_land": t,
                                   "vz_land_ft_s": -8.0}}
        result, = _call(_frames(), [], [_ground(9)], fit=fit, rows=rows)
        return result

    fault = classify(22, 0.3)
    assert (fault["frame_idx"], fault["winner_team"], fault["fault_type"]) == (9, "B", "SERVE_FAULT")
    assert "net_drop_frame" not in fault
    assert classify(22, 1.0)["rule_review_required"]
    assert classify(22, 0.3, t=1.2)["rule_review_required"]
    legal = classify(12, 0.3)
    assert legal["fault_type"] == "NET_FAULT" and "same_rally_review_frame" not in legal


def test_project_fresh_feet_and_extract_knees():
    class Mapping:
        result = type("Result", (), {"calibrated": True})()

        @staticmethod
        def pixel_to_court_ft(x, y):
            return x / 10, y / 10

    keypoints = [[0, 0, 0] for _ in range(17)]
    keypoints[13] = [50, 115, 0.8]
    keypoints[15] = [50, 150, 0.9]
    player = extract_pose_cues(keypoints, side="B", box=[20, 10, 100, 170])
    assert player["knees_px"] == [[50, 115]]
    player["pose_frame_idx"] = 9
    project_feet([player], Mapping(), 10)
    assert "ankles_ft" not in player
    project_feet([player], Mapping(), 9)
    assert player["ankles_ft"] == [[5, 15]]


def test_passive_hop_vetoes_reach_hits_and_nonphysical_heights():
    frames = {}
    for f in range(21):
        t = (f - 10) / 20
        point = [6, 14 - (f - 10) * (1.4 if f < 10 else 0.4)]
        z = 16.087 * t * (0.5 - t) if f >= 10 else 2
        frames[f] = {"frame_idx": f, "timestamp_s": f / 20,
                     "players": [{"id": 2, "court_ft": [6, 10], "box": [50, 0, 150, 100]}],
                     "ball": {"court_ft": point, "pixel": [100, 100 - z * 20], "height_ft": z, "track_id": 7}}
    frames[20]["players"][0].update(ankles_px=[[100, 100], [155, 98]], knees_px=[[108, 85]],
                                    wrists_px=[[110, 55], [132, 52]])
    track = [(f, r["ball"]["court_ft"]) for f, r in frames.items()]
    bounces = [{"frame_idx": f, "court_ft": track[f][1]} for f in (10, 20)]

    def decide(hits=()):
        return detect_double_bounce(track, bounces, frames, {"calibrated": True}, None, 20, hits=hits)

    frame, winner, evidence = decide()
    assert (frame, winner) == (20, "A")
    assert evidence["double_bounce_evidence"]["failed_lunge"]
    assert evidence["double_bounce_evidence"]["gravity_supported"]
    assert decide([_hit(20, "B")]) is None
    frames[20]["players"][0]["wrists_px"] = [[101, 99]]
    assert decide() is None
    frames[20]["players"][0]["wrists_px"] = [[110, 55], [132, 52]]
    frames[15]["ball"]["height_ft"] = 6
    assert decide() is None


def test_baseline_return_cannot_trigger_unobserved_service_box_fault():
    def fit(frame):
        return {"available": True, "frame_idx": frame, "is_ground_contact_supported": True,
                "landing_3d": {"court_xy_ft": [15, 18], "uncertainty_ft": 0.3,
                               "t_land": 0.45, "vz_land_ft_s": -8.0}}

    result, = _call(_frames(), [], [_ground(9)], observed=False, fit=fit)
    assert result["frame_idx"] == 30 and result["winner_team"] is None
    assert not result.get("rule_checks")
    observed, = _call(_frames(), [], [_ground(9)], observed=True, fit=fit)
    assert observed["fault_type"] == "SERVE_FAULT"
