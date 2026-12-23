"""Score a missing last volley from physical evidence without a video or saved feedback."""

from copy import deepcopy

import numpy as np
import pytest

from pbbase.court.homography import CourtCalibrator
from pbbase.rules.general_scoring import inferred_timeline_events, rally_contact_timelines
from pbbase.rules.out_touch import reconcile_out_touches
from pbbase.rules.score_timeline import apply_score_timeline
from pbbase.tracking.physics_3d import integrate_3d_trajectory


def _exchange(near=True, mirror=False, *, deflected=False):
    corners = [(430, 175), (850, 175), (1085, 620), (195, 620)]
    size = (1280, 720)
    cal = CourtCalibrator(corners, image_size=size)
    fps = 30
    receiver, hitter = ("A", "B") if near else ("B", "A")

    def orient(x, y, z):
        return (20-x if mirror else x, y if near else 44-y, z)

    def player(idx, x, y):
        x, y, _ = orient(x, y, 0)
        u, v = cal.court_to_pixel(x, y)
        top = cal.court_3d_to_pixel(x, y, 5.8)[1]
        half = .24 * (v - top)
        return dict(id=idx, box=[u-half, top, u+half, v], court_ft=[x, y])

    players = [player(1, 6, 32), player(2, 3, 11)]
    outbound = [(6 - 3*t, 32 - 21*t, 3.5 + 3*t*(1-t)) for t in np.arange(12)/12]
    launch = (3, 11, 3.5, 15, 36, 17)
    if deflected:
        # A high shank overlaps an opponent in the image but stays on the near half.
        players[1] = player(2, 10, 11)
        outbound = []
        launch = (6, 32, 3.5, 9, 12, 19)
    lob, _ = integrate_3d_trajectory(launch, np.arange(50)/fps)
    end = next(i for i, p in enumerate(lob) if p[2] <= 0)
    fraction = lob[end-1, 2] / (lob[end-1, 2] - lob[end, 2])
    floor = lob[end-1] + fraction * (lob[end] - lob[end-1])
    positions = outbound + list(lob[:end]) + [(*floor[:2], 0)]
    frames = {}
    for f, pos in enumerate(positions):
        pixel = cal.court_3d_to_pixel(*orient(*pos))
        frames[f] = dict(frame_idx=f, timestamp_s=f/fps, players=players,
                         ball=dict(pixel=list(pixel), track_id=5))
    last = len(frames)-1
    hit = dict(kind="paddle_hit", frame_idx=0, player_id=1, team=receiver, timestamp_s=0.,
               track_id=5, pixel=frames[0]["ball"]["pixel"])
    bounce = dict(kind="ground_bounce", frame_idx=last, pixel=frames[last]["ball"]["pixel"],
                  court_ft=orient(*positions[-1])[:2], timestamp_s=(last-1+fraction)/fps)
    data = dict(resolution=size, court=dict(calibrated=True, corners_px=corners),
                fps=fps, bounces=[bounce], telemetry_stream=list(frames.values()), contact_timeline=[hit, bounce])
    row = dict(winner_team=hitter, frame_idx=last, fault_type="OUT_OF_BOUNDS", reason="OUT_OF_BOUNDS",
               rally_window=(0, last), last_touch=hit, confirmed_out_landing=True)
    return data, frames, row


def _resolve(data, frames, row):
    reconcile_out_touches([row], frames, data, data["contact_timeline"], data["fps"])


@pytest.mark.parametrize("near,mirror", [(True, False), (True, True), (False, False), (False, True)])
def test_one_point_and_original_server_after_missed_return(near, mirror):
    data, frames, row = _exchange(near, mirror)
    serving, other = ("A", "B") if near else ("B", "A")
    original = deepcopy(data)
    _resolve(data, frames, row)
    assert row["winner_team"] == serving
    assert row["last_touch"]["inferred_from_flight"] and row["last_touch"]["team"] == other
    assert row["physics_incoming_flight"]["net_crossing"]["clears_net"]
    events = rally_contact_timelines(data, [row])[0]["events"]
    assert [e["kind"] for e in events] == ["paddle_hit", "volley", "ground_bounce", "out_of_bounds"]
    assert data == original
    for number in (1, 2):
        timeline = [dict(frame_idx=f) for f in frames]
        audit = apply_score_timeline(timeline, [0, 0], serving, number, "doubles", inferred_timeline_events([row]))
        assert len(audit) == 1 and audit[0]["after"]["serving_team"] == serving
        assert timeline[-1]["score_call"] == f"1-0-{number}"


@pytest.mark.parametrize("case", ["cut", "gap", "swap", "manual", "reviewed", "coast", "out_of_window",
                                  "later_hit", "other_bounce", "line", "missing_calibration", "deflection"])
def test_weak_or_conflicting_inputs_do_not_replace_the_call(case):
    data, frames, row = _exchange()
    if case == "cut":
        frames[22]["camera_cut"] = True
    elif case == "gap":
        for f in range(16, 23):
            frames[f]["ball"]["interpolated"] = True
    elif case == "swap":
        frames[25]["ball"]["track_id"] += 1
    elif case in ("manual", "reviewed"):
        row["source"] = case
    elif case == "coast":
        frames[12]["players"][1]["is_coasting"] = True
    elif case == "out_of_window":
        row["rally_window"] = (5, row["frame_idx"])
    elif case == "later_hit":
        data["contact_timeline"].insert(1, dict(kind="paddle_hit", frame_idx=30, team="A"))
    elif case == "other_bounce":
        data["bounces"].append(dict(kind="ground_bounce", frame_idx=7, court_ft=[6, 12]))
    elif case == "line":
        data["bounces"][0]["court_ft"] = [10, 44.1]
    elif case == "missing_calibration":
        data["court"]["calibrated"] = False
    elif case == "deflection":
        row["deflected_return"] = True
    original = deepcopy(row)
    _resolve(data, frames, row)
    assert row == original


def test_late_kink_requires_review_even_if_most_of_the_flight_fits():
    from frontend.clip_score_review import predict_rally_calls

    data, frames, row = _exchange()
    frames[31]["ball"]["pixel"][1] += 19
    _resolve(data, frames, row)
    assert row["winner_team"] is None and row["rule_review_required"]
    assert "last_touch" not in row
    prediction, = predict_rally_calls(data, [row])
    assert prediction["winner_team"] is None
    timeline = [dict(frame_idx=f) for f in frames]
    audit = apply_score_timeline(timeline, [0, 0], "A", 2, "doubles", inferred_timeline_events([row]))
    assert audit[0]["state"] == "RALLY_REVIEW"


def test_real_deflection_past_own_baseline_keeps_the_opponents_point():
    data, frames, row = _exchange(deflected=True)
    original = deepcopy(row)
    _resolve(data, frames, row)
    assert row == original


def test_duplicate_and_missing_samples_still_give_one_volley():
    data, frames, row = _exchange()
    frames[21]["ball"] = frames[20]["ball"]
    frames[28]["ball"]["interpolated"] = True
    _resolve(data, frames, row)
    assert row["winner_team"] == "A"
    _resolve(data, frames, row)
    events = rally_contact_timelines(data, [row])[0]["events"]
    assert sum(bool(e.get("inferred_from_flight")) for e in events) == 1
