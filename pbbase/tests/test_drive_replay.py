"""Controlled passing drives, plus an optional local recording regression."""

from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from frontend import clip_score_review as lab
from pbbase.court.homography import CourtCalibrator
from pbbase.rules import drive_replay as drive
from pbbase.rules.general_scoring import rally_contact_timelines
from pbbase.tracking.physics_3d import BALL_RADIUS_FT, check_drive_rebound, integrate_3d_trajectory


def _hop(fps, *, launch_height=BALL_RADIUS_FT, scale=1):
    corners = (np.array([[430, 175], [850, 175], [1085, 620], [195, 620]])*scale).tolist()
    cal = CourtCalibrator(corners, image_size=(int(1280*scale), int(720*scale)))
    times = np.arange(round(.60*fps)+1)/fps
    start = np.array([10, 8, launch_height])
    end = np.array([8, -7, BALL_RADIUS_FT])
    velocity = (end-start)/times[-1]
    for _ in range(8):
        path, _ = integrate_3d_trajectory((*start, *velocity), times)
        velocity += (end-path[-1])/times[-1]
    return cal, [(t, cal.court_3d_to_pixel(*xyz)) for t, xyz in zip(times, path)]


@pytest.mark.parametrize("fps,scale", [(24, .75), (30, 1), (60, 1.5)])
def test_drive_physics_uses_held_out_pixels_and_rejects_a_paddle_launch(fps, scale):
    cal, samples = _hop(fps, scale=scale)
    fit = check_drive_rebound(cal, samples, 8*scale)
    assert fit and fit["held_out_samples"] == len(samples)-2
    assert fit["ground_rmse_px"] < fit["elevated_rmse_px"]
    _, raised = _hop(fps, scale=scale, launch_height=2.5)
    assert check_drive_rebound(cal, raised, 8*scale) is None
    assert check_drive_rebound(cal, samples[:3]+samples[-4:], 8*scale) is None
    repeated = samples[:4]+[samples[3]]+samples[4:]
    assert check_drive_rebound(cal, repeated, 8*scale) is None
    chord = [(t, np.array(samples[0][1]) + t/samples[-1][0] *
              (np.array(samples[-1][1])-samples[0][1])) for t, _ in samples]
    assert check_drive_rebound(cal, chord, 8*scale) is None


def _drive(monkeypatch):
    # A near-side drive, two far-side turns and a visible second rebound.
    # The source crop misses a few blurred frames just past the first turn.
    cal, samples = _hop(30)
    first = 35
    second = first+len(samples)-1
    hit = 20
    end = second+4
    x, y = samples[0][1]
    pixels = {f: (x+(first-f)*9, y+1.5*(first-f)**2-3*(first-f)) for f in range(hit, first)}
    pixels.update({first+i: tuple(pt) for i, (_, pt) in enumerate(samples)})
    u, v = pixels[second]
    pixels.update({second+i: (u-i*1.5, v-10*i) for i in range(1, 5)})
    frames = {}
    for k in range(end+1):
        players = [dict(id=1, court_ft=[8, 43], box=[540, 300, 830, 650]),
                   dict(id=2, court_ft=[15, 42], box=[885, 250, 970, 600])]
        for pid, lateral, wrist in [(3, 5, 475), (4, 15, 795)]:
            players.append(dict(id=pid, court_ft=[lateral, 15], pose_frame_idx=k,
                                box=[wrist-35, 120, wrist+35, 270], wrists_px=[[wrist, 210]]))
        ball = dict(pixel=pixels[k], track_id=4) if k in pixels else None
        frames[k] = dict(frame_idx=k, timestamp_s=k/30, players=players, ball=ball)
    measured = {k: pt for k, pt in pixels.items() if not first < k <= first+3}
    monkeypatch.setattr(drive, "_replay", lambda *a: (measured, {k: k/30 for k in frames}, 8,
                                                       dict(verified_edges=[0, 1, 2, 3])))
    monkeypatch.setattr(drive, "calibrator_from_telemetry", lambda t: cal)
    monkeypatch.setattr(drive, "net_projection", lambda t: (((300, 325), (975, 325)), ((300, 250), (975, 250))))
    row = dict(rally_window=(0, end), frame_idx=end, fault_type="REVIEW", winner_team=None)
    telemetry = dict(court=dict(calibrated=True, corners_px=[[430, 175], [850, 175], [1085, 620], [195, 620]]),
                     bounces=[dict(frame_idx=10, court_ft=[12, 35])])
    hits = [dict(frame_idx=hit, kind="paddle_hit", team="A", player_id=1, timestamp_s=hit/30,
                 track_id=4, upward_reversal=True)]
    return row, frames, telemetry, hits, measured, first, second


@pytest.mark.parametrize("case", ["winner", "missing_first", "missing_second", "wrist", "new_contact",
                                  "receiver_lost", "cut", "id_switch", "reviewed", "other_call", "rule_dispute",
                                  "line_dispute", "opening_unclear", "interpolated", "no_second_rise"])
def test_drive_needs_two_independent_contacts_and_no_later_play(monkeypatch, case):
    row, frames, data, hits, measured, first, second = _drive(monkeypatch)
    if case == "missing_first":
        del measured[first]
    elif case == "missing_second":
        del measured[second]
    elif case == "wrist":
        frames[first]["players"][2]["wrists_px"] = [measured[first]]
    elif case == "new_contact":
        hits.append(dict(frame_idx=first+1, team="B", kind="paddle_hit"))
    elif case == "receiver_lost":
        frames[first]["players"][3]["is_coasting"] = True
    elif case == "cut":
        frames[first-1]["camera_cut"] = True
    elif case == "id_switch":
        frames[first+1]["ball"]["track_id"] = 9
    elif case == "reviewed":
        row["source"] = "reviewed"
    elif case == "other_call":
        row.update(winner_team="B", fault_type="NET_FAULT")
    elif case == "rule_dispute":
        row["rule_review_required"] = True
    elif case == "line_dispute":
        row["close_landing"] = dict(frame_idx=first)
    elif case == "opening_unclear":
        row["serve_landing"] = dict(status="unknown", opening_supported=False)
    elif case == "interpolated":
        frames[first]["ball"]["interpolated"] = True
    elif case == "no_second_rise":
        for k in range(second+1, second+5):
            del measured[k]
    original = deepcopy((data, frames, row))
    result = drive.replay_passing_drive(row, frames, data, hits, 30, "synthetic")
    assert original == (data, frames, row)
    if case == "winner":
        assert result and result["winner_team"] == "A" and result["fault_type"] == "UNRETURNED_WINNER"
        assert (result["first_landing_frame"], result["frame_idx"]) == (first, second)
    else:
        assert result is None


def test_verified_replay_markers_only_affect_the_matching_display_and_timeline():
    proof = dict(kind="passing_drive", serve_launch_frame=5,
                 landings=[dict(frame_idx=i, kind="ground_bounce") for i in (45, 60)])
    row = dict(frame_idx=60, serve_frame=5, serve_team="A", winner_team="A", reason="UNRETURNED_WINNER",
               fault_type="UNRETURNED_WINNER", rally_window=(5, 60), contact_replay=proof)
    bounces = [dict(frame_idx=i, kind="ground_bounce") for i in (5, 18, 33)]
    data = dict(fps=30, telemetry_stream=[dict(frame_idx=k) for k in range(65)],
                bounces=bounces, contact_timeline=bounces)
    saved = dict(events=[dict(row)], suggested_outcomes=[row])
    assert [b["frame_idx"] for b in lab.with_replayed_bounces(data, saved)["bounces"]] == [18, 33, 45, 60]
    assert [b["frame_idx"] for b in data["bounces"]] == [5, 18, 33]
    events = rally_contact_timelines(data, [row])[0]["events"]
    assert [e["kind"] for e in events] == ["serve"] + ["ground_bounce"]*4 + ["unreturned_winner"]
    saved["events"][0].update(winner_team="B", reason="OUT_OF_BOUNDS")
    assert lab.with_replayed_bounces(data, saved) is data


def test_local_passing_drive_with_no_saved_feedback():
    """User-confirmed winner. Frame markers were checked separately against the source."""
    from pbbase.feedback_store import ReviewFeedback
    from pbbase.rules.general_scoring import inferred_timeline_events
    from pbbase.rules.multipass_analyzer import MultiPassRallyAnalyzer

    root = Path(__file__).resolve().parents[2]
    source = root / "clips" / "upload_ec0741be44324e5d45c362b6.mp4"
    trace = root / "output-JSON" / f"{source.stem}_base_telemetry.json"
    if not source.is_file() or not trace.is_file():
        pytest.skip("Optional local passing-drive recording unavailable")
    data = json.loads(trace.read_bytes())
    state = dict(starting_score=[0, 0], starting_serving_team="A", starting_server_number=2, score_format="doubles")
    for auto in (True, False):
        result = MultiPassRallyAnalyzer().analyze(
            data, video_path=str(source), automatic_doubles=auto, starting_state_known=not auto,
            review_feedback=ReviewFeedback([], {}, {}, 0))
        row, = result["decisions"]
        assert (row["winner_team"], row["fault_type"]) == ("A", "UNRETURNED_WINNER")
        assert abs(row["serve_frame"]-44) <= 1
        assert abs(row["first_landing_frame"]-117) <= 1 and abs(row["second_bounce_frame"]-131) <= 1
        _, audit = lab.review_frames(data, state, inferred_timeline_events([row]))
        assert audit[0]["after"] == dict(score=[1, 0], serving_team="A", server_number=2)
