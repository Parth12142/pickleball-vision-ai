"""Score an in-bounds rebound before a terminal out landing."""


import numpy as np
import pytest

from frontend.clip_score_review import with_replayed_bounces
from pbbase.court.homography import CourtCalibrator
from pbbase.rules import out_rebound
from pbbase.rules.general_scoring import inferred_timeline_events, rally_contact_timelines
from pbbase.rules.score_timeline import apply_score_timeline
from pbbase.tracking.physics_3d import BALL_RADIUS_FT, integrate_3d_trajectory


CORNERS = [[430, 175], [850, 175], [1085, 620], [195, 620]]


@pytest.mark.parametrize(("fps", "reverse"), [(24, False), (30, True), (60, False)])
def test_in_then_out_uses_source_flight_and_first_bounce(monkeypatch, fps, reverse):
    cal = CourtCalibrator(CORNERS, image_size=(1280, 720))
    camera = {"calibrated": True, "corners_px": CORNERS}
    y = 9 if not reverse else 35
    sign = 1 if reverse else -1
    warm = round(.44 * fps)
    first = round(1.5 * fps)
    end = first + round(.65 * fps)
    times = {f: f / fps for f in range(end + round(.45 * fps) + 1)}

    # Project fixed-gravity arcs; only the images and timestamps enter the
    # rebound verifier. The first arc crosses the net before impact.
    def flight(start, finish, frames, vz_guess):
        ts = np.asarray([times[f] - times[frames[0]] for f in frames])
        v = (np.asarray(finish) - np.asarray(start)) / ts[-1]
        v[2] = vz_guess
        for _ in range(8):
            points, _ = integrate_3d_trajectory((*start, *v), ts)
            v += (finish - points[-1]) / ts[-1]
        return dict(zip(frames, [cal.court_3d_to_pixel(*xyz) for xyz in points]))

    incoming_start = [7., y - sign * 22, 5.7]
    impact = np.array([16. if reverse else 12., y, BALL_RADIUS_FT])
    out = np.array([25., y + 2., BALL_RADIUS_FT]) if reverse else np.array([15., y - 15., BALL_RADIUS_FT])
    pixels = flight(incoming_start, impact, list(range(first-warm, first+1)), -9.)
    pixels.update(flight(impact, out, list(range(first, end+1)), 10.))
    u, v = pixels[end]
    for f in range(end+1, end+round(.22*fps)+1):
        k = (f-end) / fps
        pixels[f] = (u+k*30, v-k*240)
    frames = {f: {"frame_idx": f, "timestamp_s": t,
                  "ball": {"pixel": pixels[f], "track_id": 1} if f in pixels else None}
              for f, t in times.items()}
    pair = (first, end), {f: (p, 35.) for f, p in pixels.items()}, [], times
    monkeypatch.setattr(out_rebound, "read_pair", lambda *a, **kw: pair)
    monkeypatch.setattr(out_rebound, "check_alignment",
                        lambda *a: (cal, dict(status="aligned", shift_px=0., zoom_change=0.)))
    diameter = 7
    projection = (((0, diameter/.16),), ((0, 0),))
    bounce = dict(frame_idx=end, court_ft=list(out[:2]), pixel=list(pixels[end]), kind="ground_bounce")
    receiver = "A" if reverse else "B"
    hitter = "B" if reverse else "A"
    base = dict(frame_idx=end, fault_type="OUT_OF_BOUNDS", winner_team=receiver,
                reason="OUT_OF_BOUNDS", rally_window=(0, end))
    telem = {"court": camera, "fps": fps, "telemetry_stream": list(frames.values()), "bounces": [bounce],
             "contact_timeline": [bounce]}

    for risk, contacts, expected in (
        ("clear wrists", [], hitter),
        ("unresolved player reach", [], None),
        ("possible paddle contact", [], receiver),
        ("clear wrists", [dict(frame_idx=first+2, kind="paddle_hit")], receiver),
    ):
        monkeypatch.setattr(out_rebound, "_paddle_risk", lambda *a, **kw: (risk, {}))
        row = base.copy()
        out_rebound.reconcile_out_rebounds([row], frames, telem, contacts, fps, "video.mp4", projection)
        assert row["winner_team"] == expected, row
        if expected == hitter:
            assert row["fault_type"] == "UNRETURNED_WINNER"
            assert row["first_landing_frame"] == first and row["second_bounce_frame"] == end
            timeline = [{"frame_idx": f} for f in frames]
            audit = apply_score_timeline(timeline, [0, 0], hitter, 1, "doubles", inferred_timeline_events([row]))
            assert timeline[-1]["score_call"] == "1-0-1"
            displayed = with_replayed_bounces(telem, dict(events=audit, suggested_outcomes=[row]))
            assert [b["frame_idx"] for b in displayed["bounces"]] == [first, end]
            events, = rally_contact_timelines(telem, [row])
            assert [e["frame_idx"] for e in events["events"] if e["kind"] == "ground_bounce"] == [first, end]
        elif expected is None:
            assert row["rule_review_required"]
        else:
            assert row == base

    # With a single genuine out bounce and an unrelated earlier arc, the
    # source verifier cannot find the required pair and leaves the call intact.
    monkeypatch.setattr(out_rebound, "read_pair", lambda *a, **kw: None)
    row = base.copy()
    out_rebound.reconcile_out_rebounds([row], frames, telem, [], fps, "video.mp4", projection)
    assert row == base
