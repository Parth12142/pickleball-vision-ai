from copy import deepcopy
from itertools import pairwise
from math import dist, pi, sin

import pytest

from frontend.shot_view import build_shot_view
from pbbase.court.ball_view import build_court_track
from pbbase.tracking.physics_3d import GRAVITY_FT_S2, calibrator_from_telemetry

# Elevated, low and off-center cameras. The second sees a partial baseline.
COURTS = (
    ((430, 175), (850, 175), (1085, 620), (195, 620)),
    ((409, 199), (865, 199), (1455, 730), (-295, 730)),
    ((332, 185), (768, 165), (1160, 597), (291, 659)),
)


def _clip(corners, fps):
    return {"resolution": "1280x720", "fps": fps, "telemetry_stream": [],
            "court": {"calibrated": True, "pose_calibrated": True, "corners_px": corners},
            "contact_timeline": [], "bounces": []}


def _player(camera, player_id, x, y):
    u, v = camera.court_to_pixel(x, y)
    top = camera.court_3d_to_pixel(x, y, 5.8)[1]
    w = (v - top) * .32
    return {"id": player_id, "box": [u - w, top, u + w, v], "court_ft": [x, y]}


def _misplaced(camera, x, y, z, wrong_height):
    pixel = camera.court_3d_to_pixel(x, y, z)
    return {"pixel": pixel, "track_id": 17,
            "court_ft": camera.pixel_to_court_at_height_ft(*pixel, wrong_height),
            "height_ft": wrong_height, "height_source": "ballistic" if wrong_height else "fallback"}


@pytest.mark.parametrize("corners", COURTS)
@pytest.mark.parametrize("fps", [24, 30, 60])
@pytest.mark.parametrize("near", [True, False])
@pytest.mark.parametrize("mode", ["straight", "diagonal", "serve"])
def test_flights_use_geometry_without_team_labels_or_fixed_frame_times(corners, fps, near, mode):
    clip = _clip(corners, fps)
    camera = calibrator_from_telemetry(clip)
    count = fps if mode == "serve" else fps // 2
    y0, y1 = (0, 39) if mode == "serve" else (14, 30)
    if near:
        y0, y1 = 44 - y0, 44 - y1

    truth = {}
    for k in range(count + 1):
        f = k + 300
        # Nonzero origin and irregular presentation times.
        t = (k / count + .009 * sin(6 * pi * k / count)) * count / fps
        a = t / (count / fps)
        x = 5 if mode == "straight" else 5 + 10 * a
        y = y0 + (y1 - y0) * a
        initial, final = (2.6, .12) if mode == "serve" else (3.2, 3.2)
        vz = (final - initial) / (count / fps) + GRAVITY_FT_S2 * count / fps / 2
        z = initial + vz * t - GRAVITY_FT_S2 * t ** 2 / 2
        truth[f] = (x, y)
        row = {"frame_idx": f, "timestamp_s": 10 + t,
               "ball": _misplaced(camera, x, y, z, 0 if near else 6.3)}
        if k == count and mode == "serve":
            clip["bounces"].append({"frame_idx": f, "court_ft": [x, y]})
        elif k in (0, count):
            player = _player(camera, k + 3, x, y + (1.5 if y > 22 else -1.5))
            row["players"] = [player]
            clip["contact_timeline"].append({"kind": "serve" if mode == "serve" else "volley",
                                             "frame_idx": f, "player_id": player["id"]})
        clip["telemetry_stream"].append(row)

    track = build_court_track(clip)
    assert track.keys() == truth.keys()
    assert max(dist(track[f].xy, xy) for f, xy in truth.items()) < .05
    assert track[300 + count // 2].direction == ("To far" if near else "To near")


def _rally(corners=COURTS[0], fps=24, near=False, truth=None):
    """Include a dribble, two missed bounces and two unrecorded strikes."""
    clip = _clip(corners, fps)
    camera = calibrator_from_telemetry(clip)

    def mirror(y):
        return 44 - y if near else y

    anchors = [(0, 9, 0, 2.5), (12, 9, .5, 2.5), (32, 4, 40, .12),
               (40, 3, 47, 2.6), (61, 7, 11, .12), (72, 7.4, 5, 1.5),
               (94, 15, 30, 3.4)]
    first, last = round(40 * fps / 24), round(94 * fps / 24)
    for (i, x0, y0, z0), (j, x1, y1, z1) in pairwise(anchors):
        start, end = round(i * fps / 24), round(j * fps / 24)
        for f in range(start, end + (end == last)):
            a = (f - start) / (end - start)
            x, y = x0 + (x1 - x0) * a, mirror(y0 + (y1 - y0) * a)
            z = z0 + (z1 - z0) * a
            if start:
                z += GRAVITY_FT_S2 * (f - start) * (end - f) / (2 * fps ** 2)
            if truth is not None:
                truth[f] = (x, y)
            players = [(1, 3, 48.5), (2, 10, -1)] if f <= first else [(1, 15, 31.5), (2, 8, 3.5)]
            clip["telemetry_stream"].append({
                "frame_idx": f, "ball": _misplaced(camera, x, y, z, 0 if f <= first else 6.5),
                "players": [_player(camera, pid, u, mirror(v)) for pid, u, v in players],
            })
    clip["contact_timeline"] = [{"kind": "paddle_hit", "team": "B" if near else "A",
                                "frame_idx": f, "player_id": 1} for f in (first, last)]
    return clip


@pytest.mark.parametrize("corners", COURTS)
@pytest.mark.parametrize("fps", [24, 30, 60])
@pytest.mark.parametrize("near", [True, False])
def test_unrecorded_strikes_in_both_directions(corners, fps, near):
    truth = {}
    clip = _rally(corners, fps, near, truth)
    track = build_court_track(clip)
    assert [i for i, p in track.items() if p.estimated_strike] == [fps // 2, 3 * fps]
    assert track.keys() == truth.keys()
    # Exclude setup, whose depth follows the server's stance.
    assert max(dist(track[f].xy, truth[f]) for f in truth if f >= fps // 2) < .1


def test_recovered_serve_and_return_follow_the_same_rays_in_both_views():
    clip = _rally()
    rows = clip["telemetry_stream"]
    # The original fit puts the ball near the receiver even at the far strike.
    assert rows[72]["ball"]["court_ft"][1] > 22
    before = deepcopy(clip)
    camera = calibrator_from_telemetry(clip)
    track = build_court_track(clip)
    assert track[20].xy[1] < 22 and track[20].direction == "To near"
    assert track[32].xy == (4, 40)
    assert track[61].xy == (7, 11)
    assert track[67].xy[1] < 10 and track[67].direction == "To far"
    assert track[72].xy == (7.4, 5) and not track[72].direction
    assert track[92].xy[1] > 22 and track[92].direction == "To near"
    rally, = build_shot_view(clip, [], [])
    assert len(rally["net_crossings"]) == 3
    assert not rally["bounces"]
    assert [c["frame"] for c in rally["contacts"]] == [40, 94]
    assert rally["paths"][-1]["team"] is None
    for path in rally["paths"]:
        for sample in path["points"]:
            f = sample["frame"]
            assert tuple(sample["xy"]) == track[f].xy
            assert sample["estimated"] and track[f].depth_repaired
            assert dist(camera.court_3d_to_pixel(*sample["xy"], sample["z"]), rows[f]["ball"]["pixel"]) < .05
    assert before == clip


def test_recovery_needs_continuous_observations_and_preserves_real_bounces():
    for change in ({"camera_cut": True}, {"court_visible": False}, {"ball": None},
                   {"discontinuity": True}, {"court_calibrated": False}):
        clip = _rally()
        clip["telemetry_stream"][60].update(change)
        assert not build_court_track(clip)[72].depth_repaired
    clip = _rally()
    assert not build_court_track(clip, idle_frames={60})[72].depth_repaired
    for row in clip["telemetry_stream"][48:54]:
        row["ball"]["interpolated"] = True
    assert not build_court_track(clip)[72].depth_repaired
    clip = _rally()
    clip["telemetry_stream"][60]["ball"]["track_id"] = 7
    assert not build_court_track(clip)[72].depth_repaired
    clip = _rally()
    clip["bounces"] = [{"frame_idx": 61, "court_ft": [6.5, 10.25]}]
    track = build_court_track(clip)
    assert track[61].bounce and track[61].xy == (6.5, 10.25)
    # A recorded landing can now support the next flight on either side.
    assert track[72].depth_repaired and track[72].xy == (7.4, 5)


def test_an_overlap_or_high_ball_alone_cannot_force_a_low_far_shot():
    clip = _rally()
    rows = clip["telemetry_stream"]
    for row in rows[41:]:
        row["players"] = row["players"][:1]
    assert not build_court_track(clip)[72].depth_repaired

    clip = _rally()
    camera = calibrator_from_telemetry(clip)
    # Even with a low-looking turn and a nearby player, a high lob in the
    # middle of the approach rules out the proposed low return.
    for f in range(45, 58):
        offset = f - 51
        x, y, z = 6 + .2 * offset, 24 - offset, 16 - .028 * offset**2
        clip["telemetry_stream"][f]["ball"].update(
            pixel=camera.court_3d_to_pixel(x, y, z), court_ft=[x, y], height_ft=z)
    track = build_court_track(clip)
    assert track[51].z == 16 and not track[72].depth_repaired


def test_overhigh_serve_fit_recovers_without_moving_a_recorded_dribble():
    clip = _rally()
    camera = calibrator_from_telemetry(clip)
    for row in clip["telemetry_stream"][:32]:
        ball = row["ball"]
        ball.update(height_ft=7, height_source="ballistic",
                    court_ft=camera.pixel_to_court_at_height_ft(*ball["pixel"], 7))
    clip["bounces"] = [{"frame_idx": 2, "court_ft": [9.1, -.3]}]
    track = build_court_track(clip)
    assert track[2].bounce and track[2].xy == (9.1, -.3)
    assert track[7].depth_repaired and abs(track[7].xy[1]) < 1
    assert track[20].xy[1] < 22 and track[20].direction == "To near"


def test_bad_height_only_keeps_a_consistent_area_without_a_false_3d_path():
    clip = _clip(COURTS[0], 30)
    camera = calibrator_from_telemetry(clip)
    for i in range(5):
        pixel = camera.court_3d_to_pixel(6, 33 + .25 * i, 3.5)
        ball = {"pixel": pixel, "track_id": 8, "conf": .85, "speed_mph": 95,
                "height_ft": 6.6, "height_source": "ballistic", "minimap_court_ft": [6, 33 + .25 * i]}
        clip["telemetry_stream"].append({"frame_idx": i, "ball": ball})
    track = build_court_track(clip)
    assert len(track) == 5
    assert all(p.area_only and p.estimated and p.z is None and not p.direction for p in track.values())
    rally, = build_shot_view(clip, [], [])
    assert not rally["paths"] and len(rally["markers"]) == 5
    assert all(m["location"] == "Near left" and m["area_only"] and "speed" not in m for m in rally["markers"])
    assert not build_court_track(clip, idle_frames={2})
    clip["telemetry_stream"][2]["ball"]["interpolated"] = True
    assert not any(p.area_only for p in build_court_track(clip).values())
