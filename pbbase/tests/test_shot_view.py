from copy import deepcopy

from frontend.shot_view import build_shot_view
from pbbase.tracking.physics_3d import calibrator_from_telemetry


def _clip():
    telemetry = {
        "resolution": "1280x720", "fps": 25, "telemetry_stream": [],
        "court": {"calibrated": True, "pose_calibrated": True,
                  "corners_px": [[430, 175], [850, 175], [1085, 620], [195, 620]]},
    }
    camera = calibrator_from_telemetry(telemetry)
    for frame in range(16):
        x, y, z = 10, 38 - 2 * frame, 2.5
        ball = {"court_ft": [x, y], "pixel": camera.court_3d_to_pixel(x, y, z),
                "height_ft": z, "height_source": "ballistic", "track_id": 1}
        telemetry["telemetry_stream"].append({"frame_idx": frame, "timestamp_s": frame / 25, "ball": ball})
    return telemetry


def _ranges(rally):
    return [(path["points"][0]["frame"], path["points"][-1]["frame"]) for path in rally["paths"]]


def test_reviewed_camera_is_paired_with_reviewed_paths_only(tmp_path):
    from frontend.clip_score_review import result_for, xray_for

    (tmp_path / "clips").mkdir()
    (tmp_path / "clips" / "game.mp4").touch()
    (tmp_path / "outputs").mkdir()
    (tmp_path / "outputs" / "game.mp4").touch()
    clip = _clip()
    saved = {"events": [], "starting_score": [0, 0], "starting_serving_team": "A",
             "starting_server_number": 2, "score_format": "doubles"}
    reviewed = build_shot_view({**clip, "bounces": [{"frame_idx": 9, "court_ft": [10, 20]}]}, [], [])
    saved["reviewed_shot_view"] = reviewed
    assert not xray_for(tmp_path, "game.mp4", clip, saved)["reviewed_preview_url"]
    (tmp_path / "outputs" / "game_reviewed.mp4").touch()
    result = result_for(tmp_path, "game.mp4", clip, saved, "rev")
    assert "reviewed_preview_url" not in result and "shot_view" not in result
    replay = xray_for(tmp_path, "game.mp4", clip, saved)
    assert replay["reviewed_preview_url"] == "/outputs/game_reviewed.mp4"
    assert result["preview_url"] == "/outputs/game.mp4"
    assert result["older_minimap"] is True
    assert replay["shot_view"] == reviewed and result["bounces_detected"] == 1
    del saved["reviewed_shot_view"]
    normal = result_for(tmp_path, "game.mp4", clip, saved, "rev")
    assert "shot_view" not in normal and normal["bounces_detected"] == 0
    assert not xray_for(tmp_path, "game.mp4", clip, saved).get("reviewed_preview_url")


def test_xray_uses_its_own_request_and_does_not_change_analysis(tmp_path, monkeypatch):
    from email.message import Message
    from io import BytesIO
    import json
    from frontend import serve, shot_view

    (tmp_path / "clips").mkdir()
    (tmp_path / "clips" / "game.mp4").touch()
    (tmp_path / "output-JSON").mkdir()
    _, data, report, _ = serve.clip_score_review.paths_for(tmp_path, "game.mp4")
    telemetry = _clip()
    saved = {"events": [], "score_review_version": 2, "starting_score": [0, 0],
             "starting_serving_team": "A", "starting_server_number": 2, "score_format": "doubles",
             "processing_timing": {"total_s": 15, "stages": {"ball_s": 10, "scoring_s": 5}}}
    data.write_text(json.dumps(telemetry))
    report.write_text(json.dumps(saved))
    before = data.read_bytes(), report.read_bytes()
    calls = []
    monkeypatch.setattr(shot_view, "build_shot_view", lambda *args: calls.append(1) or build_shot_view(*args))
    monkeypatch.setattr(serve, "ROOT_DIR", str(tmp_path))
    monkeypatch.setattr(serve, "PIPELINE_RESULTS", {})
    handler = object.__new__(serve.TournamentUIRequestHandler)
    handler.send_json = lambda code, body: (code, body)
    handler.headers = Message()
    handler.headers["Content-Type"] = "application/json"
    handler.path = "/api/score-review?clip=game.mp4"
    code, body = handler.do_GET()
    result = body["result"]
    assert code == 200 and "shot_view" not in result and calls == []
    assert result["processing_timing"]["total_s"] == 15
    revision = result["review"]["revision"]

    def run(rev=revision):
        raw = json.dumps({"clip": "game.mp4", "revision": rev}).encode()
        handler.path = "/api/clip-xray"
        handler.rfile = BytesIO(raw)
        del handler.headers["Content-Length"]
        handler.headers["Content-Length"] = str(len(raw))
        return handler.do_POST()

    assert run("stale")[0] == 409
    serve.PIPELINE_RESULTS["game.mp4"] = {"running": True}
    assert run()[0] == 409 and not calls
    serve.PIPELINE_RESULTS.clear()
    for _ in range(2):
        code, body = run()
        assert code == 200 and body["result"]["shot_view"][0]["paths"]
        assert body["result"]["xray_time_ms"] >= 0
        assert "processing_timing" not in body["result"]
    assert len(calls) == 2 and not serve.PIPELINE_RESULTS
    assert (data.read_bytes(), report.read_bytes()) == before


def test_view_uses_live_windows_volley_and_ground_contact_only():
    clip = _clip()
    clip["bounces"] = [{"frame_idx": 3, "is_ground_bounce": False, "court_ft": [11, 32]},
                       {"frame_idx": 9, "court_ft": [10.1, 20.2]}]
    contacts = [{"events": [{"kind": "serve", "frame_idx": 1, "team": "A"},
                            {"kind": "volley", "frame_idx": 5, "team": "B"}]}]
    original = deepcopy(clip)
    first, second = build_shot_view(clip, contacts, [[0, 9], [11, 15]])
    assert not first["flat"]
    assert _ranges(first) == [(1, 5), (5, 9)]
    assert [p["team"] for p in first["paths"]] == ["A", "B"]
    bounce, = first["bounces"]
    assert bounce["frame"] == 9 and bounce["z"] == 0 and bounce["xy"] == [10.1, 20.2]
    assert _ranges(second) == [(11, 15)]
    assert clip == original


def test_view_breaks_at_reprojection_error_missing_height_track_change_and_long_gap():
    clip = _clip()
    clip["contact_timeline"] = [{"kind": "paddle_hit", "team": "B", "frame_idx": 2}]
    rows = clip["telemetry_stream"]
    rows[2]["ball"]["pixel"] = [10, 20]
    rows[5]["ball"]["height_source"] = "fallback"
    rows[8]["ball"]["track_id"] = 2
    for i in (10, 11, 12, 13):
        rows[i]["ball"]["interpolated"] = True
    rows[6]["timestamp_s"] = 0.249
    rally, = build_shot_view(clip, [], [])
    assert _ranges(rally) == [(0, 1), (3, 4), (6, 7), (14, 15)]
    assert rally["paths"][1]["first"] == 3
    assert rally["paths"][1]["team"] == "B"
    assert rally["paths"][2]["points"][0]["t"] == 0.249


def test_legacy_flat_height_or_missing_camera_uses_2d_and_respects_gaps():
    clip = _clip()
    for row in clip["telemetry_stream"]:
        del row["ball"]["height_source"]
    clip["telemetry_stream"][3]["ball"] = None
    clip["telemetry_stream"][6]["ball"]["interpolated"] = True
    for pose in (True, False):
        clip["court"]["pose_calibrated"] = pose
        rally, = build_shot_view(clip, [], [])
        assert rally["flat"] and _ranges(rally) == [(0, 2), (4, 15)]
        point = rally["paths"][1]["points"][2]
        assert point["filled"] and point["z"] is None
    clip["court"]["calibrated"] = False
    assert build_shot_view(clip, [], []) == []


def test_height_aware_reprojection_keeps_high_lob_and_rejects_gross_outlier():
    clip = _clip()
    camera = calibrator_from_telemetry(clip)
    for frame, row in enumerate(clip["telemetry_stream"]):
        x, y, z = 10, 38 - 2 * frame, 8.0
        px = camera.court_3d_to_pixel(x, y, z)
        # Normal ~35px ballistic fit residual on a high lob should be preserved.
        row["ball"].update(court_ft=[x, y], height_ft=z, pixel=[px[0] + 25, px[1] + 25])
    # Gross outlier (~300px off) must still break the path.
    clip["telemetry_stream"][8]["ball"]["pixel"] = [10, 20]
    rally, = build_shot_view(clip, [], [])
    assert not rally["flat"]
    assert _ranges(rally) == [(0, 7), (9, 15)]


def test_post_bounce_preserves_team_and_computes_line_call_metadata():
    clip = _clip()
    camera = calibrator_from_telemetry(clip)
    for frame, row in enumerate(clip["telemetry_stream"]):
        x, y, z = 19.5, 16.0 - 1.5 * frame, 2.0
        row["ball"].update(court_ft=[x, y], height_ft=z, pixel=camera.court_3d_to_pixel(x, y, z))
    clip["bounces"] = [
        {"frame_idx": 6, "court_ft": [19.5, 7.0], "speed_mph": 31.4},
        {"frame_idx": 12, "court_ft": [19.5, -2.0], "speed_mph": 42.0},
    ]
    contacts = [{"events": [{"kind": "serve", "frame_idx": 1, "team": "A"}]}]
    rally, = build_shot_view(clip, contacts, [[0, 15]])
    assert [p["team"] for p in rally["paths"]] == ["A", "A", "A"]
    assert _ranges(rally) == [(1, 6), (6, 12), (12, 15)]
    in_bounce, out_bounce = rally["bounces"]
    assert in_bounce["in_court"] is True
    assert in_bounce["margin_in"] == 6.0
    assert in_bounce["nearest_line"] == "sideline"
    assert in_bounce["speed"] == 31.4
    assert out_bounce["in_court"] is False
    assert out_bounce["margin_in"] == -24.0
    assert out_bounce["nearest_line"] == "baseline"
    assert out_bounce["speed"] == 42.0


def test_net_crossing_clearance_contacts_speed_and_players():
    clip = _clip()
    camera = calibrator_from_telemetry(clip)
    for frame, row in enumerate(clip["telemetry_stream"]):
        x, y, z = 10.0, 38.0 - 2.0 * frame, 4.0
        row["ball"].update(
            court_ft=[x, y], height_ft=z,
            pixel=camera.court_3d_to_pixel(x, y, z),
            speed_mph=28.0 + frame,
        )
        row["players"] = [
            {"id": 1, "slot": "P1", "court_ft": [5.0, 40.0], "side": "near"},
            {"id": 3, "slot": "P3", "court_ft": [15.0, 4.0], "side": "far"},
            {"id": 9, "slot": "P9", "court_ft": [99.0, 99.0], "side": "near"},
        ]
    contacts = [{"events": [{"kind": "serve", "frame_idx": 1, "team": "A"},
                            {"kind": "volley", "frame_idx": 12, "team": "B"}]}]
    rally, = build_shot_view(clip, contacts, [[0, 15]])
    first_path = rally["paths"][0]
    assert first_path["peak_height"] == 4.0
    assert first_path["peak_speed"] == 40.0
    assert first_path["net_clearance_in"] == 14.0
    assert len(rally["net_crossings"]) == 1
    crossing = rally["net_crossings"][0]
    assert crossing["x"] == 10.0 and crossing["z"] == 4.0 and crossing["clearance_in"] == 14.0
    assert [c["kind"] for c in rally["contacts"]] == ["serve", "volley"]
    frame_players = rally["players"]["1"]
    assert len(frame_players) == 2
    assert {p["slot"]: p["team"] for p in frame_players} == {"P1": "A", "P3": "B"}


def test_xray_slot_allows_concurrent_requests():
    from frontend import serve

    acquired = [serve.XRAY_SLOT.acquire(blocking=False) for _ in range(4)]
    try:
        assert all(acquired)
        assert not serve.XRAY_SLOT.acquire(blocking=False)
    finally:
        for ok in acquired:
            if ok:
                serve.XRAY_SLOT.release()


def test_minimap_and_xray_reproject_the_same_detection_even_across_the_net():
    from math import dist
    from pbbase.court.ball_view import build_court_track
    from pbbase.court.minimap import CourtMinimap

    clip = _clip()
    camera = calibrator_from_telemetry(clip)
    for frame, row in enumerate(clip["telemetry_stream"]):
        # The smoothed fit puts frame 7 over the net too early. Projecting
        # this airborne pixel onto the floor would make the same mistake.
        y = 38 - 2 * frame
        row["ball"].update(court_ft=[7.5, y - 3.0], minimap_court_ft=[7.3, y - 2.5],
                           height_ft=4, pixel=camera.court_3d_to_pixel(7, y, 4))
    assert camera.pixel_to_court_ft(*clip["telemetry_stream"][7]["ball"]["pixel"])[1] < 22
    before = deepcopy(clip)
    track = build_court_track(clip)
    minimap = CourtMinimap(track=track)
    rally, = build_shot_view(clip, [], [])
    path, = rally["paths"]
    assert len(path["points"]) == len(track) == 16
    for sample in path["points"]:
        f = sample["frame"]
        b = clip["telemetry_stream"][f]["ball"]
        minimap.render(ball=b, frame_idx=f)
        assert minimap.current.xy == tuple(sample["xy"]) == (7, 38 - 2 * f)
        assert dist(camera.court_3d_to_pixel(*sample["xy"], sample["z"]), b["pixel"]) < 0.03
    assert path["points"][7]["location"] == "Near kitchen"
    assert path["points"][8]["location"] == "At net"
    assert path["points"][9]["location"] == "Far kitchen"
    assert path["points"][9]["direction"] == "To far"
    assert clip == before


def test_shared_track_breaks_on_cuts_idle_spikes_and_unsupported_fills():
    from pbbase.court.ball_view import build_court_track

    clip = _clip()
    rows = clip["telemetry_stream"]
    camera = calibrator_from_telemetry(clip)
    for k in (0, 3, 5, 10, 15):
        rows[k]["ball"]["interpolated"] = True
    rows[4]["camera_cut"] = True
    rows[7]["court_visible"] = False
    rows[12]["ball"].update(court_ft=[18, 40], pixel=camera.court_3d_to_pixel(18, 40, 2.5))
    track = build_court_track(clip, idle_frames={8})
    assert list(track) == [1, 2, 6, 9, 10, 11, 13, 14]
    assert track[10].filled and track[10].estimated
    for k in (1, 6, 9, 13):
        assert not track[k].direction
    rows[10]["ball"]["track_id"] = 2
    assert 10 not in build_court_track(clip)


def test_stabilized_pixel_bounce_and_fallback_have_one_location_across_views():
    from pbbase.court.ball_view import build_court_track

    clip = _clip()
    camera = calibrator_from_telemetry(clip)
    rows = clip["telemetry_stream"]
    at = camera.court_3d_to_pixel(9, 32, 2.5)
    rows[3]["ball"].update(reference_pixel=at, pixel=[at[0] + 12, at[1] + 4], court_ft=[9, 32])
    rows[5]["ball"].update(court_ft=[11, 2], height_source="fallback")
    clip["bounces"] = [{"frame_idx": 7, "court_ft": [10.25, 25]}]
    track = build_court_track(clip)
    rally, = build_shot_view(clip, [], [])
    assert track[3].xy == (9, 32)
    assert track[5].estimated and track[5].z is None
    assert track[5].xy == tuple(rally["markers"][0]["xy"])
    assert abs(track[5].xy[1] - 28) < 0.01
    assert track[7].bounce and track[7].z == 0
    assert track[7].xy == tuple(rally["bounces"][0]["xy"]) == (10.25, 25)
