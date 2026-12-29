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
