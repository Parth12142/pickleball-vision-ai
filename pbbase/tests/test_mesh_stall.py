"""Independent controls for a shot stopped below the tape after a far player's strike."""
from copy import deepcopy

import numpy as np
import pytest

from pbbase.rules import mesh_stall as mesh
from pbbase.rules.simple_rally import resolve_simple
from pbbase.rules.general_scoring import inferred_timeline_events
from pbbase.rules.score_timeline import apply_score_timeline


@pytest.mark.parametrize("fps,scale", [(20, .75), (30, 1.), (60, 1.6)])
@pytest.mark.parametrize("case", ["pulse", "camera", "one_side", "quiet", "no_recoil", "obscured"])
def test_independent_tape_patches(fps, scale, case):
    height = 80*scale
    impact = fps
    first, last = impact-round(.25*fps), impact+round(.25*fps)
    bands = {k: [0., 0.] for k in range(first, last+1)}
    for k in bands:
        if case == "camera":
            bands[k] = [(k-first)*height*.01]*2
        elif k in (impact, impact+1) or (k >= impact and case == "no_recoil"):
            bands[k] = [height*.02, height*.018] if case != "quiet" else [0., 0.]
            if case == "one_side":
                bands[k][0] = 0
    if case == "obscured":
        bands[impact][1] = None
    assert bool(mesh._pulse(bands, impact, height, fps)) == (case == "pulse")


def test_blank_strip_is_not_a_tape():
    gray = np.full((200, 300), 30, dtype=np.uint8)
    assert mesh._tape_center(gray, 150, 100, 75) is None
    gray[100:105] = 225
    assert mesh._tape_center(gray, 150, 100, 75) == pytest.approx(2)


def _fixture(tmp_path, monkeypatch, fps=30, scale=1.):
    source = tmp_path/"camera.mp4"
    source.touch()
    hit, impact, end = fps, round(1.4*fps), round(2.6*fps)
    projection = ([(100*scale, 300*scale), (700*scale, 300*scale)],
                  [(100*scale, 200*scale), (700*scale, 200*scale)])
    frames = {}
    for k in range(end+1):
        seconds = (k-hit)/fps
        if k < hit:
            y = 90-100*seconds
        elif k < impact:
            y = 90+350*seconds
        else:
            dt = (k-impact)/fps
            y = 230 + min(33, max(0, (dt-.1)*165)) + (12 if .55 < dt < .65 else 0)
        p = [(400+max(0, hit-k)*1.5)*scale, y*scale]
        player = dict(id=6, court_ft=[10, 6], box=[370*scale, 45*scale, 430*scale, 145*scale])
        frames[k] = dict(frame_idx=k, timestamp_s=k/fps, players=[player],
                         ball=dict(pixel=p, track_id=1, court_ft=[10, 6 if k <= hit else 42], height_ft=8))
    bounce = dict(frame_idx=impact, pixel=frames[impact]["ball"]["pixel"], court_ft=[10, 13], is_ground_bounce=True)
    frames[impact]["bounce"] = bounce
    contact = dict(bounce, kind="ground_bounce")
    telemetry = dict(telemetry_stream=list(frames.values()), court=dict(calibrated=True, corners_px=[
        [100, 20], [700, 20], [800, 500], [0, 500]]), fps=fps, contact_timeline=[contact], bounces=[bounce])

    def replay(path, stream, court, proj, rate, lo, hi):
        times = {k: stream[k]["timestamp_s"] for k in range(lo, hi+1)}
        pixels = {k: stream[k]["ball"]["pixel"] for k in times if stream[k].get("ball")}
        return pixels, times, 10*scale, dict(measured_frames=sorted(pixels))

    monkeypatch.setattr(mesh, "measure_replay", replay)
    monkeypatch.setattr(mesh, "_source_pulse", lambda *a: dict(tape_pulse_frame=impact, held_frames=[impact, impact+1]))
    monkeypatch.setattr(mesh, "net_projection", lambda t: projection)
    monkeypatch.setattr(mesh, "general_rally_windows", lambda t: [(0, end)])
    return telemetry, frames, source, hit, impact, end


@pytest.mark.parametrize("fps,scale", [(20, .7), (30, 1.), (60, 1.5)])
def test_false_floor_label_replaced_once_and_rescores_as_side_out(tmp_path, monkeypatch, fps, scale):
    t, frames, path, hit, impact, end = _fixture(tmp_path, monkeypatch, fps, scale)
    before = deepcopy(frames[impact-1])
    assert mesh.refine_mesh_stalls(t, path)
    assert not mesh.refine_mesh_stalls(t, path)
    assert not t["bounces"] and frames[impact]["bounce"] is None
    assert [e["kind"] for e in t["contact_timeline"]] == ["paddle_hit", "net_contact"]
    assert frames[impact-1] == before
    assert frames[end]["ball"]["minimap_court_ft"][1] == mesh.CourtGeometry.NET_Y_FT
    assert "height_ft" not in frames[end]["ball"]
    event = resolve_simple(t, frames, t["contact_timeline"], (0, end), "B", fps)
    assert (event["winner_team"], event["fault_type"], event["frame_idx"]) == ("A", "NET_FAULT", impact)
    assert event["last_touch"]["player_id"] == 6
    rules = [dict(frame_idx=k, two_bounce_verified=False) for k in frames]
    audit = apply_score_timeline(rules, [0, 0], "B", 2, "doubles", inferred_timeline_events([event]))
    assert audit[0]["state"] == "RALLY_ENDED_SIDE_OUT"
    assert rules[impact-1]["score_call"] == "0-0-2" and rules[end]["score_call"] == "0-0-1"


@pytest.mark.parametrize("case", ["missing", "predicted", "tape_only", "escaped", "stuck", "unseen_hit", "cut",
                                  "new_hit", "crossed", "no_pulse", "no_video", "no_replay", "unexplained_gap",
                                  "opposite_side", "conflicting_hit"])
def test_incomplete_evidence_cannot_relabel_a_bounce(tmp_path, monkeypatch, case):
    t, frames, path, hit, impact, end = _fixture(tmp_path, monkeypatch)
    if case == "missing":
        frames[impact]["ball"] = None
    elif case == "predicted":
        frames[impact]["ball"]["interpolated"] = True
    elif case == "tape_only":
        for k in range(impact, end+1):
            frames[k]["ball"]["pixel"][1] = 230.
    elif case == "escaped":
        frames[end-1]["ball"]["pixel"][1] = 350.
    elif case == "stuck":
        for k in range(impact+6, end+1):
            frames[k]["ball"]["pixel"][1] = 260.
    elif case == "unseen_hit":
        for k in range(hit-6, impact):
            frames[k]["players"] = []
    elif case == "opposite_side":
        for k in range(hit-6, impact):
            frames[k]["ball"]["court_ft"] = [10, 42]
    elif case == "conflicting_hit":
        t["contact_timeline"].append(dict(kind="paddle_hit", team="A", frame_idx=hit))
    elif case == "cut":
        frames[impact+3]["camera_cut"] = True
    elif case == "new_hit":
        t["contact_timeline"].append(dict(kind="paddle_hit", team="A", frame_idx=impact+6))
    elif case == "crossed":
        frames[impact+6]["ball"]["net_crossed"] = True
    elif case == "no_pulse":
        monkeypatch.setattr(mesh, "_source_pulse", lambda *args: None)
    elif case == "no_video":
        path = None
    elif case == "no_replay":
        monkeypatch.setattr(mesh, "measure_replay", lambda *args: None)
    elif case == "unexplained_gap":
        for k in range(impact+10, impact+23):
            frames[k]["ball"] = None
    original = deepcopy(t)
    assert not mesh.refine_mesh_stalls(t, path)
    assert t == original
