import json

import pytest

from frontend import clip_score_review
from pbbase import feedback_store as score_feedback
from pbbase.rules import basic_scoring
from pbbase.rules.general_scoring import inferred_timeline_events
from pbbase.rules.score_timeline import apply_score_timeline
from pbbase.rules.train_rally_feedback import CLASSIFIER_THRESHOLD, predict_score, train_review_models


PROJECTION = ([(50, 200), (250, 200)], [(50, 100), (250, 100)])
STATE = {"starting_score": [0, 0], "starting_serving_team": "A", "starting_server_number": 1,
         "score_format": "doubles"}


def _rally(*, net=True, offset=0):
    pixels = [(105, 61), (119, 66), (130, 75), (139, 81), (154, 92), (162, 91), (170, 98),
              (175, 105), (178, 109), (179, 111), (179, 112), (180, 112), (181, 113)]
    if not net:
        pixels = [(120 + i * 23, 180 + 8 * i) for i in range(13)]
    frames = [{"frame_idx": f, "players": [], "ball": None} for f in range(37)]
    for i, (x, y) in enumerate(pixels):
        f = 10 + i
        frames[f]["ball"] = {"pixel": [x + offset, y], "track_id": 1,
                             "court_ft": [12 if net else 24, min(19, 8 + i)]}
    frames[14]["players"] = [{"box": [134 + offset, 40, 164 + offset, 127], "court_ft": [12, 13]}]
    return {"court": {"calibrated": True}, "fps": 30, "telemetry_stream": frames, "bounces": []}


def _write_review(root, name, content, telemetry, reason, *, source="reviewed"):
    clip = root / "clips" / name
    clip.parent.mkdir(exist_ok=True)
    clip.write_bytes(content)
    _, data, report, _ = clip_score_review.paths_for(root, name)
    data.parent.mkdir(exist_ok=True)
    data.write_text(json.dumps(telemetry))
    event = {"frame_idx": 18, "winner_team": "A", "reason": reason, "source": source}
    saved = {**STATE, "video_path": str(clip), "events": [event], "score_review_version": 2}
    report.write_text(json.dumps(saved))
    return clip, report, saved, event


def test_saved_reviews_import_once_per_video_and_remove_deleted_labels(tmp_path, monkeypatch):
    monkeypatch.setattr(score_feedback, "net_projection", lambda _: PROJECTION)
    telemetry = _rally()
    _write_review(tmp_path, "first.mp4", b"same", telemetry, "NET_FAULT")
    duplicate, report, saved, _ = _write_review(tmp_path, "duplicate.mp4", b"same", telemetry, "NET_FAULT")
    target, _, _, _ = _write_review(tmp_path, "other.mp4", b"other", telemetry, "NET_FAULT", source="inferred")
    assert len({example["video_hash"] for example in score_feedback.load_review_examples(tmp_path, target)}) == 1
    assert not score_feedback.load_review_examples(tmp_path, duplicate)

    report.write_text(json.dumps({**saved, "events": []}))
    assert not score_feedback.load_review_examples(tmp_path, target)


def test_legacy_review_is_preserved_before_tracking_is_replaced(tmp_path, monkeypatch):
    monkeypatch.setattr(score_feedback, "net_projection", lambda _: PROJECTION)
    telemetry = _rally()
    source, report, saved, event = _write_review(tmp_path, "first.mp4", b"first", telemetry, "NET_FAULT")
    _, data, _, _ = clip_score_review.paths_for(tmp_path, source.name)
    score_feedback.preserve_review_before_tracking(source, data)
    data.write_text(json.dumps(_rally(net=False)))
    report.write_text(json.dumps({**saved, "events": [{**event, "source": "inferred"}]}))
    assert len({row["video_hash"] for row in score_feedback.load_review_examples(tmp_path)}) == 1


@pytest.mark.parametrize("automatic", [False, True])
def test_fitted_feedback_changes_an_unresolved_new_clip(tmp_path, monkeypatch, automatic):
    monkeypatch.setattr(score_feedback, "net_projection", lambda _: PROJECTION)
    monkeypatch.setattr(basic_scoring, "net_projection", lambda _: PROJECTION)
    for index in range(5):
        _write_review(tmp_path, f"net-{index}.mp4", f"net {index}".encode(), _rally(offset=index), "NET_FAULT")
        _write_review(tmp_path, f"out-{index}.mp4", f"out {index}".encode(), _rally(net=False), "OUT_OF_BOUNDS")
    target = tmp_path / "clips" / "new.mp4"
    target.write_bytes(b"the previously unseen video")
    feedback = score_feedback.load_feedback(tmp_path, target)
    assert feedback.reviewed_clips == 10
    assert feedback.validation["NET_FAULT"]["approved"]
    assert feedback.validation["NET_FAULT"]["validation_clips"] == 4

    telemetry = _rally(offset=6)
    kwargs = dict(automatic_doubles=automatic, starting_state_known=True)
    _, baseline = basic_scoring.score_clip_rallies(telemetry, **kwargs)
    assert [row["winner_team"] for row in baseline] == [None]
    _, decisions = basic_scoring.score_clip_rallies(telemetry, **kwargs, video_path=target)
    call, = decisions
    assert call["winner_team"] == "A"
    assert call["fault_type"] == "NET_FAULT"
    assert call["review_feedback"]["matching_clips"] == 5
    assert call["review_feedback"]["model_score"] >= CLASSIFIER_THRESHOLD
    assert call["frame_idx"] == pytest.approx(18, abs=3)
    frames = telemetry["telemetry_stream"]
    audit = apply_score_timeline(frames, [0, 0], "A", 1, "doubles", inferred_timeline_events(decisions))
    assert audit[0]["state"] == "RALLY_ENDED_POINT"
    assert audit[0]["review_feedback"] == call["review_feedback"]
    assert frames[-1]["score_call"] == "1-0-1"

    # A similar prior result cannot replace the need to identify who hit this shot.
    frames[14]["players"].append({"box": [140, 40, 170, 127], "court_ft": [12, 31]})
    _, ambiguous = basic_scoring.score_clip_rallies(telemetry, **kwargs, review_feedback=feedback)
    assert all(row["winner_team"] is None for row in ambiguous)

    continued = _rally(offset=6)
    continued["telemetry_stream"][21]["ball"]["pixel"][1] = 209
    continued["telemetry_stream"][22]["ball"]["pixel"][1] = 221
    _, crossing = basic_scoring.score_clip_rallies(continued, **kwargs, review_feedback=feedback)
    assert all(row.get("review_feedback", {}).get("model_score") is None for row in crossing)

    # A usable earlier review is still advisory when there is no approved model.
    feedback.models.clear()
    _, advisory = basic_scoring.score_clip_rallies(telemetry, **kwargs, review_feedback=feedback)
    assert advisory[0]["winner_team"] is None
    assert advisory[0]["review_feedback"]["matching_clips"] == 5


def test_training_requires_holdout_performance_and_counts_distinct_videos():
    rows = []
    features = [0.0] * 8
    for index in range(5):
        rows.extend({"video_hash": f"net {index}", "frame_idx": 30, "reason": "NET_FAULT", "features": features}
                    for _ in range(3))
        rows.append({"video_hash": f"out {index}", "frame_idx": 30, "reason": "OUT_OF_BOUNDS", "features": features})
    result = train_review_models(rows)
    assert result["validation"]["NET_FAULT"]["positive_clips"] == 5
    assert result["validation"]["NET_FAULT"]["status"] == "validation_failed"
    assert not result["models"]

    for row in rows:
        if row["reason"] == "OUT_OF_BOUNDS":
            row["features"] = [3.0] * 8
    model = train_review_models(rows)["models"]["NET_FAULT"]
    assert predict_score(model, features) > CLASSIFIER_THRESHOLD
    assert predict_score(model, [3.0] * 8) < CLASSIFIER_THRESHOLD
