"""The web scorer requires an explicit opening and never scores partner movement."""
from types import SimpleNamespace

import pytest

from frontend import serve
from pbbase.rules.score_timeline import apply_score_timeline


@pytest.fixture
def launch(tmp_path, monkeypatch):
    monkeypatch.setattr(serve, "ROOT_DIR", str(tmp_path))
    (tmp_path / "clips").mkdir()
    (tmp_path / "clips/game.mp4").touch()
    jobs = []

    def enqueue(clip, worker, args, **kwargs):
        jobs.append(args)
        return True, 202, {"ok": True}

    def post(**data):
        request = SimpleNamespace(
            path="/api/run-pipeline", read_json_body=lambda: dict(clip="game.mp4", **data),
            send_json=lambda status, body: (status, body),
        )
        return serve.TournamentUIRequestHandler.do_POST(request)

    monkeypatch.setattr(serve, "_enqueue_pipeline_job", enqueue)
    return post, jobs


@pytest.mark.parametrize("data", [
    {}, dict(rally_score=[0, 0], server_number=1),
    dict(serving_team="far", server_number=1), dict(serving_team="near", rally_score=[0, 0]),
    dict(serving_team="auto", rally_score=[0, 0], server_number=2),
    dict(serving_team="A", rally_score=[1, 2], server_number=3),
    dict(serving_team="B", rally_score=[0, 0], server_number=True),
    dict(serving_team="B", rally_score=[0, 0], score_format="invalid"),
    *[dict(serving_team="near", server_number=2, rally_score=score)
      for score in ([None, 0], [False, 2], [1.5, 0], [-1, 0], [1], ["", 0], "0-0", [0, 1, 2])],
])
def test_invalid_opening_never_queues_a_job(launch, data):
    post, jobs = launch
    status, body = post(**data)
    assert status == 400 and body["error"] and not jobs


@pytest.mark.parametrize("fmt,team,side,number", [
    ("doubles", "far", "B", 1), ("doubles", "near", "A", 2),
    ("singles", "A", "A", None), ("rally", "B", "B", None),
])
def test_explicit_opening_queued_unchanged(launch, fmt, team, side, number):
    post, jobs = launch
    status, _ = post(rally_score=[0, 3], serving_team=team, server_number=number, score_format=fmt)
    assert status == 202 and jobs == [("game.mp4", None, False, [0, 3], side, number, fmt, False)]


def test_fresh_run_must_be_explicit(launch):
    post, jobs = launch
    options = dict(rally_score=[0, 0], serving_team="A", server_number=1)
    assert post(**options, fresh_run="false")[0] == 400 and not jobs
    assert post(**options, fresh_run=True)[0] == 202
    assert jobs[0][-1] is True


@pytest.mark.parametrize("winner,expected", [("B", "1-0-1"), ("A", "0-0-2"), (None, "0-0-1")])
def test_position_estimates_cannot_change_an_explicit_opening(winner, expected):
    frames = [dict(frame_idx=i) for i in range(8)]
    event = dict(frame_idx=2, winner_team=winner, source="inferred", serve_team="A",
                 next_serve=dict(team="A", frame_idx=6, tracked_formation=True, observed_reset=True),
                 serve_formation=dict(current=dict(team="B", box="even", server_id=1),
                                      next=dict(team="A", box="odd", server_id=2)))
    audit = apply_score_timeline(frames, [0, 0], "B", 1, "doubles", [event],
                                 allow_server_calibration=False, use_serve_positions=False)
    assert frames[0]["score_call"] == "0-0-1" and frames[0]["serving_team"] == "B"
    assert frames[-1]["score_call"] == expected and frames[-1]["serving_team"] == "B"
    assert audit[0]["winner_team"] == winner
    assert (audit[0]["state"] == "RALLY_REVIEW") == (winner is None)


def test_measured_next_serve_restores_service_without_changing_the_entered_number():
    frames = [dict(frame_idx=i) for i in range(9)]
    event = dict(frame_idx=2, winner_team=None, source="inferred", serve_team="B",
                 next_serve=dict(team="A", frame_idx=6, verified_flight=True, tracked_doubles=True),
                 service_reset=dict(frame_idx=6, previous="B", team="A"))
    audit = apply_score_timeline(frames, [3, 8], "B", 1, "doubles", [event],
                                 allow_server_calibration=False, use_serve_positions=False)
    assert frames[5]["score_call"] == "8-3-1" and frames[6]["score_call"] == "3-8-1"
    assert frames[6]["score_unverified"] and audit[0]["winner_team"] is None


@pytest.mark.parametrize("second_id,expected", [(3, "1-0-1"), (4, "0-0-2"), (None, "0-0-1")])
def test_only_verified_serve_contacts_can_resolve_same_team_service(second_id, expected):
    frames = [dict(frame_idx=i) for i in range(9)]
    event = dict(frame_idx=2, winner_team=None, source="inferred", serve_team="B",
                 next_serve=dict(team="B", frame_idx=6, verified_flight=True, tracked_doubles=True),
                 serve_formation=dict(current=dict(team="B", box="even", server_id=3),
                                      next=dict(team="B", box="even", server_id=second_id)))
    audit = apply_score_timeline(frames, [0, 0], "B", 1, "doubles", [event],
                                 allow_server_calibration=False, use_serve_positions=False)
    assert frames[-1]["score_call"] == expected
    assert (audit[0]["winner_team"] is None) == (second_id is None)
