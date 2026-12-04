import pytest

from pbbase.rules.shot_replay import _player_departure


@pytest.mark.parametrize(("mode", "expected"), [
    ("clear", True),
    ("opposing_contact", False),
    ("ambiguous_player", False),
    ("no_incoming_track", False),
])
def test_replayed_shot_needs_unique_departure_and_continuous_flight(mode, expected):
    frames = {f: {"players": [], "ball": None} for f in range(7, 20)}
    if mode != "no_incoming_track":
        frames[8]["ball"] = {"pixel": [66, 112]}
        frames[9]["ball"] = {"pixel": [73, 119]}
    frames[10]["players"] = [{"box": [70, 98, 110, 160], "court_ft": [14, 33]}]
    if mode == "ambiguous_player":
        frames[10]["players"].append({"box": [70, 98, 102, 150], "court_ft": [14, 14]})
    flight = [(10, (80, 115)), (11, (70, 101)), (12, (60, 89)),
              (13, (50, 79)), (14, (41, 74))]
    if mode == "opposing_contact":
        flight[-1] = (14, (65, 89))
    projection = ([(0, 150), (150, 150)], [(0, 95), (150, 95)])
    assert _player_departure(frames, flight, projection, "B", 24, 1) is expected
