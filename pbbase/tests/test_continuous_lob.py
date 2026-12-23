"""A slow apex during play must not create an extra serve."""
from itertools import product

import pytest

from pbbase.rules.anti_split import continuous_lob


@pytest.mark.parametrize("fps,scale,side", list(product((15, 24, 30, 60), (.6, 1., 2.), ("A", "B"))))
def test_smooth_flight_with_both_opponents_up(fps, scale, side):
    players = [dict(court_ft=[x, y], box=[0, 0, scale*40, scale*120])
               for x in (4, 16) for y in ((0, 30) if side == "B" else (44, 14))]
    frames = {}
    for k in range(2*fps+1):
        t = (k-fps)/fps
        px = [scale*(340+50*t), scale*(65+310*(t+.05)**2)]
        frames[k] = dict(ball=dict(pixel=px, track_id=8), players=players, timestamp_s=k/fps)
    assert continuous_lob(frames, fps, side, fps)
    for change in ("cut", "coast", "switch", "toss", "pause", "receiver_back"):
        row = frames[fps].copy()
        row["ball"] = row["ball"].copy()
        if change == "cut":
            row["camera_cut"] = True
        elif change == "coast":
            row["ball"]["interpolated"] = True
        elif change == "switch":
            row["ball"]["track_id"] = 9
        elif change == "toss":
            row["ball"]["pixel"] = [scale*340, scale*145]
        elif change == "pause":
            row["timestamp_s"] += .5
        else:
            row["players"] = [*players[:-1], dict(court_ft=[15, 44 if side == "B" else 0])]
        assert not continuous_lob({**frames, fps: row}, fps, side, fps)
