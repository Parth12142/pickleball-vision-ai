import cv2
import numpy as np
import pytest

from pbbase.tracking.temporal_review import extend_track


def _sequence():
    images, stream = {}, []
    for i in range(24):
        img = np.zeros((60, 160), dtype=np.uint8)
        cv2.circle(img, (90, 31), 3, 255, -1)  # Fixed bright marking.
        xy = (10 + 5 * i, 25)
        if i < 19:
            cv2.circle(img, xy, 3, 220, -1)
        images[i] = img
        ball = {"pixel": xy, "track_id": 1} if 7 <= i <= 13 else None
        stream.append({"frame_idx": i, "ball": ball})
    return images, stream


@pytest.mark.parametrize("seed,direction", [(7, -1), (13, 1)])
def test_motion_proposals_do_not_fill_occlusions_or_modify_tracking(seed, direction):
    images, stream = _sequence()
    result = extend_track(images, stream, seed, direction, 30)
    assert len(result) >= 4
    for point in result:
        i = point["frame_idx"]
        assert i < 19 and stream[i]["ball"] is None
        assert np.allclose(point["pixel"], [10 + 5 * i, 25], atol=1)


def test_motion_rejects_cuts_and_mixed_anchor_ids():
    images, stream = _sequence()
    stream[15]["camera_cut"] = True
    assert not extend_track(images, stream, 13, 1, 30)
    stream[9]["ball"]["track_id"] = 3
    assert not extend_track(images, stream, 7, -1, 30)


def test_no_track_from_static_clutter():
    images, stream = _sequence()
    assert not extend_track(dict.fromkeys(images, images[13]), stream, 13, 1, 30)
