from scripts.eval_scoring import measure_overlay
from scripts.probe_broadcast_overlay import score_changes


def test_overlay_increment_requires_two_reads_and_keeps_graphic_timestamp():
    reads = [
        (0, 0.0, (4, 6)), (6, 0.2, (4, 6)), (12, 0.4, (5, 6)),
        (18, 0.6, (4, 6)), (24, 0.8, (5, 6)), (30, 1.0, (5, 6)),
    ]
    assert score_changes(reads, ("A", "B")) == [
        {"frame_idx": 24, "timestamp_s": 0.8, "row": 1, "team": "A", "score": [5, 6]}
    ]


def test_overlay_point_reference_excludes_side_out_and_respects_lag():
    entry = {"starting_score": [0, 0], "starting_serving_team": "B",
             "starting_server_number": 2, "score_format": "doubles"}
    labels = [{"end_frame": f, "winner_team": "A", "reason": "NET_FAULT"} for f in (30, 180)]
    predictions = [{"frame_idx": 180, "winner_team": "A", "fault_type": "NET_FAULT"}]
    overlay = {"has_overlay": True, "fps": 30, "events": [{"frame_idx": 300, "team": "A"}]}
    assert measure_overlay(labels, entry, predictions, overlay) == (1, 1, 1, 1, 1, 1, 1)
    overlay["events"][0]["frame_idx"] = 301
    assert measure_overlay(labels, entry, predictions, overlay) == (1, 1, 0, 0, 0, 0, 0)
