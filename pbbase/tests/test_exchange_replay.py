"""A lost ball can interrupt the track without ending the point."""

import cv2
import numpy as np
import pytest

from pbbase.rules import rally_restart
from pbbase.rules.exchange_replay import replay_return
from pbbase.rules.general_scoring import GROUPED_REVIEW_PREFIX, report_score_decisions


NET = ([(60, 180), (420, 180)], [(60, 130), (420, 130)])


def exchange(monkeypatch, *, case="", start=57):
    def ball(k):
        inbound = k > (20 + start) // 2
        delta = start - k if inbound else k - 20
        if delta > 8 or (delta > 0 and (case == "static" or (case == "one_leg" and inbound))):
            return None
        x = 260 - 5 * delta if inbound else 180 + 5 * delta
        y = (190 if case == "low" else 116) - 4 * delta
        return 480 - x if case == "mirrored" else x, y

    frames = {}
    for k in range(start + 31):
        far = 360 if case == "no_receiver" else 225
        frames[k] = {
            "frame_idx": k, "timestamp_s": k / 30,
            "players": [{"id": 1, "court_ft": [4, 32]}, {"id": 2, "court_ft": [14, 34]},
                        {"id": 3, "court_ft": [10, 7], "box": [far - 15, 51, far + 15, 122]}],
            "ball": None,
        }
        if k <= 20 or k >= start:
            frames[k]["ball"] = {"pixel": ball(k), "track_id": int(k >= start), "court_ft": [9, 28]}

    class Capture:
        def set(self, _, index):
            self.index = index
            return True

        def read(self):
            k = self.index
            self.index += 1
            if case == "truncated" and k >= 41:
                return False, None
            bg = 145 if case == "cut" and k >= 38 else 30
            img = np.full((260, 480, 3), bg, np.uint8)
            if (p := ball(k)) is not None:
                cv2.circle(img, p, 2, (40, 225, 200), -1)
            return True, img

        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", lambda _: Capture())
    monkeypatch.setattr(rally_restart, "net_projection", lambda _: NET)
    return frames


@pytest.mark.parametrize("case", [
    "return", "mirrored", "no_receiver", "truncated", "clock", "low", "cut", "static", "one_leg",
    "missing", "interpolated", "second_pass", "new_track", "new_id", "retreat", "no_path",
    "no_court", "one_miss", "coasting", "coasting_end", "miss_switch", "no_time", "duplicates",
])
def test_two_visible_flights_are_required_to_join_a_return(monkeypatch, case):
    frames = exchange(monkeypatch, case=case)
    if case == "clock":
        frames[38]["timestamp_s"] += 1
    if case == "missing":
        del frames[38]
    if case == "interpolated":
        frames[58]["ball"]["interpolated"] = True
    if case == "second_pass":
        frames[57]["ball"]["gap_redetected"] = True
    if case == "new_track":
        frames[57]["ball"]["track_id"] = 17
    if case == "new_id":
        frames[42]["players"][1]["id"] = 7
    if case in ("coasting", "one_miss", "miss_switch"):
        frames[42]["players"][0]["is_coasting"] = True
    if case == "coasting":
        frames[43]["players"][0]["is_coasting"] = True
    if case == "coasting_end":
        frames[57]["players"][0]["is_coasting"] = True
    if case == "miss_switch":
        frames[43]["players"][0]["id"] = 7
    if case == "retreat":
        for k in range(25, 58):
            frames[k]["players"][0]["court_ft"][1] = min(44, k + 8)
    if case == "no_time":
        for row in frames.values():
            del row["timestamp_s"]
    if case == "duplicates":
        frames[58]["ball"]["pixel"] = frames[57]["ball"]["pixel"]
    path = None if case == "no_path" else "video.mp4"
    actual = replay_return(path, frames, 20, 57, None if case == "no_court" else NET, 30)
    assert actual == (case in {"return", "mirrored", "no_time", "one_miss"})


@pytest.mark.parametrize("case", [
    "joined", "unknown", "net_guess", "legal", "serve_review", "early_guess", "known_fault", "other_out",
    "out", "bounce", "next_serve", "new_serve", "provisional", "confirmed", "verified", "unused",
    "passing_winner", "independent", "confident", "previously_joined", "actionable", "next_evidence",
])
def test_preserve_separate_decisions_and_group_only_unresolved_losses(monkeypatch, case):
    frames = exchange(monkeypatch)
    prev = {"rally_window": (0, 20), "frame_idx": 20, "winner_team": None, "fault_type": "REVIEW"}
    end = {"rally_window": (57, 80), "frame_idx": 80, "winner_team": None, "fault_type": "REVIEW",
           "reason": f"{GROUPED_REVIEW_PREFIX} f80 (window f57–80)"}
    starts, telem = {}, {"bounces": []}
    if case == "new_serve":
        starts[57] = "A"
    if case == "next_serve":
        prev["next_serve_frame"] = 57
    if case == "next_evidence":
        prev["next_serve"] = {"frame_idx": 57, "team": "B"}
    if case == "provisional":
        end["same_rally_review_frame"] = 55
    if case == "confirmed":
        prev["confirmed_out_landing"] = True
    if case in ("unknown", "legal", "serve_review"):
        prev["serve_landing"] = {"status": "wrong box" if case == "serve_review" else case}
    if case in ("early_guess", "net_guess", "other_out", "verified", "actionable"):
        prev["hypotheses"] = [{"frame_idx": 8 if case == "early_guess" else 20,
                              "reason": "OUT_OF_BOUNDS" if case == "other_out" else "NET_FAULT",
                              "actionable": case == "actionable",
                              "verified": case == "verified"}]
    if case == "confident":
        prev["confidence"] = 0.7
    if case == "known_fault":
        prev.update(winner_team="B", fault_type="NET_FAULT")
    if case in ("out", "bounce"):
        telem["bounces"].append({"frame_idx": 17, "court_ft": [7, -2 if case == "out" else 18]})
    if case in ("passing_winner", "independent"):
        end.update(winner_team="B", fault_type="UNRETURNED_WINNER", reason="UNRETURNED_WINNER",
                   observed_in_bounds=case == "passing_winner")
    if case == "previously_joined":
        prev["ball_gap"] = (3, 9)
    result = rally_restart.join_continuous_play([prev, end], telem, frames, starts, 30,
                                                None if case == "unused" else "video.mp4")
    if case in {"joined", "unknown", "net_guess", "legal", "passing_winner", "previously_joined"}:
        decision, = result
        assert decision["rally_window"] == (0, 80)
        assert decision["winner_team"] == end["winner_team"]
        if case == "previously_joined":
            assert report_score_decisions(result)[0]["ball_gaps"] == [(3, 9), (21, 56)]
        elif case != "passing_winner":
            assert decision["reason"] == f"{GROUPED_REVIEW_PREFIX} f80 (window f0–80)"
            assert decision["ball_gap"] == (21, 56)
    else:
        assert result == [prev, end]


@pytest.mark.parametrize("case", [
    "volley", "no_shot", "no_crossing", "interpolated", "track_switch", "setup", "no_video",
    "score", "cut", "backward", "short", "no_motion",
])
def test_short_middle_track_can_group_reviews_but_never_award_a_winner(monkeypatch, case):
    frames = exchange(monkeypatch, case=case, start=92)
    for j in range(5):
        frames[54+j]["ball"] = {
            "pixel": [215 if case == "no_motion" else 215 - j * 6, 150 - j * 6],
            "court_ft": [10, 27 if case == "no_crossing" else 27 - 2 * j],
            "track_id": 3 if case == "track_switch" and j == 2 else 2,
            "interpolated": case == "interpolated" and j == 1,
        }
    if case == "no_shot":
        frames[56]["ball"] = None
    if case == "backward":
        frames[56]["ball"]["pixel"][0] = 222
    if case == "setup":
        for k in range(20, 93):
            frames[k]["players"][1]["court_ft"][1] = 44
    path = None if case == "no_video" else "video.mp4"
    assert replay_return(path, frames, 20, 92 if case != "short" else 42, NET, 30,
                         pending=case != "score") == (case == "volley")


@pytest.mark.parametrize("case", [
    "return", "same_direction", "low", "uncertain", "player_change", "no_receiver", "no_ball",
    "no_crossing", "different_track", "late", "new_serve", "verified", "actionable",
])
def test_only_a_confirmed_baseline_return_can_resolve_a_weak_net_guess(monkeypatch, case):
    from pbbase.rules import basic_scoring

    frames = exchange(monkeypatch)
    for f, row in frames.items():
        row["ball"] = None
        row["players"][2]["court_ft"][1] = 9 if case == "no_receiver" else 1
        if case == "player_change" and f >= 30:
            row["players"][2]["id"] = 5
    for f in range(15, 20):
        frames[f]["ball"] = {
            "pixel": [235 - 2 * (f - 15), (120 if case == "low" else 104) + 3 * (f - 15)],
            "court_ft": [10, 14], "track_id": 1, "interpolated": case == "uncertain" and f == 16,
        }
    start = 51 if case == "late" else 48
    for i in range(10):
        frames[start+i]["ball"] = {
            "pixel": [(210 if case == "same_direction" else 243) + 3 * i, 87 + i * 7],
            "court_ft": [11, 14 if case == "no_crossing" else 12 + i * 2],
            "track_id": 3 if case == "different_track" and i == 2 else 2,
        }
    if case == "no_ball":
        frames[16]["ball"] = None
    if case == "new_serve":
        frames[40]["players"][1]["id"] = 7
    monkeypatch.setattr(basic_scoring, "net_projection", lambda _: NET)
    ending = {"frame_idx": 86, "winner_team": "B", "fault_type": "UNRETURNED_WINNER", "observed_in_bounds": True}
    guess = {"frame_idx": 20, "winner_team": "A", "reason": "NET_FAULT",
             "verified": case == "verified", "actionable": case == "actionable"}
    assert basic_scoring._conflicting_hypothesis(ending, guess, frames, {}, 30) == (case != "return")


@pytest.mark.parametrize("case", [
    "lift", "no_hitter", "wrong_side", "second_shot", "baseline", "too_long", "winner", "missing",
    "reverse", "static", "no_receiver", "too_low", "coasting",
])
def test_short_kitchen_lift_can_only_combine_two_pending_reviews(monkeypatch, case):
    start = 70 if case == "too_long" else 54
    frames = exchange(monkeypatch, start=start)
    for k, row in frames.items():
        row["ball"] = None
        row["players"][0]["box"] = [135, 144, 194, 237]
        if case == "no_receiver" and k == 39:
            row["players"].pop()
        if case == "baseline":
            row["players"][1]["court_ft"][1] = 43
    frames[20]["ball"] = {"pixel": [180, 169], "court_ft": [7, 31], "track_id": 1}
    frames[start]["ball"] = {"pixel": [192, 115], "court_ft": [9, 14], "track_id": 2}
    if case == "wrong_side":
        frames[start]["ball"]["court_ft"][1] = 32
    if case == "coasting":
        frames[start]["ball"]["interpolated"] = True
    if case == "no_hitter":
        frames[20]["players"][0].pop("box")

    class Capture:
        def set(self, _, f):
            self.f = f
            return True

        def read(self):
            k = self.f
            self.f += 1
            if case == "missing" and k == 40:
                return False, None
            image = np.zeros((260, 480, 3), np.uint8)
            y = 182 - (k - 20) * 4
            if case == "static":
                y = 133
            if case == "reverse":
                y = 260 - y
            if case != "too_low" or y >= 130:
                cv2.circle(image, (185, y), 2, (50, 235, 210), -1)
            if case == "second_shot":
                cv2.circle(image, (198, y), 2, (50, 235, 210), -1)
            return True, image

        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", lambda _: Capture())
    assert replay_return("clip.mp4", frames, 20, start, NET, 30, pending=case != "winner") == (case == "lift")


@pytest.mark.parametrize("case", [
    "drop", "incoming", "interpolated", "switch", "falling", "no_crossing", "late", "outside",
])
def test_baseline_bounce_requires_an_observed_opening_launch(monkeypatch, case):
    frames = exchange(monkeypatch)
    for k in range(14, 21):
        frames[k]["ball"]["court_ft"] = [7, 45 if case == "no_crossing" else 45 - (k - 14) * 5]
    if case == "incoming":
        frames[7]["ball"]["court_ft"] = [7, 12]
    if case == "interpolated":
        frames[14]["ball"]["interpolated"] = True
    if case == "switch":
        frames[18]["ball"]["track_id"] = 7
    if case == "falling":
        frames[15]["ball"]["pixel"] = [155, 180]
    telem = {"bounces": [{"frame_idx": 14, "court_ft": [-2 if case == "outside" else 7, 45]}]}
    previous = {"frame_idx": 20, "winner_team": None, "fault_type": "REVIEW",
                "rally_window": (3 if case == "late" else 0, 20)}
    end = {"frame_idx": 80, "winner_team": "B", "fault_type": "UNRETURNED_WINNER",
           "observed_in_bounds": True, "rally_window": (57, 80)}
    result = rally_restart.join_continuous_play([previous, end], telem, frames, {}, 30, "video.mp4")
    assert len(result) == (1 if case == "drop" else 2)
