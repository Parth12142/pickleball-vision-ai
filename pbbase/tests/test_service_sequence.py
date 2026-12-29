"""Exercise doubles service rotations without video, filenames or score overlays."""
from itertools import product

import pytest

from pbbase.feedback_store import ReviewFeedback
from pbbase.rules.general_scoring import inferred_timeline_events
from pbbase.rules.multipass_analyzer import MultiPassRallyAnalyzer
from pbbase.rules.rally_boundaries import refine_unresolved_windows
from pbbase.rules.score_timeline import apply_score_timeline
from pbbase.rules.service_sequence import detect_serves, link_unresolved_serves, reconcile_serves


def sequence(team, fps, outcome, stacked=False, gap=False, *, delay=0):
    """Generate two diagonal serves plus a loose ball between them."""
    other = "B" if team == "A" else "A"
    second = other if outcome == "side_out" else team
    server, partner, receiver, front = (71, 13, 47, 92)
    near = team == "A"

    def position(x, y):
        return [20-x, 44-y] if near else [x, y]

    def setup(index):
        if index and outcome == "side_out":
            return {server: (4, -2), partner: (14, 14), receiver: (16, 46), front: (6, 46)}
        sx, px = (5, 15) if not stacked else (7, 1)
        if index and outcome == "partner":
            sx, px = (5, 15) if not stacked else (19, 13)
        elif index:
            sx, px = 20-sx, 20-px
        return {server: (sx, -2), partner: (px, -2),
                receiver: (5 if index else 15, 46), front: (15 if index else 5, 30)}

    def observed(x, y):
        return dict(court_ft=position(x, y), pixel=[200+12*x, 90+6*y], track_id=7)

    frames = {}
    a, b = setup(0), setup(1)
    for i in range(8*fps):
        t = i/fps
        u = max(0., min(1., (t-2)/2.5))
        players = [dict(id=pid, court_ft=position(*[x+(y-x)*u for x, y in zip(a[pid], b[pid])]))
                   for pid in a]
        if outcome == "point":
            # Partners walk around each other when switching boxes.
            players[0]["court_ft"][1] += (-1 if near else 1)*4*(1-abs(2*u-1))
        row = frames[i] = dict(frame_idx=i, timestamp_s=t, players=players, ball=None)
        for idx, (strike, layout) in enumerate([(1, a), (6, b)]):
            if strike-.5 <= t <= strike+1:
                if gap and abs(t-strike) <= .08:
                    continue
                hitter = server if not idx or outcome == "point" else partner if outcome == "partner" else receiver
                x, y = layout[hitter]
                progress = max(0., t-strike)
                row["ball"] = observed(x+(20-2*x)*progress, y+(40 if y < 0 else -40)*progress)
        if 3*fps+delay <= i <= 4*fps+delay:
            depth = 25-24*((i-delay)/fps-3)
            row["ball"] = observed(10, depth if second == team else 44-depth)
        if row["ball"]:
            row["ball"].update(height_ft=2.2, confidence=.95)
    windows = [(fps, round(2.4*fps)), (3*fps+delay, 4*fps+delay), (6*fps, 8*fps-1)]
    return frames, windows


ROTATIONS = list(product(("A", "B"), (15, 24, 30, 60), ("point", "partner", "side_out"),
                         (False, True), (False, True)))


@pytest.mark.parametrize("side,fps,kind,stacked,gap", ROTATIONS)
def test_rally_rotation(side, fps, kind, stacked, gap):
    frames, windows = sequence(side, fps, kind, stacked, gap)
    kept, links, serving = reconcile_serves(windows, {}, frames, fps)
    assert serving == side
    assert kept == [windows[0], windows[2]]
    assert list(links) == [windows[0]]
    rows = [dict(rally_window=w, frame_idx=w[1], winner_team=None, reason="REVIEW") for w in kept]
    link_unresolved_serves(rows, links)
    number = 2 if kind == "side_out" else 1
    timeline = list(frames.values())
    first = apply_score_timeline(timeline, [0, 0], side, number, "doubles",
                                 inferred_timeline_events(rows))[0]
    assert first["state"] == {"point": "RALLY_ENDED_POINT", "partner": "RALLY_ENDED_SECOND_SERVER",
                              "side_out": "RALLY_ENDED_SIDE_OUT"}[kind]
    assert timeline[fps]["score_call"] == f"0-0-{number}"
    assert timeline[4*fps]["score_call"] == {"point": "1-0-1", "partner": "0-0-2", "side_out": "0-0-1"}[kind]
    assert (timeline[4*fps]["serving_team"] == side) == (kind != "side_out")


@pytest.mark.parametrize("side,fps,kind,stacked,gap", ROTATIONS)
def test_automatic_upload_without_predefined_windows(side, fps, kind, stacked, gap):
    # Delay the pickup past the tracking gap that normally creates a new
    # rally. The scorer gets no proposed boundaries, winners or serve IDs.
    frames, _ = sequence(side, fps, kind, stacked, gap, delay=int(.26*fps))
    stream = list(frames.values())
    data = dict(telemetry_stream=stream, court=dict(calibrated=True), fps=fps,
                total_frames_processed=len(stream), bounces=[], contact_timeline=[])
    result = MultiPassRallyAnalyzer().analyze(
        data, automatic_doubles=True, review_feedback=ReviewFeedback([], {}, {}, 0))
    assert result["serving_team"] == side
    assert len(result["decisions"]) == 2
    number = 2 if kind == "side_out" else 1
    audit = apply_score_timeline(stream, [0, 0], side, number, "doubles",
                                 inferred_timeline_events(result["decisions"]))
    assert audit[0]["state"] == {"point": "RALLY_ENDED_POINT", "partner": "RALLY_ENDED_SECOND_SERVER",
                                 "side_out": "RALLY_ENDED_SIDE_OUT"}[kind]
    assert stream[5*fps]["score_call"] == {"point": "1-0-1", "partner": "0-0-2", "side_out": "0-0-1"}[kind]
    # The second rally is cut off after the serve. No fabricated final point.
    assert audit[1]["winner_team"] is None


@pytest.mark.parametrize("block", ["cut", "clock", "missing", "outbound", "third_serve"])
def test_preserve_unexplained_intervals(block):
    frames, windows = sequence("A", 30, "point")
    starts = {}
    if block == "cut":
        frames[95]["camera_cut"] = True
    if block == "clock":
        frames[100]["timestamp_s"] += 2
    if block == "missing":
        del frames[105]
    if block == "outbound":
        for k in range(90, 121):
            frames[k]["ball"]["court_ft"][1] = 43-(k-90)
    if block == "third_serve":
        starts[90] = "B"
    kept, links, _ = reconcile_serves(windows, starts, frames, 30)
    assert kept == windows and not links


def test_straight_flight_counts_as_a_serve():
    frames, windows = sequence("A", 30, "point")
    for k in range(180, 211):
        frames[k]["ball"]["court_ft"][0] = 5
    kept, links, _ = reconcile_serves(windows, {}, frames, 30)
    assert kept == [windows[0], windows[2]]
    assert links[windows[0]]["next_serve"]["verified_flight"]


def test_settled_serve_splits_one_continuous_track():
    frames, windows = sequence("B", 30, "point")
    for i in range(121, 166):
        frames[i]["ball"] = dict(pixel=[380, 80], court_ft=[15, -2])
    kept, links, side = reconcile_serves([(30, 239)], {}, frames, 30)
    assert len(kept) == 2 and kept[0][1] < kept[1][0] and side == "B"
    assert kept[0] in links


@pytest.mark.parametrize("source", ["manual", "reviewed"])
def test_user_decisions_are_never_replaced(source):
    frames, windows = sequence("B", 30, "point")
    _, links, _ = reconcile_serves(windows, {}, frames, 30)
    row = dict(frame_idx=50, rally_window=windows[0], winner_team=None, source=source)
    original = row.copy()
    link_unresolved_serves([row], links)
    assert row == original


def test_no_setup_without_four_visible_players():
    frames, _ = sequence("B", 30, "point")
    for row in frames.values():
        row["players"][-1]["is_coasting"] = True
    assert not detect_serves(frames, 30)


@pytest.mark.parametrize("earlier_flight", [False, True])
def test_review_starts_at_measured_serve_after_baseline_handling(earlier_flight):
    frames, windows = sequence("B", 30, "point")
    serve = detect_serves(frames, 30)[0]
    start, end = 0, windows[0][1]
    if earlier_flight:
        frames[6]["ball"] = dict(pixel=[410, 290], court_ft=[10, 26])
    telem = dict(telemetry_stream=list(frames.values()), court=dict(calibrated=True),
                 bounces=[], contact_timeline=[])
    row = dict(frame_idx=end, rally_window=(start, end), winner_team=None, fault_type="REVIEW")
    refine_unresolved_windows([row], telem, frames, 30)
    assert row["rally_window"] == (start if earlier_flight else serve.frame, end)
    assert row["winner_team"] is None and row["frame_idx"] == end
    assert row.get("tracking_window") == (None if earlier_flight else (start, end))
