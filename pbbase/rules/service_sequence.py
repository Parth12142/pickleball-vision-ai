"""Doubles serve evidence from the court, independent of any score or saved review."""

from collections import Counter
from dataclasses import dataclass
from math import dist
from statistics import median

from pbbase.court.homography import CourtGeometry as Court
from pbbase.rules.match_consistency import service_box_for_position
from pbbase.tracking.bounce_crops import direct
from pbbase.tracking.timing import sample_time


@dataclass(frozen=True)
class Serve:
    frame: int
    arrival: int
    team: str
    box: str | None
    server: int
    receiver: int
    setup: int


def _depth(y, team):
    """Distance from the serving baseline in the direction of play."""
    return y if team == "B" else Court.LENGTH_FT - y


def _players(row):
    return {p["id"]: p["court_ft"] for p in row.get("players", ())
            if p.get("id") is not None and p.get("court_ft") and not p.get("is_coasting")}


def _formation(row, team, origin_x):
    players = _players(row)
    if len(players) != 4:
        return None
    depth = sorted((_depth(xy[1], team), pid) for pid, xy in players.items())
    if (max(abs(y) for y, _ in depth[:2]) > 8
            or abs(depth[-1][0] - Court.LENGTH_FT) > 8
            or abs(depth[2][0] - Court.NET_Y_FT - Court.NVZ_DEPTH_FT) > 6
            or depth[-1][0] - depth[2][0] < 5):
        return None
    receiver = depth[-1][1]
    # When partners stack in the same lane, require a clear match to the
    # measured horizontal position of the ball at release.
    servers = sorted((abs(players[pid][0]-origin_x), pid) for _, pid in depth[:2])
    if servers[0][0] < 4 and servers[1][0] - servers[0][0] > 1.5:
        server = servers[0][1]
        return service_box_for_position(team, players[server][0]), server, receiver


def _unbroken(frames, start, end, fps):
    prev = None
    for f in range(start, end+1):
        row = frames.get(f)
        if (not row or row.get("camera_cut") or row.get("discontinuity")
                or row.get("missing_rally") or row.get("court_visible") is False):
            return False
        now = sample_time(row, f, fps)
        if prev is not None and not 0 < now-prev <= 3/fps:
            return False
        prev = now
    return True


def _flight(frames, points, i, team, fps, first_frame):
    """Trace a receiving-side arrival back to the baseline, allowing short losses."""
    arrival, (x, _) = points[i]
    if not 0 <= x <= Court.WIDTH_FT:
        return None
    over_net = False
    baseline = []
    for j in range(i-1, -1, -1):
        f, (u, y) = points[j]
        if arrival-f > 1.6*fps or points[j+1][0]-f > .45*fps:
            break
        depth = _depth(y, team)
        if depth < Court.NET_Y_FT-2:
            over_net = True
        elif over_net and depth > Court.NET_Y_FT+3:
            break
        if (-9 <= depth <= 8 and -2 <= u <= Court.WIDTH_FT + 2
                and arrival-f >= .22*fps and i-j >= 3):
            baseline.append(f)
        if baseline and baseline[0]-f >= .18*fps:
            break
    if not baseline:
        return None
    launch = baseline[-1]
    first = max(first_frame, launch-round(.65*fps))
    last = min(arrival, launch+round(.16*fps))
    if not _unbroken(frames, first, arrival, fps):
        return None
    origin_x = median(frames[k]["ball"]["court_ft"][0] for k in baseline)
    samples = [(f, _formation(frames[f], team, origin_x)) for f in range(first, last+1)]
    votes = Counter(form for _, form in samples if form)
    if not votes:
        return None
    form, count = votes.most_common(1)[0]
    matches = [f for f, v in samples if v == form]
    if (count < max(3, round(.24*fps)) or count < .55*len(samples)
            or matches[-1] < launch-.25*fps):
        return None
    box, server, receiver = form
    # The pose during a baseline return can look like a serve for an instant.
    # Both baseline players must have been set before the outbound flight.
    a, b = _players(frames[matches[0]]), _players(frames[matches[-1]])
    if (dist(a[receiver], b[receiver]) > 4 or dist(a[server], b[server]) > 6
            or not any(dist(frames[f]["ball"]["court_ft"], b[server]) < 6 for f in baseline)):
        return None
    return Serve(launch, arrival, team, box, server, receiver, matches[0])


def detect_serves(frames, fps):
    """Find serves across the entire clip, before grouping ball tracks into rallies."""
    if not frames or fps <= 0:
        return []
    first_frame = min(frames)
    points = [(k, r["ball"]["court_ft"]) for k, r in sorted(frames.items())
              if direct(r) and r["ball"].get("court_ft")]
    serves = []
    for i, (k, (_, y)) in enumerate(points):
        if i < 3 or (serves and k-serves[-1].arrival < fps):
            continue
        team = "A" if y < Court.NET_Y_FT else "B"
        if not Court.NET_Y_FT + 9 <= _depth(y, team) <= Court.LENGTH_FT+2:
            continue
        if not 0 < k-points[i-1][0] <= .20*fps or _depth(points[i-1][1][1], team) >= _depth(y, team):
            continue
        serve = _flight(frames, points, i, team, fps, first_frame)
        if serve and (not serves or serve.setup > serves[-1].arrival):
            serves.append(serve)
    return serves


def _preparation(frames, start, end, serve, fps, *, baseline_only=False):
    """Require baseline handling or one delivery *to* the new serving pair.

    A net miss on a serve is still a rally. Never discard a fragment showing
    an outbound approach to the net, a second crossing, or a fresh attack.
    """
    if start > end or end >= serve.frame:
        return False
    points = [(k, _depth(xy[1], serve.team)) for k in range(start, end+1)
              if direct(frames[k]) and (xy := frames[k]["ball"].get("court_ft"))]
    if len(points) < 3 or len(points) > 12*fps:
        return False
    if all(y < 9 for _, y in points):
        return True
    if baseline_only:
        return False
    if points[0][1] > Court.LENGTH_FT-8:
        # A ball launched from the other baseline could itself be a serve.
        p = _players(frames[start])
        if len(p) != 4 or any(_depth(xy[1], serve.team) >= Court.LENGTH_FT-8 for xy in p.values()):
            return False
    if min(y for _, y in points[-max(3, round(.25*fps)):]) > 7:
        return False
    # A short vertical dribble can have a noisy ground projection. Demand
    # forward progress back to the baseline once past the net.
    closest = Court.LENGTH_FT + 10
    for _, y in points:
        if y > 10 and y-closest > 5:
            return False
        closest = min(closest, y)
    return True


def serve_after_baseline_setup(window, serves, frames, fps):
    """Find a measured serve after a window that begins with baseline handling."""
    start, end = window
    for serve in serves:
        if not start < serve.frame < serve.arrival <= end:
            continue
        delay = sample_time(frames[serve.frame], serve.frame, fps) - sample_time(frames[start], start, fps)
        if (delay >= 0.5 and _unbroken(frames, start, serve.arrival, fps)
                and _preparation(frames, start, serve.frame - 1, serve, fps, baseline_only=True)):
            return serve.frame
    return None


def _reset_start(frames, serve, fps):
    """Earliest frame of a settled setup, stopping at an incoming flight."""
    first = serve.setup
    for k in range(serve.setup-1, max(serve.frame-round(8*fps), -1), -1):
        row = frames.get(k)
        if not row or row.get("camera_cut") or row.get("court_visible") is False:
            break
        players = _players(row)
        if serve.server not in players or serve.receiver not in players:
            break
        if (_depth(players[serve.server][1], serve.team) > 6
                or _depth(players[serve.receiver][1], serve.team) < Court.LENGTH_FT-6):
            break
        if direct(row) and (xy := row["ball"].get("court_ft")) and _depth(xy[1], serve.team) > 9:
            break
        first = k
    return first


def _link(frames, previous, current, end, fps, *, use_serve_positions):
    """Retain independent evidence for the rules engine to interpret."""
    if (current.frame-end < .3*fps or current.frame-end > 25*fps
            or not _unbroken(frames, previous.frame, current.frame, fps)):
        return None
    if previous.team == current.team:
        if use_serve_positions and (not previous.box or not current.box or previous.box == current.box):
            return None
        # Neither a reused track ID after a loss nor an impossible jump
        # should turn a partner taking over into a point.
        last = previous.frame
        xy = None
        for k in range(previous.frame, current.frame+1):
            pos = _players(frames[k]).get(previous.server)
            if k-last > .25*fps:
                return None
            if pos is not None:
                if (_depth(pos[1], previous.team) >= Court.NET_Y_FT
                        or (xy and dist(xy, pos) > max(4, 25*(k-last)/fps))):
                    return None
                last, xy = k, pos

    def formation(serve):
        return dict(team=serve.team, server_id=serve.server, box=serve.box)

    return dict(next_serve=dict(frame_idx=current.frame, team=current.team, tracked_doubles=True, verified_flight=True),
                serve_formation=dict(current=formation(previous), next=formation(current)))


def reconcile_serves(windows, starts, frames, fps, *, use_serve_positions=True):
    """Associate real serves and rallies before classifying any rally winner.

    Ball tracking can stop during a pickup, creating several short tracks,
    or stay continuous through the next serve. Only change boundaries when
    a measured flight and the four-player setup agree.
    """
    if not windows:
        return windows, {}, None
    serves = detect_serves(frames, fps)
    if not serves:
        return windows, {}, None

    groups = []
    links = {}
    for start, end in windows:
        launches = [s for s in serves if start <= s.arrival <= end and s.frame >= start-.35*fps]
        if start in starts and launches and launches[0].team != starts[start]:
            launches = []
        anchor = None
        for s in launches:
            if s.frame <= start+fps:
                anchor = s
                continue
            reset = _reset_start(frames, s, fps)
            if (s.frame-reset < .65*fps or not _unbroken(frames, start, s.frame, fps)):
                continue
            if start not in starts and _preparation(frames, start, s.frame-1, s, fps):
                # Keep established single-rally timing when the group
                # already consists entirely of a server and their toss.
                if groups and groups[-1][2] and s.frame-start > 2*fps:
                    start = s.frame
                anchor = s
            elif (anchor and reset-anchor.arrival > fps and reset-start > 2*fps
                  and _preparation(frames, reset, s.frame-1, s, fps)):
                groups.append((start, reset-1, anchor))
                start, anchor = s.frame, s
        groups.append((start, end, anchor))

    retained = []
    prev = None
    pending_start = 0
    for start, end, anchor in groups:
        if anchor:
            pending = retained[pending_start:]
            lower = prev[1] if prev else (pending[0][0] if pending else start)
            if (pending and anchor.frame-lower <= 25*fps
                    and _unbroken(frames, lower, anchor.frame, fps)
                    and all(a not in starts and _preparation(frames, a, b, anchor, fps)
                            for a, b in pending)):
                del retained[-len(pending):]
            if prev and retained[-1] == prev[:2]:
                evidence = _link(frames, prev[2], anchor, prev[1], fps, use_serve_positions=use_serve_positions)
                if evidence:
                    links[prev[:2]] = evidence
            prev = (start, end, anchor)
            pending_start = len(retained) + 1
        retained.append((start, end))
    opening = next((s.team for a, b, s in groups if (a, b) == retained[0] and s), None)
    return retained, links, opening


def link_unresolved_serves(decisions, links):
    """Use supporting serve evidence only after terminal and rule checks."""
    for window, evidence in links.items():
        rows = [r for r in decisions if tuple(r.get("rally_window") or ()) == window]
        if len(rows) != 1:
            continue
        row = rows[0]
        current = evidence["serve_formation"]["current"]
        following = evidence["next_serve"]
        existing = row.get("next_serve")
        if (row.get("winner_team") or row.get("source") in ("manual", "reviewed")
                or row.get("same_rally_review_frame") is not None or row.get("close_landing")
                or row.get("competing_out_landing") or row.get("serve_team") not in (None, current["team"])
                or any(window[0] <= other["frame_idx"] <= window[1] for other in decisions if other is not row)):
            continue
        if existing and (existing.get("team") != following["team"]
                         or type(existing.get("frame_idx")) is not int or existing["frame_idx"] <= window[1]):
            continue
        if row.get("rule_review_required"):
            checks = row.get("rule_checks") or []
            if (len(checks) != 1 or checks[0].get("rule") != "serve_box"
                    or not checks[0].get("allow_source_replay")):
                continue
            # Resolve the outcome at the last observation of play. The
            # unconfirmed service bounce remains visible in the audit.
            row.pop("rule_review_required")
        if not existing or not (existing.get("tracked_doubles") or existing.get("tracked_formation")):
            row.update(evidence)
        row.update(frame_idx=window[1], serve_frame=row.get("serve_frame", window[0]), serve_team=current["team"])


def mark_service_resets(decisions, links):
    """Preserve a verified change of serving team even if a fault stays disputed.

    A rule review can block assigning the winner at the preceding rally. The
    observed serve is still useful from its own frame onward. Never transfer a
    reset across a cut, another rally or a conflicting human decision.
    """
    for (start, end), proof in links.items():
        serve = proof.get("next_serve") or {}
        pair = proof.get("serve_formation") or {}
        current, following = pair.get("current") or {}, pair.get("next") or {}
        team = current.get("team")
        other, frame = following.get("team"), serve.get("frame_idx")
        if (not serve.get("verified_flight") or type(frame) is not int or frame <= end
                or team not in ("A", "B") or other != ("B" if team == "A" else "A")
                or serve.get("team") != other):
            continue
        rows = [row for row in decisions if start <= row["frame_idx"] < frame]
        if len(rows) != 1:
            continue
        row = rows[0]
        if (row.get("source") in ("manual", "reviewed") or row.get("winner_team")
                or row.get("same_rally_review_frame") is not None
                or row.get("serve_team") not in (None, team)
                or tuple(row.get("tracking_window") or row.get("rally_window") or ()) != (start, end)
                or (row.get("next_serve") or {}).get("team") not in (None, other)):
            continue
        row["service_reset"] = dict(frame_idx=frame, previous=team, team=other)
