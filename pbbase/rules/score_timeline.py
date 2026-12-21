"""Frame-aligned score progression for reviewed or inferred rally outcomes."""
from typing import Any, Dict, List, Optional

from pbbase.rules.match_consistency import infer_outcome_from_next_serve

NO_RALLY_LABEL = "No rally"
UNKNOWN_START_REASON = "REVIEW: starting score or serve is unknown"


def visible_score_call(rule):
    if rule.get('score_unverified') and not rule.get('score_pending_review'):
        return 'SCORE REVIEW'
    return rule.get('score_call', 'SCORE REVIEW')


def apply_score_timeline(frame_rules: List[Dict[str, Any]], starting_score: List[int],
                         serving_team: str, server_number: Optional[int],
                         scoring: str, events: List[Dict[str, Any]],
                         highlight_frames: int = 45, *, no_rally: bool = False) -> List[Dict[str, Any]]:
    """Apply supported results provisionally while unresolved calls wait for review.

    Teams A/B are fixed camera sides. Each event contains a frame_idx and a
    winner_team (A, B, or null). The source field distinguishes review from
    perception. This does not attempt to segment rallies or determine winners.
    """
    if scoring not in ('doubles', 'singles', 'rally'):
        raise ValueError('scoring must be doubles, singles, or rally')
    if (len(starting_score) != 2 or any(not isinstance(s, int) or isinstance(s, bool) or s < 0 for s in starting_score)):
        raise ValueError('starting score must contain two non-negative integers')
    if serving_team not in ('A', 'B'):
        raise ValueError('a starting serving team is required')
    if scoring == 'doubles' and server_number not in (1, 2):
        raise ValueError('doubles scoring requires server number 1 or 2')
    if not frame_rules:
        return []
    first, last = int(frame_rules[0]['frame_idx']), int(frame_rules[-1]['frame_idx'])
    prev = first - 1
    for event in events:
        frame, winner = event.get('frame_idx'), event.get('winner_team')
        if not isinstance(frame, int) or isinstance(frame, bool) or not first <= frame <= last or frame <= prev:
            raise ValueError('rally event frames must be unique, increasing, and inside the clip')
        if winner not in ('A', 'B', None):
            raise ValueError('winner_team must be A, B, or null')
        prev = frame

    score = list(starting_score)
    serving = serving_team
    number = server_number if scoring == 'doubles' else None
    event_index = 0
    uncertain = False
    known_start = not any(str(event.get('reason', '')).startswith(UNKNOWN_START_REASON) for event in events)
    estimated = False
    last_state = 'RALLY_LIVE'
    last_call = None
    last_event_frame: Optional[int] = None
    audit: List[Dict[str, Any]] = []
    resolved_frames = set()
    for rule in frame_rules:
        fi = int(rule['frame_idx'])
        while event_index < len(events) and events[event_index]['frame_idx'] <= fi:
            ev = events[event_index]
            if ev.get('same_rally_review_frame') in resolved_frames:
                audit.append({**ev, 'before': None, 'after': None,
                              'state': 'RALLY_SUPERSEDED_BY_REVIEW'})
                event_index += 1
                continue
            last_event_frame = ev['frame_idx']
            winner = ev.get('winner_team')
            estimated = estimated or ev.get('source') == 'inferred'
            observed_server = ev.get('serve_team')
            next_serve = ev.get('next_serve')
            if (winner is None and scoring in ('doubles', 'singles') and known_start and not uncertain
                    and not ev.get('rule_review_required') and ev.get('same_rally_review_frame') is None
                    and ev.get('source') == 'inferred' and observed_server == serving
                    and isinstance(next_serve, dict) and (scoring == 'doubles' or not next_serve.get('tracked_doubles'))):
                next_frame = next_serve.get('frame_idx')
                if (type(next_frame) is int and ev['frame_idx'] < next_frame <= last
                        and (event_index+1 == len(events) or events[event_index+1]['frame_idx'] >= next_frame)):
                    inferred = infer_outcome_from_next_serve(
                        scoring,
                        serving,
                        number,
                        next_serve,
                        serve_formation=ev.get('serve_formation'),
                    )
                    if inferred is not None:
                        winner, inferred_reason = inferred
                        ev = {**ev, 'winner_team': winner, 'inferred_from_next_serve': True,
                              'review_reason': ev.get('reason', 'REVIEW'),
                              'reason': inferred_reason}
            if (winner is not None and scoring != 'rally' and ev.get('source') == 'inferred'
                    and observed_server in ('A', 'B') and observed_server != serving):
                winner = None
                ev = {**ev, 'winner_team': None,
                      'reason': f'REVIEW: Team {observed_server} served but Team {serving} was due to serve'}
            before = {'score': score.copy(), 'serving_team': serving, 'server_number': number}
            if winner is None or not known_start:
                uncertain = True
                last_state = 'RALLY_REVIEW'
            elif scoring == 'rally':
                score[0 if winner == 'A' else 1] += 1
                serving = winner
                last_state = 'RALLY_ENDED_POINT'
            elif winner == serving:
                score[0 if winner == 'A' else 1] += 1
                last_state = 'RALLY_ENDED_POINT'
            elif scoring == 'doubles' and number == 1:
                number = 2
                last_state = 'RALLY_ENDED_SECOND_SERVER'
            else:
                serving = winner
                number = 1 if scoring == 'doubles' else None
                last_state = 'RALLY_ENDED_SIDE_OUT'
            if winner is not None and known_start:
                resolved_frames.add(ev['frame_idx'])
            last_call = (winner, ev.get('reason')) if winner is not None and known_start else None
            audit.append({**ev, 'before': before, 'after': None if winner is None or not known_start else {
                'score': score.copy(), 'serving_team': serving, 'server_number': number},
                'state': last_state, 'provisional': uncertain and known_start and winner is not None})
            event_index += 1
        if known_start and last_event_frame is not None and fi - last_event_frame >= max(1, highlight_frames):
            last_state = 'RALLY_LIVE'
            last_call = None
        call = f"{score[0 if serving == 'A' else 1]}-{score[1 if serving == 'A' else 0]}"
        if number is not None:
            call += f'-{number}'
        rule.pop('rally_score', None)
        rule.pop('rally_winner', None)
        rule.pop('score_event', None)
        if last_call is not None:
            rule['score_event'] = last_call
        rule.update(score_a=score[0], score_b=score[1], serving_team=serving,
                    receiving_team='B' if serving == 'A' else 'A', server_number=number,
                    score_call=NO_RALLY_LABEL if no_rally else call, score_unverified=uncertain,
                    score_pending_review=uncertain and known_start,
                    score_estimated=estimated, rally_state=last_state)
    return audit


def apply_observed_score_timeline(frame_rules: List[Dict[str, Any]],
                                  snapshots: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Display reviewed source scores without guessing the serving team or number."""
    if not frame_rules:
        return []
    first = int(frame_rules[0]['frame_idx'])
    last = int(frame_rules[-1]['frame_idx'])
    previous = first - 1
    for item in snapshots:
        frame, score = item.get('frame_idx'), item.get('score')
        if not isinstance(frame, int) or isinstance(frame, bool) or frame <= previous or not first <= frame <= last:
            raise ValueError('snapshot frames must be unique, increasing, and inside the clip')
        if not isinstance(score, list) or len(score) != 2 or any(
                not isinstance(n, int) or isinstance(n, bool) or n < 0 for n in score):
            raise ValueError('snapshot score must contain two non-negative integers')
        previous = frame
    i = 0
    score = None
    for rule in frame_rules:
        while i < len(snapshots) and snapshots[i]['frame_idx'] <= int(rule['frame_idx']):
            score = snapshots[i]['score'].copy()
            i += 1
        rule.pop('rally_winner', None)
        rule.update(rally_score=score.copy() if score is not None else None,
                    score_unverified=True, score_pending_review=False,
                    score_source='reviewed_broadcast' if score is not None else None,
                    two_bounce_verified=False, rally_state='RALLY_LIVE')
    return [{'frame_idx': s['frame_idx'], 'score': s['score'].copy(),
             'source': 'reviewed_broadcast'} for s in snapshots]


def sync_multi_rally_two_bounce(
    frame_rules: List[Dict[str, Any]],
    bounces: List[Dict[str, Any]],
    audit: List[Dict[str, Any]],
) -> None:
    """Reset and replay 2-Bounce progress pips cleanly across every rally in multi-rally clips.

    Leaves single-rally clips untouched; in multi-rally clips, resets pips to 0
    after each rally ending and increments 0 -> 1 -> 2 on the receiving-side serve
    bounce followed by the serving-side return bounce of the next rally.
    """
    end_frames = sorted({
        int(ev["frame_idx"])
        for ev in audit
        if ev.get("winner_team") is not None or ev.get("state") == "RALLY_REVIEW"
    })
    if len(end_frames) < 2 or not frame_rules:
        return

    in_bounces = sorted(
        (
            (int(b["frame_idx"]), "A" if float(b["court_ft"][1]) >= 22.0 else "B")
            for b in bounces
            if b.get("is_ground_bounce", True)
            and b.get("court_ft")
            and -0.6 <= float(b["court_ft"][0]) <= 20.6
            and -0.6 <= float(b["court_ft"][1]) <= 44.6
        ),
        key=lambda item: item[0],
    )

    first_end = end_frames[0]
    b_idx = 0
    while b_idx < len(in_bounces) and in_bounces[b_idx][0] <= first_end:
        b_idx += 1

    end_ptr = 0
    tb_count = 0
    rally_active = False
    for rule in frame_rules:
        fi = int(rule["frame_idx"])
        if fi <= first_end:
            continue
        while end_ptr < len(end_frames) and fi > end_frames[end_ptr]:
            tb_count = 0
            rally_active = True
            end_ptr += 1
        if not rally_active:
            continue
        srv_team = rule.get("serving_team")
        recv_team = "B" if srv_team == "A" else "A"
        while b_idx < len(in_bounces) and in_bounces[b_idx][0] <= fi:
            _, b_side = in_bounces[b_idx]
            if tb_count == 0 and b_side == recv_team:
                tb_count = 1
            elif tb_count == 1 and b_side == srv_team:
                tb_count = 2
            b_idx += 1
        rule["two_bounce_count"] = tb_count
        if not rule.get("score_unverified"):
            rule["two_bounce_verified"] = True
