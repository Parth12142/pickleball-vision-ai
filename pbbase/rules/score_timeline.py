"""Frame-aligned score progression for reviewed or inferred rally outcomes."""
from typing import Any, Dict, List, Optional

from pbbase.rules.match_consistency import infer_outcome_from_next_serve
from pbbase.rules.player_serve_scoring import infer_scoreboard_transition

NO_RALLY_LABEL = "No rally"
UNKNOWN_START_REASON = "REVIEW: starting score or serve is unknown"


def visible_score_call(rule):
    if rule.get('score_unverified') and not rule.get('score_pending_review'):
        return 'SCORE REVIEW'
    return rule.get('score_call', 'SCORE REVIEW')


def apply_score_timeline(frame_rules: List[Dict[str, Any]], starting_score: List[int],
                         serving_team: str, server_number: Optional[int],
                         scoring: str, events: List[Dict[str, Any]],
                         highlight_frames: int = 45, *, no_rally: bool = False,
                         allow_server_calibration: bool = True,
                         use_serve_positions: bool = True) -> List[Dict[str, Any]]:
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
    number_locked = (not allow_server_calibration) or scoring != 'doubles'
    event_index = 0
    uncertain = False
    known_start = not any(str(event.get('reason', '')).startswith(UNKNOWN_START_REASON) for event in events)
    estimated = False
    last_state = 'RALLY_LIVE'
    last_call = None
    last_event_frame: Optional[int] = None
    audit: List[Dict[str, Any]] = []
    pending_reset = None
    resolved_frames = set()
    for rule in frame_rules:
        fi = int(rule['frame_idx'])
        if pending_reset and fi >= pending_reset["frame_idx"]:
            serving, number = pending_reset["team"], 1
            audit[-1]["service_restored"] = True
            pending_reset = None
        while event_index < len(events) and events[event_index]['frame_idx'] <= fi:
            ev = events[event_index]
            if ev.get('same_rally_review_frame') in resolved_frames:
                audit.append({**ev, 'before': None, 'after': None,
                              'state': 'RALLY_SUPERSEDED_BY_REVIEW'})
                event_index += 1
                continue
            last_event_frame = ev['frame_idx']
            winner = ev.get('winner_team')
            before = {'score': score.copy(), 'serving_team': serving, 'server_number': number}
            estimated = estimated or ev.get('source') == 'inferred'
            observed_server = ev.get('serve_team')
            next_serve = ev.get('next_serve')
            if not use_serve_positions:
                # In Clip Lab, rely on the entered opening and rally results.
                # Stacking and partner movements do not establish a point,
                # replay, server switch or change of possession.
                if event_index == 0:
                    observed_server = serving
                if (winner is not None or not isinstance(next_serve, dict)
                        or next_serve.get('tracked_formation') or not next_serve.get('verified_flight')):
                    next_serve = None
            is_formation = isinstance(next_serve, dict) and bool(next_serve.get('tracked_formation'))
            is_let_replay = False

            if (is_formation and scoring in ('doubles', 'singles') and known_start
                    and ev.get('same_rally_review_frame') is None
                    and ev.get('source') == 'inferred'):
                next_frame = next_serve.get('frame_idx')
                sf = ev.get('serve_formation') or {}
                curr_setup = sf.get('current')
                next_setup = sf.get('next')
                next_ok = (
                    type(next_frame) is int
                    and ev['frame_idx'] < next_frame <= last
                    and (event_index + 1 == len(events)
                         or next_serve.get('tail_formation')
                         or events[event_index + 1]['frame_idx'] >= next_frame)
                )
                eff_srv_team = observed_server if (uncertain and observed_server in ('A', 'B')) else serving
                if (next_ok and isinstance(curr_setup, dict) and isinstance(next_setup, dict)
                        and curr_setup.get('team') == eff_srv_team
                        and (uncertain or observed_server in (None, serving))):
                    trans = infer_scoreboard_transition(
                        curr_setup,
                        next_setup,
                        scoring=scoring,
                        server_number=number,
                        id_continuity=next_serve.get('continuity'),
                        allow_self_calibrate=(not number_locked),
                    )
                    if trans is not None:
                        tkind = trans['transition_kind']
                        cal_num = trans.get('calibrated_prev_server_number')
                        if tkind == 'LET_REPLAY':
                            is_let_replay = True
                            winner = None
                            ev = {
                                **ev,
                                'winner_team': None,
                                'inferred_from_next_serve': True,
                                'transition_kind': 'LET_REPLAY',
                                'review_reason': ev.get('reason', 'REVIEW'),
                                'reason': trans['reason'],
                            }
                            ev.pop('rule_review_required', None)
                        elif winner is None:
                            winner = trans['winner_team']
                            if cal_num in (1, 2) and number != cal_num:
                                ev = {**ev, 'server_number_calibrated_from': number}
                                number = cal_num
                                number_locked = True
                            ev = {
                                **ev,
                                'winner_team': winner,
                                'inferred_from_next_serve': True,
                                'transition_kind': tkind,
                                'review_reason': ev.get('reason', 'REVIEW'),
                                'reason': trans['reason'],
                            }
                            ev.pop('rule_review_required', None)
                        elif winner == trans['winner_team']:
                            if cal_num in (1, 2) and number != cal_num:
                                ev = {**ev, 'server_number_calibrated_from': number}
                                number = cal_num
                                number_locked = True
                            ev = {**ev, 'confirmed_by_next_serve': True, 'transition_kind': tkind}
                        else:
                            # Option A (approved): verified player next-serve formation overrides
                            # a disagreeing inferred ball-fault call for scoreboard progression.
                            prev_w = winner
                            prev_r = ev.get('reason')
                            winner = trans['winner_team']
                            if cal_num in (1, 2) and number != cal_num:
                                ev = {**ev, 'server_number_calibrated_from': number}
                                number = cal_num
                                number_locked = True
                            ev = {
                                **ev,
                                'winner_team': winner,
                                'inferred_from_next_serve': True,
                                'overridden_by_next_serve': True,
                                'previous_inferred_winner': prev_w,
                                'previous_inferred_reason': prev_r,
                                'transition_kind': tkind,
                                'review_reason': prev_r or 'REVIEW',
                                'reason': trans['reason'],
                            }
                            ev.pop('rule_review_required', None)

            checking = (not is_formation) and winner is not None and isinstance(next_serve, dict) and next_serve.get('tracked_doubles')
            if ((not is_formation) and (winner is None or checking) and scoring in ('doubles', 'singles') and known_start and not uncertain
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
                        use_serve_positions=use_serve_positions,
                    )
                    if inferred and checking:
                        if winner == inferred[0]:
                            ev = {**ev, 'confirmed_by_next_serve': True}
                        else:
                            winner = None
                            ev = {**ev, 'winner_team': None, 'rule_review_required': True,
                                  'reason': f'REVIEW: Tracked next serve suggests Team {inferred[0]}, '
                                            f'but the rally call favored Team {ev["winner_team"]}.'}
                    elif inferred is not None:
                        winner, inferred_reason = inferred
                        ev = {**ev, 'winner_team': winner, 'inferred_from_next_serve': True,
                              'review_reason': ev.get('reason', 'REVIEW'),
                              'reason': inferred_reason}
            if (not is_let_replay and winner is not None and scoring != 'rally' and ev.get('source') == 'inferred'
                    and observed_server in ('A', 'B') and observed_server != serving and not uncertain):
                winner = None
                ev = {**ev, 'winner_team': None,
                      'reason': f'REVIEW: Team {observed_server} served but Team {serving} was due to serve'}
            if is_let_replay and known_start:
                last_state = 'RALLY_REPLAY_LET'
            elif winner is None or not known_start:
                uncertain = True
                last_state = 'RALLY_REVIEW'
                # A measured side-out can recover service while the point
                # total remains provisional. Never invent a missing point.
                reset = ev.get("service_reset")
                if (scoring == "doubles" and known_start
                        and (number == 2 or (not use_serve_positions and isinstance(next_serve, dict)
                             and next_serve.get("verified_flight") and isinstance(reset, dict)
                             and next_serve.get("frame_idx") == reset.get("frame_idx")
                             and next_serve.get("team") == reset.get("team")))
                        and ev.get("source") == "inferred" and isinstance(reset, dict)
                        and reset.get("previous") == serving
                        and reset.get("team") == ("A" if serving == "B" else "B")
                        and type(reset.get("frame_idx")) is int
                        and last_event_frame < reset["frame_idx"] <= last
                        and (event_index+1 == len(events)
                             or reset["frame_idx"] <= events[event_index+1]['frame_idx'])):
                    pending_reset = reset
            elif scoring == 'rally':
                score[0 if winner == 'A' else 1] += 1
                serving = winner
                last_state = 'RALLY_ENDED_POINT'
            elif winner == serving:
                score[0 if winner == 'A' else 1] += 1
                last_state = 'RALLY_ENDED_POINT'
            elif scoring == 'doubles' and number == 1 and not (
                    event_index == 0 and ev.get('source') == 'reviewed' and ev.get('confirmed_side_out')
                    and ev.get('serve_team') == serving):
                number = 2
                number_locked = True
                last_state = 'RALLY_ENDED_SECOND_SERVER'
            else:
                serving = winner
                number = 1 if scoring == 'doubles' else None
                if scoring == 'doubles':
                    number_locked = True
                last_state = 'RALLY_ENDED_SIDE_OUT'
            if (winner is not None or is_let_replay) and known_start:
                resolved_frames.add(ev['frame_idx'])
            last_call = (winner, ev.get('reason')) if winner is not None and known_start else None
            after_state = (
                None if (winner is None and not is_let_replay) or not known_start
                else {'score': score.copy(), 'serving_team': serving, 'server_number': number}
            )
            audit.append({**ev, 'before': before, 'after': after_state,
                'state': last_state, 'provisional': uncertain and known_start and (winner is not None or is_let_replay)})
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

    Leaves single-rally clips untouched; in multi-rally clips, ignores inter-rally dead-ball
    bounces before each rally's serve start, resets pips to 0 after each rally ending, and
    increments 0 -> 1 -> 2 on the receiving-side serve bounce followed by the serving-side
    return bounce of each rally.
    """
    rally_events = sorted(
        (
            ev for ev in audit
            if ev.get("winner_team") is not None
            or ev.get("state") in ("RALLY_REVIEW", "RALLY_REPLAY_LET")
        ),
        key=lambda ev: int(ev["frame_idx"]),
    )
    if len(rally_events) < 2 or not frame_rules:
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

    first_fi = int(frame_rules[0]["frame_idx"])
    # Build (start_frame, end_frame, sync_this_rally) for each rally in chronological order
    spans: List[tuple] = []
    for idx_r, ev in enumerate(rally_events):
        end_f = int(ev["frame_idx"])
        prev_end = int(rally_events[idx_r - 1]["frame_idx"]) if idx_r > 0 else (first_fi - 1)
        srv_f = ev.get("serve_frame")
        rw = ev.get("rally_window")
        if idx_r == 0:
            has_r0_serve = (
                srv_f is not None
                or bool((ev.get("serve_formation") or {}).get("current"))
            )
            start_f = int(srv_f) if (isinstance(srv_f, int) and first_fi <= srv_f <= end_f) else first_fi
            spans.append((start_f, end_f, has_r0_serve))
        else:
            start_f = prev_end + 1
            if isinstance(srv_f, int) and prev_end < srv_f <= end_f:
                start_f = srv_f
            elif isinstance(rw, (list, tuple)) and len(rw) == 2 and prev_end < int(rw[0]) <= end_f:
                start_f = int(rw[0])
            spans.append((start_f, end_f, True))

    span_ptr = 0
    b_idx = 0
    tb_count = 0
    rally_verified = False
    rally_initialized = False

    for rule in frame_rules:
        fi = int(rule["frame_idx"])
        # Advance past completed rallies
        while span_ptr < len(spans) and fi > spans[span_ptr][1]:
            span_ptr += 1
            tb_count = 0
            rally_initialized = False
            rally_verified = False

        if span_ptr >= len(spans):
            # Post-final-rally dead-ball tail
            rule["two_bounce_count"] = 0
            rule["two_bounce_verified"] = not bool(rule.get("score_unverified"))
            continue

        start_f, end_f, should_sync = spans[span_ptr]
        if not should_sync:
            continue

        if not rally_initialized:
            rally_initialized = True
            # Serving team for this rally is verified if the timeline wasn't already unverified entering it
            rally_verified = not bool(rule.get("score_unverified"))
            # Advance bounce pointer past any inter-rally dead-ball bounces preceding this rally's serve
            while b_idx < len(in_bounces) and in_bounces[b_idx][0] < start_f:
                b_idx += 1

        if fi < start_f:
            rule["two_bounce_count"] = 0
            if rally_verified:
                rule["two_bounce_verified"] = True
            continue

        # On the exact rally ending frame, serving_team may already have advanced to the next rally's
        # server; use before-state serving team when available so the ending frame keeps accurate state.
        ev_curr = rally_events[span_ptr]
        srv_team = (
            (ev_curr.get("before") or {}).get("serving_team")
            if fi == end_f and isinstance(ev_curr.get("before"), dict)
            else rule.get("serving_team")
        ) or rule.get("serving_team")
        recv_team = "B" if srv_team == "A" else "A"
        while b_idx < len(in_bounces) and in_bounces[b_idx][0] <= fi:
            _, b_side = in_bounces[b_idx]
            if tb_count == 0 and b_side == recv_team:
                tb_count = 1
            elif tb_count == 1 and b_side == srv_team:
                tb_count = 2
            b_idx += 1

        rule["two_bounce_count"] = tb_count
        if rally_verified:
            rule["two_bounce_verified"] = True
