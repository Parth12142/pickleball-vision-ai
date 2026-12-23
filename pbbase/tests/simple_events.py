"""Hand-labelled single-rally events with known ground truth, independent of the detectors."""
from pbbase.court.homography import CourtCalibrator

# Label the ground events, not a flight's airborne projection. All timings are seconds.
SCENES = {
    "short": ([(10, 26)], "B", "NET_FAULT"),
    "wide": ([(23, 7)], "B", "OUT_OF_BOUNDS"),
    "double": ([(9, 10), (7, 6)], "A", "DOUBLE_BOUNCE"),
    "second_out": ([(9, 5), (7, -2)], "A", "UNRETURNED_WINNER"),
    "net_serve": ([(9, 24)], "B", "SERVE_FAULT"),
    "straight_serve": ([(14, 10)], None, "REVIEW"),
    "wide_serve": ([(-3, 10)], "B", "SERVE_FAULT"),
    "kitchen_serve": ([(6, 18)], "B", "SERVE_FAULT"),
    "line_serve": ([(6, 15)], "B", "SERVE_FAULT"),
    "legal_serve": ([(6, 9)], None, "REVIEW"),
}


def scene(name, fps=30, scale=1.0, reverse=False):
    landings, _, _ = SCENES[name]
    def orient(p):
        return (20-p[0], 44-p[1]) if reverse else p
    serve = name.endswith("_serve")
    start = orient((15, 45 if serve else 33))
    side = "B" if reverse else "A"
    other = orient((17, 4))
    corners = [[scale*x, scale*y] for x, y in [(430, 175), (850, 175), (1085, 620), (195, 620)]]
    cal = CourtCalibrator(corners, image_size=(int(1280*scale), int(720*scale)))
    hit = round(.4*fps)
    first = hit + round(.9*fps)
    second = first + round(.6*fps)
    end = (second if len(landings) == 2 else first) + round(.18*fps)
    positions = [start, *map(orient, landings)]
    def player(pid, pt):
        x, y = cal.court_to_pixel(*pt)
        top = cal.court_3d_to_pixel(*pt, 6)[1]
        return dict(id=pid, court_ft=pt, box=[x-(y-top)*.22, top, x+(y-top)*.22, y],
                    wrists_px=[cal.court_3d_to_pixel(*pt, 3)])
    players = [player(1, start), player(2, other)]
    frames = {}
    for i in range(end+1):
        if i < hit:
            t = (hit-i)/fps
            x, y = start[0]-t*8, start[1]+(1 if reverse else -1)*t*18
            z = 3+t*6
        else:
            j = 0 if i <= first else 1
            a, b = (hit, first) if j == 0 else (first, second)
            p, q = positions[min(j, len(positions)-1)], positions[min(j+1, len(positions)-1)]
            dt = (b-a)/fps
            t = (i-a)/fps
            x, y = (u + (v-u)*t/dt for u, v in zip(p, q))
            z = (3 if j == 0 else 0)*(1-t/dt) + 16*t*(dt-t)
            if i > second:
                z = (i-second)/fps*4
        pixel = cal.court_3d_to_pixel(x, y, z)
        frames[i] = dict(frame_idx=i, timestamp_s=i/fps, players=players,
                         ball=dict(pixel=pixel, court_ft=[x, y], track_id=1))
    bounces = [dict(frame_idx=f, court_ft=p, pixel=frames[f]["ball"]["pixel"], confidence=1.,
                    timestamp_s=f/fps, is_ground_bounce=True)
               for f, p in zip((first, second), positions[1:])]
    shot = dict(kind="paddle_hit", team=side, player_id=1, frame_idx=hit, timestamp_s=hit/fps,
                track_id=1, pixel=frames[hit]["ball"]["pixel"], upward_reversal=True)
    return dict(court=dict(corners_px=corners, calibrated=True), fps=fps, telemetry_stream=list(frames.values()),
                resolution=f"{int(1280*scale)}x{int(720*scale)}", bounces=bounces,
                contact_timeline=[shot, *[dict(b, kind="ground_bounce") for b in bounces]])


def run_rules(name, **options):
    """Substitute only the manually marked rally and serve boundaries."""
    from unittest.mock import patch
    from pbbase.rules.basic_scoring import score_clip_rallies
    from pbbase.rules.general_scoring import inferred_timeline_events
    from pbbase.rules.score_timeline import apply_score_timeline
    from frontend.clip_score_review import predict_rally_calls

    t = scene(name, **options)
    stream = t["telemetry_stream"]
    hit = t["contact_timeline"][0]
    serve = name.endswith("_serve")
    f = hit["frame_idx"]
    side = hit["team"]
    starts = {f: side} if serve else {}
    window = (f if serve else 0, len(stream)-1)
    with patch("pbbase.rules.basic_scoring.serve_bounded_windows", return_value=([window], starts, set(starts))):
        _, rows = score_clip_rallies(t, automatic_doubles=True, starting_state_known=False)
    events = predict_rally_calls(t, rows)
    audit = apply_score_timeline(stream, [0, 0], side, 2, "doubles", inferred_timeline_events(events))
    return events, audit


if __name__ == "__main__":
    for case, (_, winner, reason) in SCENES.items():
        calls, result = run_rules(case)
        print(case, winner, reason, [(r["winner_team"], e["fault_type"]) for r, e in zip(result, calls)])
