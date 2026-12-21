# Double-bounce handoff

21 December 2026 · Single camera · First half · Baseline commit `b4a7b38`

The standalone replay measures possible ground contacts from the original video. The existing scorer makes its decision first. Replay cannot award a point, update a track or save camera pins. A `supported_pair` indicates two plausible turns only. It does not establish a live incoming shot, a winner or an uninterrupted rally.

## Run it

From the project root in the existing Python environment, use the first command for the phone clip. Add `--fresh` to run perception from scratch without saved calibration, or use `--telemetry PATH` for another matching trace.

```bash
python scripts/review_double_bounce.py clips/upload_a2b9a665e117b5021fe80d07.mp4
python scripts/review_double_bounce.py --development
python scripts/check_rally_regressions.py
python -m pytest -q pbbase/tests/test_double_bounce_review.py
```

The script emits one JSON object per video. A null replay means the check found no measurable pair or lacked usable inputs. It does not establish a negative. [Development evidence](development.json) records all four returned pairs and the reasons for review.

## What the phone video shows

**A missed far-side return and two ground contacts are the most plausible explanation.** The receiver reaches to the left and the paddle appears above the ball during the later turn. There is no clear successful return. At this scale a touch cannot be excluded.

- The original rally track ends at 246. The next direct runs at 318–326 and 342–348 have different IDs. The original replay flags 332 and 372. Its floor projection puts both on the near half. Fitting a smooth flight to each fragment can place the ball several feet up at a turn.
- Rechecking the original frames finds low points at **333 and 372**, 0.650 seconds apart. There are 56 local peaks, including 41 frames without a direct detector anchor. Some were already found by the earlier temporal replay. They are motion measurements, not 41 new verified detections.
- The two sidelines and baselines give a temporary court estimate. Both kitchen lines and the lower net band provide cross-checks. The original net base differs by about 29 pixels at the relevant columns. Background movement is about 2.45 pixels with negligible zoom over these three views. The local floor hypotheses lie on the far half at about (4.82, 18.69) and (1.25, 16.68) feet. A floor projection alone cannot establish contact.
- Assuming both contacts, gravity and drag predict a 1.70 ft hop. On 28 intervening pixels excluded from the fit, the RMS error is 3.38 px versus 21.50 px for straight image motion. This is a consistency check. The endpoints were assumed and the candidates were selected using motion.
- Both contact signals are weak, some missing frames have no verified body obstruction, arm pose is incomplete and the prior calibration disagrees. **Keep REVIEW.** The sole Step 5 positive is labeled at 332. The second apparent contact is well outside its 0.10 s event tolerance. Do not move the label or award at the first low point.

A fresh CPU run of all 470 frames with the normal Clip Lab models, no pins, no cached tracking and no feedback reproduced the saved review and the same diagnostic. Perception took about 423 seconds under concurrent load. The separate replay added about 0.87 seconds on that run.

## Measured results

The original scorer and all its award paths remain in use. These overlapping development groups are reported separately.

| Measure | Baseline | First half |
|---|---:|---:|
| Automated tests plus 9 subtests | 1,615 | 1,631 |
| Regression failures across 67 entries and 58 videos | 0 | 0 |
| Reviewed outcome agreement | 32/39 | Unchanged scoring |
| Automatic precision and coverage | 32/33 and 33/39 | Unchanged scoring |
| Net, out, unreturned | 13/15, 12/13, 7/11 | Unchanged scoring |
| Development outcomes and boundaries | 18/18 | Unchanged scoring |
| Broader outcomes and boundaries | 9/11 and 11/11 | Unchanged scoring |
| Separate boundaries | 4/4 plus one empty clip | Unchanged scoring |
| Bounce reanalysis | 6/6 | Unchanged tracking |
| Removed landings | 9 correct, 5 reviews, 0 wrong | Unchanged scoring |
| Motion gaps within 4 px for 3, 9, 12 hidden frames | 158/1,704, 24/2,475, 0/2,388 | Unchanged tracking |
| Double-bounce TP / FP / TN / FN | 0 / 0 / 45 / 1 | No new automatic calls |

The localhost test passed separately because the sandbox blocks its socket. The 16 new tests are controlled checks. The full regression replay was repeated after implementation. The remaining baseline metrics refer to the unchanged production paths.

Automatic double-bounce precision is undefined with no positive calls. Recall and count-based F1 are both 0. These labels cannot validate the target recall or precision. The separate diagnostic scanned 94 windows on 75 distinct source hashes from the Step 5 and regression sets with review feedback disabled. It returned four pairs, all blocked. Only the phone recording had enough geometry and motion to support a passive hop. The time for the added check totaled 8.44 seconds across the 75 videos, about 113 ms mean and 12 ms median per video in one run. Normal scoring never invokes the extra pass.

The development results give no basis to raise the previous 8.2/10 estimate. There are no independently labeled games in the Step 6 folder. A 9/10 rating remains unverified.

## Code map

- `pbbase/tracking/bounce_crops.py` locates possible turns from direct observations or the temporal mesh replay. A projected location only centers a crop. The source must contain a compact peak against both neighbors. Body, shoe, stripe and competing peaks are screened.
- `pbbase/court/bounce_alignment.py` checks court lines, local net depth, scene movement and zoom. It currently needs an end-on view with both baselines visible. It abstains on incomplete geometry.
- `pbbase/tracking/physics_3d.py` adds an isolated check using the existing 3D integrator, presentation times, drag and ball radius.
- `pbbase/rules/bounce_review.py` checks downward and upward motion, wrist and elbow reach, possible returns and short gaps. A body bridge requires compatible forward and backward motion through the same observed player box. A box is only a proxy for a silhouette. No hidden samples are emitted.
- `scripts/review_double_bounce.py` runs the comparison. `pbbase/tests/test_double_bounce_review.py` contains controlled tests, excluded from real accuracy.

## Second half for you

1. **Verify the contact sequence.** Review the two intervals independently. Check paddle position and the preceding crossing before inferring the receiving side. Inspect the three other pairs in the evidence file for pickup, out or return motion. Extend pose and occlusion checks to handle missing wrists, failed lunges and successful low returns. Keep a missing impact in review.
2. **Connect diagnostics to the existing review flow.** Start in `_review_temporal_tails` in `pbbase/rules/basic_scoring.py`. Pass the original rally window and temporal tail to `inspect_pair`. Keep the diagnostic separate from the winner, rule decisions and window. Preserve manual, linked and already awarded outcomes. Add explicit incoming-flight, live-play and post-contact return checks before considering any automatic promotion. Do not turn `supported_pair` directly into a point.
3. **Collect the blind benchmark.** Use the [Step 6 protocol](../STEP6_VALIDATION.md) and its locked manifest. One possible 200-rally split is 40 clear, 30 hidden and 30 near-net double bounces, plus 30 low paddle returns, 30 other successful one-bounce returns, 20 net rebounds and 20 tracking-loss negatives. Tag moving cameras, lighting, resolutions and 24/30/60 FPS across groups. Record both contacts or uncertainty intervals, game ID and adjudicated outcome before viewing predictions. Keep these games separate from development and synthetic examples.
4. **Compare before enabling awards.** Repeat the [baseline commands](../single_camera_regressions/follow_up.md#reproducing-the-checks), fresh runs and blind evaluation. Report event timing separately from winner agreement, count reviews as missed positives and include extra calls. Require no regression failures, at least 90% double-bounce recall, 97% precision, 96% rally F1 and 90% automatic coverage. Preserve net, out and unreturned decisions.

## Phases 8–9 completed (Priorities 1–4)

All four software priorities are now implemented and verified with **0 regressions** across all 67 saved entries and **1,635 passing tests** (plus 9 subtests; 23 controlled checks in `pbbase/tests/test_double_bounce_review.py`). Automatic double-bounce promotion remains disabled (`automatic_award_enabled: false`) pending blind Step 6 validation.

- **Priority 1 — Paddle contact verification:** Added side-matched `arms_px` and opt-in `enrich_player_crop()` in `pbbase/tracking/pose_state.py`, segment-based blade reach & `assess_player_paddle_reach()` in `pbbase/tracking/pose_contact.py`, quantization-aware `local_ball_kinematics()` in `pbbase/tracking/contacts.py`, and strided pose freshness + opposite-half player filtering in `pbbase/rules/bounce_review.py`.
- **Priority 2 — Occlusion & crop recovery:** Added `classify_bidirectional_occlusion()` (`player_body` up to 0.30 s and short `net_tape` <= 0.16 s without fabricating hidden frames) in `pbbase/tracking/ball_continuity.py`, plus ballistic forward/backward crop guides and chromatic optic-ball outer-margin screening in `pbbase/tracking/bounce_crops.py`.
- **Priority 3 — Dynamic court calibration:** Extended `pbbase/court/bounce_alignment.py` to Hesse-normal orientation-general line detection (end-on, rotated, oblique/side-angle), multi-color top-hat line enhancement, partial-court bases (missing near/far baseline or half-width), 3D bright top net-tape + centerline cross-checks, and optical-flow motion/rotation/zoom compensation without modifying saved pins. Across the 75-video development audit, **4/4 real candidate pairs now align** (up from 1/4): the three negative candidates now cleanly prove out-of-bounds deep (`-10.6 ft`), out-of-bounds wide (`+1.95 ft`), and cross-court return (`38.7 ft -> 14.3 ft`), while the phone clip's line spread improved from `9.11 px` to `4.72 px` (`2.59 px` compensated).
- **Priority 4 — Non-awarding scoring & review integration:** Added `compare_hop_alternatives()` in `pbbase/tracking/physics_3d.py` (passive ground hop vs elevated paddle contact vs net rebound on held-out interior pixels) and `evaluate_double_bounce_review()` in `pbbase/rules/bounce_review.py` (verifying court half, incoming net crossing, active rally context, calibrated confidence, and explicit `promotion_ready` / `promotion_blockers`). Wired non-destructively into `_review_temporal_tails()` in `pbbase/rules/basic_scoring.py`, serialized via `report_score_decisions()` in `pbbase/rules/general_scoring.py`, and exposed with one-click turn jump buttons in Clip Lab (`frontend/clip_score_review.py`, `frontend/js/clip-lab.js`).

### Remaining before enabling automatic awards (Phases 10–12)

1. Collect and blind-label the 200-rally unseen Step 6 benchmark under `datasets/step6/clips/` following [STEP6_VALIDATION.md](../STEP6_VALIDATION.md).
2. Validate precision (>= 97%), double-bounce recall (>= 90%), split F1 (>= 96%), automatic coverage (>= 90%), and 0 regressions on blind holdout runs before flipping `automatic_award_enabled`.
