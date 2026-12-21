# General rule-recovery evaluation (Batch 2) · 21 December 2026

[Watch all ten recordings](index.html) · [Before and after](new_clips.csv) · [Decision evidence](evidence.json) · [Scoring times](timing.json) · [Earlier Dec 21 replay](../screencasts_contact_replay/README.md)

## Summary on the 10 new recordings (11 rallies across 4 matches)

All 10 non-empty WebM screencasts (`3,997` total frames at 24 fps CFR, `1340×756`, zero duplicates against `clips/`) were tracked from scratch (`use_saved_calibration=False`, no saved pins, no saved telemetry, no saved feedback) and scored blindly first to measure baseline behavior before making any code change.

| Metric (11 rallies across 10 clips) | Blind baseline | Updated |
|---|---:|---:|
| Exact visual-audit outcome accuracy | 6/11 (54.5%) | **10/11 (90.9%)** |
| Automatic decision precision | 6/7 (85.7%) | **10/10 (100.0%)** |
| Wrong automatic calls | 1 (Clip 06 Rally 1) | **0** |
| Automatic decision coverage | 7/11 (63.6%) | **10/11 (90.9%)** |
| Rallies held in review | 4/11 | **1/11** (Clip 06 Rally 2) |
| Clean vs. feedback-enabled agreement | 10/10 | **10/10** |

| Clip | Match | Blind baseline | Updated decision | Score effect | Updated call |
|---|---|---|---|---|---|
| [12:34:35](../../outputs/batch2_20261221_01.mp4) | Match 1 | B · net fault (f202) | Unchanged | Side-out | 0–0–1 |
| [12:35:40](../../outputs/batch2_20261221_02.mp4) | Match 2 | Review (f160) | **A · net fault (f136)** | Side-out | 0–0–1 |
| [12:43:39](../../outputs/batch2_20261221_03.mp4) | Match 3 | A · net fault (f196) | **A · net fault (f172)** | Point | 1–0–2 |
| [12:44:23](../../outputs/batch2_20261221_04.mp4) | Match 3 | Review (f60) | **A · out of bounds (f735)** | Point | 1–0–2 |
| [12:46:13](../../outputs/batch2_20261221_05.mp4) | Match 3 | Review (f154) | **A · net fault (f116)** | Point | 1–0–2 |
| [12:46:35](../../outputs/batch2_20261221_06.mp4) (R1) | Match 3 | A · out of bounds (f223, wrong fault) | **A · net fault (f119)** | Point | 1–0–2 |
| [12:46:35](../../outputs/batch2_20261221_06.mp4) (R2) | Match 3 | Review (f535) | Review (f535, held intentionally) | Held | 1–0–2 |
| [12:47:39](../../outputs/batch2_20261221_07.mp4) | Match 3 | B · net fault (f351) | Unchanged | Point | 1–0–2 |
| [12:48:50](../../outputs/batch2_20261221_08.mp4) | Match 4 | B · net fault (f454) | Unchanged | Side-out | 0–0–1 |
| [12:51:07](../../outputs/batch2_20261221_09.mp4) | Match 4 | B · net fault (f209) | Unchanged | Point | 1–0–2 |
| [12:54:06](../../outputs/batch2_20261221_10.mp4) | Match 4 | B · unreturned winner (f853) | Unchanged | Point | 1–0–2 |

Each clip begins at `0–0–2` with serving team inferred; `A` is the near team and `B` is the far team. Frame numbers and times refer to the 24 fps CFR conversion.

## Root causes and general, symmetric fixes

Every failure in the blind baseline traced to a general geometric or physics defect in an existing rule module rather than a clip-specific quirk:

| File | Systemic defect found | General fix (symmetric across Team A/B, sides, FPS & resolution) |
|---|---|---|
| [verified_faults.py](../../pbbase/rules/verified_faults.py) | `_observed_service_return` compared integer frame `low["pixel"]` to sub-frame interpolated `bounce["pixel"]` (`f + sub_frame_offset`) using a fixed `6 px` threshold, rejecting fast legal serves at 24–30 fps (Clip 04 f60). | Scaled pixel agreement to the local adjacent-frame ball step (`max(6.0, min(0.05 * near_span, 0.75 * local_step))`), making the check invariant to court perspective, serve speed, frame rate, and video resolution. |
| [trajectory_physics.py](../../pbbase/tracking/trajectory_physics.py) | `recover_incoming_flight_from_pixels` Case 3 required an explicit `paddle_hit` record on the same track ID, missing same-side wide deflections where the paddle strike causes a 2–5 frame tracker break (Clip 04 f735). | Added symmetric Case 3b (`Team A` & `Team B`, left & right sidelines): requires an upward ballistic arc (`vy_start < -net_h`, distinct apex), single-team player overlap above the ankle band, monotonic wide flight past `max(1.0, 2.0 * margin_ft)`, and a pre-gap incoming track exhibiting both vertical and lateral momentum impulse into the contact box (also preserving track boundaries during pixel deduplication and skipping 1–2 frame trimmed launch stubs). |
| [net_recovery.py](../../pbbase/rules/net_recovery.py) | `observed_net_mesh_bounce_out` measured incoming speed over a fixed `0.50 s` lookback that crossed backward over the hitter's strike (cancelling velocity on direction reversals, Clip 05) and only scanned the final `2.4 s` of the window (missing net faults followed by player pickup and toss-back, Clip 06 Rally 1). | Traced only the descending post-contact leg into the net (stopping at paddle contact or vertical/horizontal reversal) and enabled full-window scanning with settled-tail trimming plus hitter-pickup & post-event relaxation verification when frames continue after the dead ball leaves the net band. Opposing player contact vetoes the call. |
| [net_motion.py](../../pbbase/rules/net_motion.py) | `replay_far_mesh_rebound` only accepted glancing far volleys moving in one lateral direction, rejecting far groundstrokes and elastic rebounds even when optical subpixel replay verified a net-tape jolt and recoil (Clip 02 f136, Clip 03 f172). | Generalized to accept verified far returns (`_far_return`) descending from above the tape with sharp energy loss and monotonic lateral drift/rebound trapped inside the net band, still requiring independent optical tape-pulse + recoil confirmation via `_impact_replay`. |
| [test_general_rule_recovery.py](../../pbbase/tests/test_general_rule_recovery.py) | Added 14 controlled synthetic tests covering mirrored Team A/B, left/right sidelines, 24/30/60 fps, trimmed launch stubs, dead-ball pickup vs. live opposing returns, ankle/passive-bounce rejections, and optical tape-pulse vs. static-tape controls. | Verified symmetry and negative guards (separate from real-world accuracy). |

### Why Clip 06 Rally 2 (`12:46:35` @ f535) remains in Review

During Rally 2, a fast low crosscourt shot passes behind a diving near-side player across 5 interpolated frames (`f477–478`, `f484–486`) with no image-space vertical nadir, exits off-screen right (`x = 1320/1340`), and rebounds back off the right wall. Holding this rally in `REVIEW` avoids false automatic calls on genuine diving saves.

## Full repository verification

| Check | Result |
|---|---|
| Automated test suite (`pytest -q pbbase/tests`) | **1,690 passed, 9 subtests passed, 0 failed, 0 skipped** (+14 new tests) |
| Regression suite (`scripts/check_rally_regressions.py`, 67 entries / 58 sources) | **0 regressions** |
| Missing landings (`scripts/check_missing_landings.py`) | **9 correct, 5 review, 0 wrong** |
| Development rally benchmark (`tests/latest15_benchmark.json`) | **18/18 outcomes (100% coverage & precision, 100% split F1)** |
| Broader Clip Lab benchmark (`scripts/eval_scoring.py`) | **9/11 outcomes, 9/9 automatic (100% precision), 100% split F1 (11/11/11)** |
| Separate rally boundaries (`tests/rally_boundaries.json`) | **4/4 + empty clip (100% split F1)** |
| Reanalyzed ground bounces (`data/bounce_benchmark.json`) | **6/6 (100% P/R/F1, 0/3 dribble leaks, 0/8 paddle FP)** |
| Step 5 double-bounce replay (`reports/step5_labels.csv`) | **TP 0, FP 0, TN 45, FN 1** (experimental auto-promotion still off) |
| Motion-gap recovery (`outputs/validation/tracked`, 3/9/12 frames) | **17/69, 16/99, 11/108 recovered; 0 > 4 px; 0 static/reversed FP** |

No changes were made to original recordings, model weights, human ground-truth labels, saved court calibrations, or unreturned-winner rules.

## Runtime and honest remaining limitations

- **Scoring speed:** Across 3 timed runs per clip (shared detector, feedback disabled, excluding tracking and rendering), total median scoring time for all 10 clips was **6.45 s** (median clip **0.16 s**, mean **0.65 s**; Clip 06 took `4.29 s` due to two multi-pass rallies + optical crop replay). See [timing.json](timing.json).
- **Camera diversity:** Although Batch 2 spans 4 distinct matches, all 10 recordings share the same elevated broadcast end-on camera style. Generalization to handheld mobile phone angles, side views, zoom/pan, and outdoor lighting remains to be verified on unseen recordings.
- **Double-bounce benchmark:** Still `0/200` independent blind Step 6 holdout rallies and only 1 labeled positive double bounce in Step 5 (`0%` automatic recall). Experimental automatic double-bounce promotion remains disabled, and a `9/10` overall project rating cannot be claimed until blind Step 6 validation meets target precision and recall across unseen games.
