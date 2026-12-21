# Phase 10 double-bounce recovery

New automatic awards are **off by default**. The existing double-bounce, net, out and unreturned-winner paths continue to run. The new review pass uses one camera. It does not update video, calibration, weights or human labels.

## Focused development results

The pre-edit review suite passed 23 checks. The final focused run passed 244 checks, including 18 new controlled cases. The full project suite, full regression run, fresh tracking and blind assessment are deferred to final testing. See [the recorded evidence](phase10_checks.json).

| Selected evidence | Earlier | Phase 10 |
| --- | ---: | ---: |
| Four saved tracks, total windows | 10 | 10 |
| Changed call, winner, frame or window | — | 0 |
| Supported automatic recoveries on four real pairs | 0 | 0 |
| Phone source measurements | 56 | 59 |
| Normal scoring, one run | 7.75 s | 7.41 s |
| Complete diagnostic audit, one cold run | 7.72 s | 10.67 s |

Times cover four recordings with saved tracking and empty feedback. The earlier code was replayed from the pre-edit working files using the same timing boundaries. Normal scoring skips the extra fit and pose inference when a mandatory review, insufficient contact pixels, an unexplained gap or a failed hop already prevents recovery. The audit and the paired benchmark use `full_bounce_review=True` to investigate blocked pairs too. Each timing is a single run. Loading the pose model and running the first prediction on the phone clip accounted for much of the additional audit cost. Importing the library alone did not remove that cost. Timing varied between runs. These results do not establish a speedup or measure end-to-end tracking.

The wider pre-impact interval explains most of the increased measurement count. On the phone clip the short-offset check contributed one measured peak. The full audit accepted six two-arm poses but still could not exclude Player 3's reach. The observed turns were at frames 333 and 372. Weak contact pixels, a tracking gap, a conflict with saved geometry and an unverified incoming crossing remain. The second turn is also outside the isolated scoring window. The observed trajectory favors a passive hop. It does not establish the rally outcome.

The paired final-call check used the phone rally from `tests/ground_truth.json` and five rallies from two recordings in `tests/latest15_benchmark.json`. Both policies returned one correct net call, four correct out calls and one unresolved labeled double bounce. All six rallies matched within boundary tolerance (F1 100%). Automatic coverage was 5/6 and automatic precision was 5/5. Double-bounce counts were TP 0, FP 0 and FN 1. Recall and F1 were zero. Precision was undefined because there were no positive calls. This subset had no labeled unreturned winners. Protection for those decisions was checked in controlled tests. The results do not establish generalization or justify raising the project rating.

To repeat the focused tests in a project environment with pytest installed, run the following Bash command.

```bash
python -m pytest -q pbbase/tests/{test_double_bounce_review,test_phase10_double_bounce,test_bounce_continuity,test_bounce_replay,test_partial_bounce,test_physics_3d,test_temporal_endings,test_temporal_review,test_step6,test_basic_scoring,test_general_score_review,test_rally_reliability_upgrades}.py
```

## What changed

- `pbbase/tracking/bounce_crops.py` reads up to 0.90 seconds before impact and compares two temporal offsets during one decode. Supplemental peaks must agree with measured motion on both sides. They cannot establish either impact. A hidden sample remains missing.
- `pbbase/tracking/pose_state.py` and `pbbase/rules/basic_scoring.py` support a second look at unresolved player reaches. The replay checks up to six crops with the existing local model. Conflicting identities, coasting boxes and incomplete arms cannot clear a player. The pose overlay is private to the review.
- `pbbase/rules/bounce_flight.py` fits a gravity and drag trajectory to pixels acquired before the first contact. It checks the observed span on both sides of the net, clearance, each fragment's projection error, landing uncertainty and the withheld impact. A change of tracking ID can pass when the measured fragments still agree. Fitted heights never fill missing samples.
- `pbbase/court/bounce_alignment.py` requires three consistent views with checks along both court axes and a physical net feature before accepting local geometry in a drift case. A verified incoming flight is also required. A moving approach with uncertain geometry stays in review.
- `pbbase/tracking/physics_3d.py` reports the hop launch velocity. `pbbase/rules/bounce_review.py` compares it with the independently fitted arrival velocity. An energy gain, reversal, close competing model, possible return, intervening bounce or possible hidden strike blocks recovery. The reported fraction of five evidence groups is descriptive. It is neither a probability nor an award threshold.
- `pbbase/rules/multipass_analyzer.py` exposes `enable_double_bounce_recovery=False`. The opt-in pass runs after existing predictions and before the rally timeline. It can only resolve a separate unresolved review with two verified contacts inside its existing window. It keeps the window and uses the second contact frame. Linked, manual, competing, low-signal and mandatory reviews remain protected.
- `scripts/review_double_bounce.py` separates scoring with integrated review from supplemental replay. The old `replay_ms` field times only the supplemental part. Use `scoring_and_replay_ms` for their sum, which excludes tracking and file loading.
- `scripts/benchmark_rallies.py` and `scripts/double_bounce_metrics.py` compare both scoring policies with shared observations. `pbbase/tests/test_phase10_double_bounce.py` contains the controlled checks. The generated positive uses a known camera projection, a fragmented track and a rendered video. Its result is excluded from real accuracy.

## Validation design for Phases 11 and 12

The independent folder contained no source games at the Phase 10 check. Follow the [Step 6 guide](../STEP6_VALIDATION.md) to prepare at least 200 verified rallies across at least ten unseen games, plus separate practice footage. A proposed sampling plan follows. The counts are collection targets.

| Main situation | Suggested count | Condition tag |
| --- | ---: | --- |
| Clear double bounce | 40 | `clear_double` |
| Partly hidden double bounce | 30 | `hidden_double` |
| Double bounce near the net | 30 | `near_net_double` |
| Low paddle return | 30 | `low_return` |
| Successful return after one bounce | 30 | `single_return` |
| Net rebound | 20 | `net_rebound` |
| Loss of tracking without a double bounce | 20 | `tracking_loss` |

Include stationary and moving cameras, different courts, lighting, resolutions and 24, 30 and 60 fps. Spread positive and negative examples across games. Include successful last-second returns and failed lunges. Keep related excerpts of a game in one split. Report the sample mix when interpreting precision.

After completing the label editor and **before locking or viewing predictions**, a human reviewer can add the optional `bounce_check` object to a verified rally in the new blind manifest. The following is a schema example with illustrative frame numbers.

```json
{
  "bounce_check": {
    "conditions": ["hidden_double", "camera_motion", "failed_lunge"],
    "first_frame": 110,
    "second_frame": [125, 127],
    "paddle_contact": false,
    "occluded": true
  }
}
```

Frame numbers are zero-based source indices inside the rally. Each contact can be an exact integer or an inclusive uncertainty interval. Use ordered, non-overlapping intervals. Omit unknown fields or use null for unknown contacts and booleans. The paddle flag describes whether a paddle contacted the ball at or between the two apparent bounces, including a low scoop. Occlusion describes the visibility of the ball in this passage. Leave uncertain ground truth unresolved until independently adjudicated. Do not label from detector output.

```bash
python scripts/prepare_independent.py check
python scripts/prepare_independent.py lock --attest-blind
python scripts/benchmark_rallies.py --manifest datasets/step6/independent_200_rallies.json \
  --independent --min-rallies 200 --compare-double-bounce \
  --out-json reports/double_bounce_review/independent-comparison.json
```

Use the lock command only after human blind attestation. The comparison runs fresh tracking in independent mode and never sends annotations to scoring. Development comparisons reuse saved telemetry. The existing Step 6 checks validate sources, game IDs and rally labels. The comparison additionally validates optional bounce fields before running predictions.

The top-level metrics and `production_pass` describe the existing scorer. The paired section contains `current` and `opt_in`. Independent comparison exit status follows the opt-in gates. A correct double bounce requires the correct winner and fault within the ordered rally match. A wrong team on a double bounce counts as both an FP and an FN. A reviewed or unmatched positive is an FN. Extra automatic double bounces are FPs. Contact timing uses presentation timestamps and distance to the nearest annotated interval boundary, with zero error inside. Check measured counts alongside the error. Missing labels and undefined ratios remain null. Paddle and occlusion statistics apply only to annotated rallies with review evidence. Classifying a gap does not establish a contact.

Before deployment, run the full tests, saved regressions, missing-landing, motion-gap, bounce, scoring, rally and Step 5 scripts, plus fresh independent evaluation. Compare the two policies for net, out and unreturned winners. Require zero existing regressions, at least 90% double-bounce recall, 97% precision, 96% rally F1 and 90% automatic coverage. Report all positive and negative denominators. The software switch stays off pending sufficient validation.
