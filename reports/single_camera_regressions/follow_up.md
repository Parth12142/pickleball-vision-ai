# Single-camera rally follow-up

18 December 2026 · Automatic doubles · Feedback disabled

**The scorer matched 32 of 39 reviewed outcomes, up from 31.** One more net fault matched the reviewed winner and reason. Its timing differed from the review, so the number of calls within half a second stayed at 28. The two disputed endings on the broader set still require review.

## Benchmark comparison

| Measure | [Original](../single_camera_benchmark_2026-12-18/README.md) | [First pass](README.md) | Current |
|---|---:|---:|---:|
| Reviewed winner and reason | 29/39 | 31/39 | 32/39 (82.1%) |
| Also within 0.5 s of the review | 26/39 | 28/39 | 28/39 (71.8%) |
| Agreement among automatic decisions | 29/31 | 31/32 | 32/33 (96.97%) |
| Automatic decisions | 31/39 | 32/39 | 33/39 (84.6%) |
| Reviews | 8 | 7 | 6 |
| Reviewed net faults | 11/15 | 12/15 | 13/15 |
| Reviewed out calls | 12/13 | 12/13 | 12/13 |
| Reviewed unreturned winners, separate from the three faults | 6/11 | 7/11 | 7/11 |
| Development boundaries and outcomes | 18/18 | 18/18 | 18/18 |
| Broader boundaries | 11/11 | 11/11 | 11/11 |
| Broader outcomes | 9/11 | 9/11 | 9/11 |
| Incorrect automatic decisions on the broader set | 0 | 0 | 0 |
| Separate boundary set | 4/4 | 4/4 | 4/4 |
| Ground contacts on two reanalyzed videos | 6/6 | 6/6 | 6/6 |
| Automated tests, plus 9 subtests | 1,484 | 1,544 | 1,615 |

The 67 saved entries cover 58 distinct videos. Some sets share footage. The 39 reviewed videos have decision labels and no double-bounce examples. The development set also has no double-bounce examples. One reviewed recording, `f8a06191`, has conflicting human references. Both references remain in the benchmark. The separate negative clip correctly produced no rally.

The three faults on the broader set account for 8 correct decisions out of 10, including 5/5 net faults, 3/4 outs and 0/1 double bounces. The separate unreturned winner was correct. Both unresolved calls went to review. The independent evaluation folder contains no blind-labeled games. A 9/10 overall rating on new games remains unverified. The [independent protocol](../STEP6_VALIDATION.md) calls for at least 200 rallies from 10 unseen games and verified negative footage.

## What changed in the scorer

- **Net faults.** In [6f6147dc](../../clips/upload_6f6147dc774941d2bc870e9a.webm), the ball descends from the far player, stays within the net band and disappears behind a near player between frames 106 and 114. The scorer checks the lateral motion on both sides of that gap, three diminishing turns at 100, 119 and 126, and whether players stop preparing for another shot. A possible paddle contact blocks the call when the hand or projected paddle is close. Team A wins at frame 96, the first direct observation below the tape. Playback ends at the first drop at 100. The review marked 132, about 1.61 seconds later than the decision. The other 66 saved entries retained their previous predictions.
- **Out of bounds.** When the bounce event is missing, five observations must show a low turn in both the image and the height estimate. The court position and the projection of the low pixel must both be outside by more than the uncertainty margin. An earlier possible out before a later touch can block an incorrect award. A weak approach can trigger review only.
- **Double bounce.** The scorer can now recover a missing first bounce or two omitted events from visible turns. It checks the intervening gravity arc, incoming crossing, player reach, same-side travel, and evidence of a return. The recovery passed controlled tests. In real labeled event replay the single positive stayed in review, with zero false positives among 45 negatives. Real double-bounce recall has not improved on this set.
- **Ball tracking.** The fallback checks measured movement in gaps up to 12 frames and 0.60 seconds, using both ends of a flight. Longer gaps require visible highlights in at least 75% of the missing frames. A partial recovery rejects a white clothing candidate over a player when another observation is strongly green. The search leaves hidden frames empty.

Two recordings were tracked again from source during development, without saved court pins. Replaying those fresh positions through the updated scorer gave the same Team A net fault on `6f6147dc`. On [a282e123](../../clips/upload_a282e1234439a2bc0d858bab.mp4), all 242 frames had identical positions or gaps to the first pass. There were 224 frames with a position, two bounce events and a review at frame 236. That clip has no independent contact labels. The model weights, human labels, pins and original video files were left intact.

## Controlled stress tests

**[Omitted landing events](omitted_landings.csv)** · 14 previously correct out calls in 13 distinct source videos had a recorded bounce within two frames of the decision. Each trial removed that event and discarded the cached contact timeline in memory. The scorer recomputed contacts with feedback off. This retains the original pixels and trajectory fits, which may already encode the bounce.

| Result | First pass | Current |
|---|---:|---:|
| Correct winner and reason | 8 | 9 |
| Incorrect automatic award | 1 | 0 |
| Review | 5 | 5 |

On `2d1edf1f` the scorer recovered Team A’s out call at frame 64. On `1c263fa8` the earlier turn at 175 now prompts review. The previous scorer awarded Team B at 184 after the intervening touch at 182. These tests measure resilience to missing event records on known clips.

**[Withheld positions](motion_gaps.csv)** · Within the same 39 videos, each disjoint test interval retains three direct detections at each end. The test exercises the motion fallback in isolation. The saved detector centers are comparison points and may contain errors.

| Consecutive frames hidden | Centers withheld | Within 4 px before | Within 4 px now | Over 4 px now | Reversed video positions before → now |
|---|---:|---:|---:|---:|---:|
| 3 | 1,704 | 158 | 158 | 0 | 2 → 0 |
| 9 | 2,475 | 0 | 24 | 0 | 0 → 0 |
| 12 | 2,388 | 0 | 0 | 0 | 0 → 0 |

The new nine-frame recoveries were confined to three videos. No static-frame controls produced a position. Twelve-frame gaps remain a limitation. These numbers cannot measure full detector recall or recovery of a completely hidden ball.

## Remaining review cases

- [Phone clip](../../clips/upload_a2b9a665e117b5021fe80d07.mp4) · The review marks frame 332. Motion turns at 332 and 372 appear above the lower mesh edge, while the calibrated floor places them on the near half. The review now flags the conflicting geometry. A first in-bounds contact and an uninterrupted hop cannot be established.
- [HD match, rally three](../../clips/match_hd_1min.mp4) · The review marks an out at 1414. The turn at 1403 would be in bounds if it were a floor contact. The one at 1427 would be out if it reached the floor. Player overlap leaves a possible touch or wall deflection. The scorer displays both hypotheses and asks for review.

## Reproducing the checks

Run from the repository root. The [saved cases](cases.json) retain the earlier expectation under `prior_pass` on the one newly resolved example. Human labels and source hashes are unchanged.

```bash
python scripts/check_rally_regressions.py
python scripts/check_missing_landings.py
python scripts/benchmark_rallies.py --manifest tests/latest15_benchmark.json --out-json /tmp/pickleball-dev.json
python scripts/eval_scoring.py --clip-lab --automatic-doubles --telemetry-dir outputs/validation/tracked --telemetry-dir output-JSON
python scripts/eval_scoring.py --ground-truth tests/rally_boundaries.json --boundaries-only --clip-lab --automatic-doubles --telemetry-dir output-JSON
python scripts/benchmark_bounces.py data/bounce_benchmark.json --mode reanalyze
python scripts/step5_calibration.py evaluate --csv reports/step5_labels.csv --telemetry-dir outputs/validation/tracked --replay
python -m pytest -q pbbase/tests
```

Run the motion test for each gap size using the exact 39 review inputs.

```bash
mapfile -t tracks < <(python -c 'import json
for c in json.load(open("reports/single_camera_regressions/cases.json")):
    if c["group"] == "review":
        print(c["track"])')
for gap in 3 9 12
do
    python scripts/check_motion_gaps.py --gap-frames "$gap" "${tracks[@]}"
done
```
