# Partial ball recovery and landing checks · 18 December 2026

[Open the review and four recovered positions](../../outputs/partial_recovery_1218/index.html) · [Frame data](../../outputs/partial_recovery_1218/endings.json) · [Previous run](../scoring_tracking_1218/README.md)

The normal tracker matched **224 of 231 withheld positions** within four pixels across the two focus clips, up from 220. Three additional development clips showed no change. Automatic scoring remained at 9/11 on the broader set. Two decisions still require review.

## What changed

A partial detector result used to prevent a second motion search. For a single remaining gap, the tracker now checks the frame against both neighbors and fits the flight using surrounding observations. It accepts a unique compact moving highlight only when the local direction and longer path agree. A weak color estimate can move closer to a matching peak. Neural detections stay untouched. Motion-only evidence cannot establish a paddle strike.

| Recording | Withheld | Within 4 px before | Within 4 px after | Still missing | Over 4 px after |
| --- | ---: | ---: | ---: | ---: | ---: |
| Phone a2b9a665 | 33 | 31 | 32 | 1 | 0 |
| Broadcast match_hd_1min | 198 | 189 | 192 | 6 | 0 |
| 9082f15b | 36 | 36 | 36 | 0 | 0 |
| 2b579baa | 81 | 78 | 78 | 3 | 0 |
| afe4a5e7 | 87 | 81 | 81 | 5 | 1 |

[Before](combined_before.json) · [After](combined_after.json). The tracker filled frames 123, 1521 and 1626. At 1030 the error fell from 10.85 to 2.33 pixels. One existing error of 5.39 pixels at frame 139 in afe4a5e7 remains.

The test hid the middle three detections in each disjoint nine-frame segment of direct observations on one track. It used the same active detector on both runs, with natural gaps excluded and open-ended recovery disabled. The saved centers serve as a proxy. These clips informed development. The results cannot establish real occlusion recall or blind accuracy.

Run from the project root with the project Python environment.

```sh
python scripts/check_motion_gaps.py --combined outputs/validation/tracked/*a2b9*json \
  output-JSON/match_hd_1min_base*json output-JSON/upload_9082*_base*json \
  output-JSON/upload_2b579*_base*json output-JSON/upload_afe4*_base*json
```

## What the scoring evidence supports

**Broadcast rally 3.** The first five detections through frame 1412 projected a landing 17.41 ft out. Ten later positions through 1425 diverged from that trajectory by a median 5.04 pixels. Refitting with those observations projected a landing 3.30 ft in, with 5.21 ft of uncertainty. The review now preserves both estimates and excludes the conflicting landing from the fault ranking. The out hypothesis score fell from 0.574 to zero. This does not establish that the ball was in. The last touch and landing remain uncertain.

**Phone ending.** The low turns at 332 and 372 remain visible in review. The new recovery at frame 123 occurs much earlier. The footage still leaves the order of contacts and the receiver’s paddle touch unresolved.

The regenerated 590-frame replay matched the earlier MP4 byte for byte. The new viewer reuses that file and includes updated evidence, four source crops and a marker toggle. Chrome checks passed for playback, five jumps, frame stepping, image loading, the toggle and the 390-pixel layout.

## Regression checks

- [Full suite](pytest.log) passed 1,431 tests and 9 subtests.
- [Development](development.json) matched 18/18 windows and all 18 winners and reasons.
- [Broader replay](scoring.log) matched 11/11 windows with nine correct automatic calls, zero wrong and two reviews.
- [Boundaries](boundaries.log) matched 4/4. [Bounce checks](bounces.json) matched 6/6 with no extras.
- [Calibration](calibration.json) and [source replay](calibration_replay.json) recorded 45 true negatives and one missed automatic double bounce. Replay flagged the positive for review and none of the negatives.

Scoring benchmarks reused saved telemetry. The masked tracking comparison ran the actual gap search. No new footage, labels, training or CPU optimization were used.
