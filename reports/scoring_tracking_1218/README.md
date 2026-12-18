# Scoring and tracking follow-up · 18 December 2026

[Open the slow-motion review](../../outputs/ending_review_1218/index.html) · [Watch the MP4](../../outputs/ending_review_1218/endings.mp4) · [Inspect frame evidence](../../outputs/ending_review_1218/endings.json)

**Nine of 11 broader rallies received a correct automatic decision. Both remaining rallies still need a reviewer.** The changes add evidence for those reviews. They have yet to improve automatic coverage on this set.

## The two endings

**Phone clip a2b9a665** · The visible lower band of the net lies below its saved projection. Local contrast on both sides of each turn across three frames places the band at y = 701 and y = 703. The two low points at frames 332 and 372 sit 18 and 25 pixels above that band. This favors a missed return on Team B’s side and gives a tentative Team A double-bounce suggestion. The saved label puts the second bounce at 332. The sequence leaves open whether 332 was the first landing and whether the receiver got a paddle to the ball. Neither turn supplies a verified 3D contact.

**Broadcast match_hd_1min, rally 3** · The incoming ball changes direction near Team A at 1395–1397. It passes a shoe at 1403–1404. The replay finds a second turn overlapping a Team B player at 1427, then follows the visible arc again from 1435 through 1454. The replay now shows 29 additional motion positions compared with 10 in the [earlier replay](../validation_1218/README.md). There are no invented positions during the gap at 1429–1434. Overlap alone cannot establish a hit. Neither the last touch nor an out landing is confirmed. The prior broadcast graphic check stays outside scoring.

Both replays exclude saved feedback. All 590 frames of the 19.67-second video decoded. Playback, jumps to five source frames, frame stepping and the 390-pixel layout passed in Chrome. Review suggestions never update a match score.

## Scoring and tracking changes

- If one height is missing at a directly observed second bounce, the two sides of the flight must independently predict floor height within 0.15 ft and agree within 0.12 ft. All other checks still apply, including the first landing, motion of the ball, hand proximity and a possible live return. Synthetic tests cover this path. No confirmed positive on real footage yet.
- Camera cuts and hidden-court intervals invalidate the paddle sequence and last-touch attribution. A partial recovery retains its nearest connected track ID. An isolated middle segment cannot join two IDs.
- After the standard search fails, the short-gap fallback checks three direct anchors on each side of the same track. It looks for compact moving highlights close to a curved fit. A predicted position alone cannot fill a gap. The new motion samples cannot establish a paddle hit.

## Recovery checks

For each nonoverlapping nine-frame segment with consecutive detector positions on one track, the check hides the middle three. The comparison uses the existing footage and the saved centers as a proxy. These are visible-ball tests. Actual occlusion recall and precision on unseen footage remain unknown.

| Standalone fallback | Hidden positions | Recovered within 4 px | Over 4 px | Frozen or reversed controls accepted |
| --- | ---: | ---: | ---: | ---: |
| [Phone](gaps.json) | 33 | 11 | 0 | 0 |
| [Broadcast](gaps.json) | 198 | 112 | 0 | 0 |
| [15 development clips](gaps_dev.json) | 1,197 | 53 | 0 | 0 |

Recovery remains sparse across the wider set. The fallback accepts only short, consistent flights. We used these clips to adjust the fit and reject highlights with abrupt size changes. Standalone counts include positions that existing searches can also find.

**[With normal tracking enabled](combined.json)** the previous and updated continuity passes each recovered 220 of 231 withheld positions within four pixels. Both missed ten and placed one more than four pixels away. The same active detector ran on the same masked sequences, with unrelated gaps and open-ended tail recovery excluded. The new fallback added no positions in this comparison. The observed gain was in the separate source replay for the unresolved broadcast ending.

## Validation

| Check | Result |
| --- | --- |
| [Full Desktop suite](pytest.log) | 1,410 tests plus 9 subtests passed, up from 1,381 plus 9 |
| [15 development clips](development.json) | 18/18 windows and winner-plus-fault decisions |
| [Broader scoring](scoring.log) | 11/11 windows, 9 correct automatic calls, 0 wrong, 2 in review |
| [Boundary checks](boundaries.log) | 4/4, no extras |
| [Bounce checks](bounces.json) | 6/6, no extras, mean error 0.29 ft |
| [Double-bounce calibration](calibration.json) · [with replay](calibration_replay.json) | 45 true negatives, one missed automatic positive. Review flagged the one positive and no negatives. |

These overlapping development checks reuse saved telemetry. They do not establish blind accuracy or measure the complete pipeline from raw video. CPU optimization was deferred. The original recordings, weights, labels, reviews and earlier validation outputs remain in place.
