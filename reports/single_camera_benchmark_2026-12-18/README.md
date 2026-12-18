# Single-camera rally benchmark

**18 December 2026 · Automatic doubles · Local working version**

The system counted rallies reliably on existing labeled clips and held back both uncertain outcomes in the broader set. The biggest risk is a false restart that cuts off a live exchange and lets an early rule call override the real ending. In the broader benchmark all 11 start/end pairs matched within half a second, with nine correct automatic outcomes and two reviews. The reviewed upload history shows more problems than the development set.

[Clip-by-clip review comparison](reviewed_clips.csv) · [Timing and prediction details](rally_results.json) · [Source inventory](tracking_inventory.csv) · [Ball center errors](ball_positions.csv)

## 1. How accurately does it find rallies?

A window matches once, in order, when **both** its start and end meet the tolerance. The development manifest allows a small range for some net drops and other endings. At ±0.50 s, precision, recall and F1 were all 100% on each of the three existing sets. Tightening the tolerance exposes how much precision the video editor can expect.

| Existing set | Recordings | Labeled / detected | Matched ±0.50 s | ±0.25 s | ±0.10 s | Mean absolute start / end error |
|---|---:|---:|---:|---:|---:|---:|
| [Development](../../tests/latest15_benchmark.json) | 15 | 18 / 18 | 18 (100%) | 18 (100%) | 17 (94.4%) | 0.014 / 0.002 s |
| [Broader scoring](../../tests/ground_truth.json) | 8 | 11 / 11 | 11 (100%) | 10 (90.9%) | 7 (63.6%) | 0.009 / 0.114 s |
| [Boundaries only](../../tests/rally_boundaries.json) | 5 | 4 / 4 | 4 (100%) | 3 (75%) | 1 (25%) | 0.180 / 0.189 s |

The boundary set includes one negative clip. It produced no rally. This is weak evidence for rejecting long practice and pickup periods. The development set includes one four-rally clip, the broader set another. Many labels start at frame zero. These tests favor short clips and cannot establish reliability on uninterrupted games.

## 2. Rule accuracy and scoring

A correct automatic outcome requires the right team and ending. A review earns no automatic credit. For the broader set, decision time must also be within half a second. I treated net faults, out of bounds and double bounces as the three requested faults. An unreturned winner can follow an in-bounds landing and escape even when the second bounce is invisible.

| Reference ending | Development correct / labeled | Broader correct / labeled | What remains unresolved |
|---|---:|---:|---|
| Net fault | 8/8 | 5/5 | A strong result here. Four of 15 net labels in the review history still needed review. |
| Out of bounds | 9/9 | 3/4 | In rally 3 of `match_hd_1min` the system could not verify the landing and final touch. |
| Double bounce | No examples | 0/1 | The phone clip `a2b9a665` reaches review at frame 332. There is no automatic award. |
| Unreturned winner | 1/1 | 1/1 | Only one example in each set. |
| **All outcomes** | **18/18** | **9/11** | **Two reviews, zero wrong automatic outcomes on the broader set.** |

For the three fault types alone, the broader result is 8/10. Across all 11 endings, automatic precision was 9/9, coverage was 9/11 (81.8%) and review rate was 2/11 (18.2%). The broader evaluator measured 4.8 frames of mean absolute decision error over nine automatic calls. It did not validate final game scores, starting servers or cumulative points.

The separate [double-bounce event check](../step5_labels.csv) had 45 true negatives, no false positives and one missed positive at ±0.10 s. The replay flagged that positive for review and none of the negatives. Automatic recall was 0/1 and precision was undefined. The same positive appears in the broader test. Ordinary bounce detection and deciding a double bounce require different evidence.

## 3. What improved?

These are new replays of the named revisions on identical saved traces, source videos and reference labels. Timing and outcome are graded separately. A timed call can earn credit even if the start of the rally was wrong.

| Metric | Dec 16 · 392c0b9 | Dec 17 · 9ee8cf5 | Dec 18 · working |
|---|---:|---:|---:|
| Development matches / labels / predictions | 9 / 18 / 19 | 18 / 18 / 18 | 18 / 18 / 18 |
| Development split F1 | 48.6% | 100% | 100% |
| Development correct team, reason and decision time | 8/18 | 18/18 | 18/18 |
| Broader split F1 | 81.8% (9/11) | 90.9% (10/11) | 100% (11/11) |
| Broader correct team, reason and decision time | 9/11 | 9/11 | 9/11 |
| Boundary-only F1 | 66.7% (3 matches, 5 predictions) | 100% | 100% |
| Agreement with saved reviews, ignoring time | — | 28/39 | 29/39 |
| Agreement with saved reviews, ±0.50 s | — | 25/39 | 26/39 |
| December 18 recordings with an automatic call | — | 6/12 | 9/12 |

- The largest gain came between December 16 and 17. The development scorer eliminated an extra window, resolved six previously reviewed net faults and corrected several wrong-team calls. The negative clip also stopped producing a rally. On the broader set the second HD rally’s start moved from frame 280 to 380, one frame from the reference.
- Between December 17 and 18, the phone clip’s ending moved from 246 to 332. The scorer still requested review. Three recent recordings gained automatic outcomes, but only one had a saved reference. Both versions still split `2eef4ffd` incorrectly.
- On the broader set, the core rules produced 8/11 correct automatic outcomes. Clip Lab's [prediction step](../../frontend/clip_score_review.py) added the net call on `21041af2` to reach 9/11. The same distinction on development was 14/18 versus 18/18 under the common replay settings. The website and bare rule engine should be reported separately.
- The [earlier reliability report](../RALLY_RELIABILITY_REPORT.md) gives 97.3% split F1 and 12/18 correct outcomes for its pre-upgrade baseline. The [December 16 report](../GENERAL_CLIP_VALIDATION.md) records 7/11 outcomes and 72.7% F1 on its own saved inputs. Those reports used different snapshots or tracks. This table fixes the code revision, label files and replay inputs explicitly, and isolates scoring changes from changes in tracking.

### Scoring speed on the same eight recordings

| Median of three runs | Dec 17 | Dec 18 | Change |
|---|---:|---:|---:|
| CPU time | 127.09 s | 88.58 s | -30.3% |
| Elapsed time | 18.44 s | 14.05 s | -23.8% |

The [timing harness](../../scripts/benchmark_scoring_cpu.py) measured verification, targeted source replay and scoring, with identical thread settings. It excludes full detection, model loading, reading tracking files and rendering. CPU time sums work across threads. Wall time varies with workstation load. The [previous project timing test](../validation_1218/README.md) reported a 29.0% CPU reduction. The current scorer downsizes small, anchored search crops on CPU. This is a plausible contributor to savings. The comparison measures all scoring changes together.

## 4. What happened on saved user reviews?

I found 41 distinct reviewed hashes and could link 39 to original recordings and saved tracking. Each has one outcome label. Missing sources were excluded. I replayed each without the stored answer, learned feedback or starting score. Accepted suggestions and manual edits are both present, and the labels can conflict. This measures **agreement**, with no assumption that every reviewed answer or timestamp is right.

| Saved label | Reviewed | Same team and reason | Also within ±0.50 s | In review | Different winner |
|---|---:|---:|---:|---:|---:|
| Net fault | 15 | 11 | 8 | 4 | 0 |
| Out | 13 | 12 | 12 | 0 | 1 |
| Unreturned winner | 11 | 6 | 6 | 4 | 1 |
| **Total** | **39** | **29** | **26** | **8** | **2** |

- **29/31 automatic calls agreed (93.5%)**. Coverage was 31/39 (79.5%). Including all reviews, 29/39 agreed on the outcome (74.4%) and 26/39 also agreed on timing (66.7%). The scorer returned 40 windows. One clip contained an extra review window, so eight clips with no automatic decision correspond to nine review events.
- Ten recordings overlap project manifest sources, including an unverified entry. Among the remaining 29 recordings, 20 agreed on team and reason. Of those, 19 also met the time tolerance. Eight went to review and one disagreed. These were still previously reviewed clips.
- On the eight reviewed recordings from 18 December, five agreed, two went to review and one disagreed. The new match was the net fault at frame 142 on `ee06450d`, which has the same bytes as `776228b4`.
- The `f8a06191` review credits A for an out at frame 468. The [development annotation](../../tests/latest15_benchmark.json) credits B for an unreturned shot at 445 after an in-bounds bounce at 437. The scorer agrees with the latter. Keep the conflict open for adjudication.
- The other disagreement, `2eef4ffd`, is a visible failure. The shot at frame 72 is a return in an ongoing exchange. The scorer called a serve-volley fault for A at 92, 9.625 seconds before the saved B winner at frame 323. Video confirms continued play well past frame 92.
- The three net decisions outside tolerance were `385e41e1`, `f95d7612` and `3cbe0d73`. Their decision frames were 2.04, 0.88 and 0.57 seconds earlier than the saved feedback. On `a5092de8`, the players were already resetting before the saved review at frame 252. Separate contact, first dead-ball frame and playback end in future labels.

## 5. Fresh runs and project-wide measures

I ran the working pipeline from the original video on two single-camera clips with no cached positions, manual court pins, prior answers or overlay render. Both outcome calls were right. One rally met the half-second boundary test. This is a diagnostic sample of two, with one new visual reference and one familiar benchmark clip.

| Clip | Reference | Fresh result | Ball position coverage |
|---|---|---|---:|
| [40f2f01d](../../clips/upload_40f2f01de3ce33bf45e77737.mp4) | I marked serve contact around frame 61 and the near-side net fault around 180 before inference. | B, net fault at 183. Playback covers 43–189. It starts 0.75 s early and ends 0.375 s late. | 184/221 (83.3%) |
| [match1](../../clips/match1.mp4) | B, out at 263. Reference rally 0–263. | B, out at 263. Both endpoints within tolerance. | 262/289 (90.7%) |

The first clip’s contact timeline found the strike at 61, but the serve restart check did not identify a launch. The first persistent ball track began at 43. That is a concrete place to improve timing without changing the outcome.

**Historical tracking check.** The [November match1 report](../RALLY_VALIDATION_REPORT.md) logged 263/289 ball positions, including 226 non-interpolated. The [December 4 run](../../RUN_ACCURACY_REPORT.md) logged 271/289, including 255 non-interpolated in its telemetry. Fresh tracking returned 262/289, including 255 non-interpolated. Through the labeled ending at 263, position coverage rose from 249/264 on December 4 to 251/264 today. After the ending it fell from 22/25 to 11/25. The drop in whole-clip coverage occurred after the point. Both runs still lose the ball at 171–183. The current non-interpolated count includes four recovered candidates, so the November raw-detection definition may differ. None of these counts proves localization accuracy.

| Pipeline component | Measurement | Interpretation |
|---|---|---|
| Video inventory | 172 source files, 116 distinct by SHA-256, 106 with matching saved tracking, 33,455 frames | One tracked file is truncated. These archived runs span different versions. |
| 18 December saved runs | 12 distinct saved recordings, 2,795 frames, 13 windows, 9 automatic calls, 4 review events | Three clips had no automatic call. Only eight recordings had saved review labels. |
| Player tracking | Four slots in 2,795/2,795 recent frames and 31,344/33,455 archived frames | Slots may coast through detection misses. No independent ID-switch or player position truth was available. |
| Ball coverage | 2,385/2,795 recent frames without interpolation (85.3%), 2,509/2,795 with it (89.8%). Archive coverage was 71.4% and 77.6%. | Non-interpolated counts include recovered candidates and wrong detections. Different footage prevents interpreting the difference as a gain. |
| Ball localization | 253/276 visible labels within 5 px (91.7%). Of the other 23, 18 lacked a point and 5 fell outside 5 px. | New comparison to saved positions on [reviewed frames](../step4_detector_review.csv) across nine clips. The five-pixel test is an audit threshold in source image coordinates. Background crops were excluded. The mix includes development data. |
| Near players | 93/111 (83.8%) within 5 px when the true center was inside a player box, versus 160/165 (97.0%) outside | 18 of 23 misses occurred over players. The box is a proxy for overlap. This association does not identify the cause of every miss. |
| Raw detector | Active 102/104 balls, 15 false positives, 87.2% precision. Candidate 101/104, 27 false positives, 78.9% precision. | Recounted from the [existing image comparison](../STEP4_RESULTS.md), 113 test images, confidence 0.15, IoU ≥0.50. Clip Lab uses a lower threshold plus tracking. Retain active weights. |
| Court calibration | 106/106 archived runs report calibrated. | Four fitted corners can give a zero residual even with misplaced pins. No independent line-call accuracy follows from this. |
| Gameplay bounce | 6 hits, 0 misses, 0 extras across two clips. Mean landing error 0.29 ft, 90th percentile 0.417 ft. | Reanalysis of [labeled events](../../data/bounce_benchmark.json). None of 3 practice dribbles or 8 paddle hits became gameplay bounces. |
| Processing | 2,795 frames in 1,833.68 recorded processing seconds (1.52 fps) on the recent set | Offline throughput. Scoring-only timings exclude initial inference. |
| Regression suite | 1,484 tests and 9 subtests passed | One local HTTP test required a separate rerun with loopback access. The [previous report](../pytest-final.log) had 1,362 tests and 9 subtests. |

These checks cover the single-camera match pipeline, including Clip Lab decisions. The suite also exercises other project features. Independent stroke coaching quality, live full-match score accuracy and real-time latency were outside these data.

## 6. What to improve first

1. **Protect ongoing rallies from false restarts.** The initial [window detector](../../pbbase/rules/general_scoring.py) correctly found 0–330 on `2eef4ffd`. The [restart check](../../pbbase/rules/rally_restart.py) interpreted 65–72 as setup and serve. The [opening rule check](../../pbbase/rules/verified_faults.py) then reduced 72–330 to 72–92. Require evidence of a pause or reset as well as a baseline launch when play was already active. Check for continued exchanges before accepting an opening fault. Let an out-of-scope rule request review without shortening playback. A test should preserve one rally through the actual ending and also retain the four real rallies in each long benchmark clip.
2. **Separate setup from the first strike.** Store a playback lead-in separately from the actual serve contact. Preserve a distinct “already in progress” flag when the video starts mid-exchange. Report ±0.10 and ±0.25 s scores alongside ±0.50 s. Add setup-only, ball collection and no-rally negatives.
3. **Reduce player-related ball errors.** In [the supplied clip](../../clips/upload_a282e1234439a2bc0d858bab.mp4), P3’s yellow shorts attracted the tracker around 3.7, 5.3–6.1 and 7.3–7.7 seconds. The replay had 96.3% ball coverage and still ended in review at frame 236. Compare candidate size with recent balls at similar depth, test movement relative to the thigh and use the next few frames to verify the outgoing shot. Preserve legitimate on-body contacts. Add clothing, shoes and paddle edges as training negatives with actual visible balls labeled. Compare misses inside and outside player boxes.
4. **Keep ambiguous double bounces in review.** Collect 25–30 distinct visible positives as a development starting point, together with matched legal returns, net rebounds, low volleys and obscured contacts. Require two supported ground contacts with no intervening return. Keep unreturned winners separate. Evaluate automatic recall, false calls and review recall independently.
5. **Validate on new games before quoting a public accuracy rate.** Use the [independent protocol](../STEP6_VALIDATION.md) with at least 200 pre-labeled rallies across 10 unseen games and verified empty clips. Split by game, including crops and re-encodes. Keep a single camera per recording and vary camera height, frame rate, lighting and level of play. Disable feedback and saved pins. The project targets ≥96% split F1, ≥97% automatic outcome precision, ≥90% automatic coverage and ≤2% structural errors. No locked independent dataset was present.

## Method and limits

Frame numbers start at zero. Team A is near the camera and Team B is far in the examples. The comparison uses the 18 December working files including local edits, Git `9ee8cf5` (17 December) and Git `392c0b9` (16 December). All replayed the same source clips and saved positions in isolated directories. For the broader test, two refreshed traces from `outputs/validation/tracked` took precedence over `output-JSON`. Other sets used their matching saved tracks. For duplicate review files I used the most recent label with matching source bytes. The inventory uses a reviewed filename when available and otherwise the most recent tracking file by modification time. SHA-256 removes byte-identical repeats only.

The timing comparison uses ordered one-to-one matching by presentation timestamp, with the accepted ending ranges from the development labels. The working scorer was also checked with the repository’s own [rally benchmark](../../scripts/benchmark_rallies.py) and [scoring evaluator](../../scripts/eval_scoring.py). The development benchmark grades calls in matched windows. The three-version comparison grades decision time within ±0.50 s of the labeled end independently of the start, and requires the correct team and reason. The core-only counts use decisions before website predictions. The comparison reports the decision-frame test separately from split F1. The reviewed set has decision labels only. Do not infer verified start/end precision from it, combine the sample sizes, or treat stored detections as fresh runs. Scores, labels, model weights, calibration files and application code were left intact.
