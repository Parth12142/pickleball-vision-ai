# Automatic doubles scoring on new uploads

Clip Lab looks for a server and partner near one baseline, a deep receiver in the opposite diagonal lane and a partner near the kitchen. It checks these positions over several frames and verifies the outbound ball flight. A pickup between those serves can include bounces without awarding a point. When the rally ending is unclear, a verified next serve can provide evidence for the score change at the previous rally's end.

The scorer operates on player and ball tracks. It does not read score graphics. An upload starting mid-game needs the starting points and server number to reproduce the full match score. Blank points start the score at zero. Camera cuts, unresolved player identities or a missing final shot can leave a result pending.

## Local checks on 22 December 2026

| Check | Earlier scorer | Shared serve detection |
|---|---:|---:|
| Synthetic two-serve sequences with a late pickup, correct rally count and first transition | 0/96 | 96/96 |
| Same comparison with a shorter pause | 96/96 | 96/96 |
| Correct winners on unambiguous labeled rallies | 48/58 | 48/58 |
| Labeled rallies left for review | 10/58 | 10/58 |
| Correct opening team among seven recordings with explicit starting sides in the benchmark | 5/7 | 6/7 |

The controlled sequences vary the serving team, frame rate, service rotation, stacked partners and loss of the ball at contact. They end after the second serve, so the second rally has no winner. This isolates the first score change. In a separate stress check, the scorer correctly withheld 32 decisions when same-team players walked through exactly the same position without appearance evidence.

The recording comparison replayed saved tracking with the original videos available for targeted replay. It disabled feedback and skipped saved review reuse. The 67 entries in the existing single-camera regression manifest represent 58 distinct source files. For repeated recordings the comparison prioritized ground-truth cases, then the development benchmark, then reviews, then boundary-only labels. One rally had conflicting winner labels and was excluded from the winner tally. These are development recordings. The result does not establish accuracy on unseen matches. No broadcast scores were used for inference.

## Repeatable checks

Run the sequence checks with the project's test environment.

```bash
python -m pytest -q pbbase/tests/test_service_sequence.py
```

The regression suite includes a direct test of the sequence logic, a second pass from synthetic tracking through the same analyzer and score timeline used by Clip Lab, and checks for interrupted video, wrong service lanes and manual decisions.

For the existing video regression checks, run the following from the project root where the original clips, saved tracking and weights are installed.

```bash
python scripts/check_rally_regressions.py
```

The video regression command compares each entry against its stored expected decisions. Its per-entry regression count has a different denominator from the deduplicated winner counts above.

## Rally endings and continuity

The next pass checks for an actual net deflection and a low rebound, a return falling short on the hitter's side, and a wide shot that visibly leaves the playable area. A separate check looks for a continuous flight through a slow apex before treating it as a new serve. If a disputed rally is followed by a verified change of serving team after server two, Clip Lab can resume on the receiving team's first server. The total stays provisional and no point is added for the disputed rally.

| Saved tracking with source replay | Before ending changes | After ending changes |
|---|---:|---:|
| Correct automatic winners with matching reason | 48 | 53 |
| Incorrect automatic winners | 0 | 0 |
| Pending review | 10 | 5 |

The same 58 unambiguous labels and exclusions above apply. Three net faults, one unreturned shot and one wide exit were resolved. All previous correct calls were preserved. The wide call is an inference from a tracked volley, an uninterrupted arc, motion out of reach and no continuation. Its actual landing was off camera. Winner agreement does not measure exact timing or entire-match scoreboard accuracy.

Fresh perception ran on seven recordings without saved court pins. All three net faults were also called correctly on those new tracks. A difficult far-side double bounce remained unresolved. Of three additional recordings without verified labels, one had an automatic call and two needed review. One switched camera angles mid-rally. The other had a slow lob that was originally split into two rallies. After the continuity fix, the lob stayed in one rally. Comparing restart detection on 154 distinct tracking inputs found only that one changed split. These inputs include the 61 unique tracking files from the regression manifest.

The far-side replay checks gaps in steep flights, including vertical travel with no horizontal movement. It requires source pixels near the proposed turn and checks player overlap, motion and camera continuity. In an additional check removing the proposed contact frames from the input observations, this extra pass recovered five of 144 previous far-side ground candidates at the original frame. Those candidates came from the tracker, not human labels. This narrow test does not measure overall bounce recall. The extra pass found no new ground calls in the seven unmodified fresh tracks.

The 13 recordings reserved for blind evaluation still lack verified labels. They were kept out of development and scoring runs. Automatic scoring across unseen games remains unverified.

Run the targeted checks with the project test environment.

```bash
python -m pytest -q pbbase/tests/test_ending_evidence.py pbbase/tests/test_continuous_lob.py
```
