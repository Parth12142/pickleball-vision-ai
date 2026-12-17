# Rally detection checks and continuation notes

## Single-camera net faults, 17 December 2026

The five recent uploads were processed from the original video files on CPU
with automatic doubles, a blank opening score, no saved pins and no review
feedback. The Downloads file for `d6c18` was byte-identical to the old
render. Its overlays were excluded from inference. Both scoring versions used identical fresh tracks and original video.
Frame indices start at zero. The old automatic result for `385e` was a
review. The saved scoreboard separately contains a human-reviewed Team B
net fault at 215. That correction was left intact and excluded from both
runs.

| Upload prefix | Previous automatic result | New decision | End of replay | Second rebound |
| --- | --- | --- | ---: | ---: |
| `d6c18` | Review at 356 | B wins on a net fault at 321 | 327 | 338 |
| `84b2` | Review at 208 | B wins on a net fault at 160 | 166 | 179 |
| `385e` | Review at 215 | B wins on a net fault at 166 | 172 | 186 |
| `2b57` | Review at 394 | B wins on a net fault at 354 | 358 | 371 |
| `2d1e` | A wins on an out at 64 | Same call at 64 | 64 | — |

For `d6c18` the original tracking window ran from 14 to 356. After the
ball reappears behind the near player it rises below the tape, stops
moving sideways and drops. The score changes service from A to B at
13.375 seconds. The replay pauses at 13.625 seconds, removing 29 dead
frames (1.21 s). The first rebound and the next low bounce remain in the
audit. The contact timeline no longer counts the bounce at 338 as a
paddle hit. With the default 0–0–2 start the result is a side-out at 0–0–1.
This scoreboard does not read the score burned into the source video.

The new fallback runs only when the earlier rules have no resolution.
It checks the measured flight into a near player, the change of direction,
the calibrated net, two low rebounds and the lack of continued play.
For a gap or a track stuck on the player, a short replay seeks moving
yellow-green spots in the original frames and checks both ends against
the tracked ball. A cut, ambiguous spots, an unsupported gap, a crossing
or a single low bounce is insufficient. The replay check depends on a
clear view and ball color. It only adds near-side fault evidence. The
existing far-side rules still apply. A separate continuity check protects
a real return when the projected depth jumps at a receiver.

### Regression checks

- Re-scoring the 139 readable Desktop tracking files without video retained
  all 68 resolved outcomes at the same frame, including 32 out calls. The
  detector resolved two additional net faults from direct observations.
  Short replays supplied evidence on two more of the five recent uploads.
  These files contain duplicates and most lack reference labels.
- The 17 earlier labeled rallies across 14 recordings all retained both
  endpoints within 0.50 s. Nine of the 11 labeled winners and reasons were
  correct. This used previously generated CPU detections and fresh scoring.
  The second rally in `match_hd_1min` ends at 689 against reference 695.
- With the Desktop files at revision `392c0b9` plus the update, 1,272 tests
  passed including HTTP preflight. Two optional tests need an absent
  historical fixture. Supplying the older checkout's copy separately exposes
  a pre-existing bounce timing mismatch in `test_week4_day3` on both the
  unmodified Desktop version and the update. The timing test was left unchanged.
- The new five are development cases from a similar broadcast setup. They
  cannot establish accuracy on unseen matches. Keep whole new games aside
  and mark rallies before tuning further. Prioritize far-side net hits,
  returns that graze the tape but clear it, obscured players and balls
  whose color blends into the court.

The local artifacts in the Codex checkout under
`website-runs/net-check-20261217/` include the full render, a quarter-speed
ending, the old and new review files, telemetry, the comparison and the
Desktop patch. The earlier sections below record the previous worktree
and its original validation conditions.

## CPU update, 16 December 2026, verified 17 December 2026

The task is reliable rally timing on new doubles clips, even when the winner
is unclear. Work is in the Codex checkout ending in `7258/pickleball-vision-ai`,
based on `5ebb84c`. The separate Desktop checkout contains other edits.
Keep those edits separate. Run commands from this checkout with the project
Python environment activated.

### Fresh detection results

The CPU check covered 5,705 frames from 14 different files. It used automatic
doubles with a blank score, no saved calibration and no review feedback.
The reference timings stayed fixed throughout this CPU update.

| Timing on the same 17 labeled rallies | Before CPU update | Current |
| --- | ---: | ---: |
| Detected windows | 21 | 17 |
| Both endpoints within 0.50 s | 12 | 17 |
| Both endpoints within 0.25 s | 8 | 13 |
| Both endpoints within 0.10 s | 5 | 8 |
| Split F1 at 0.50 s | 63.2% | 100% |

The comparison starts with the version that first processed the screencast.
The earlier benchmark against Git revision `5ebb84c` is below. For 13 project
videos both trackers used identical fresh player and ball model detections.
The screencast was processed end to end on both versions. The check used
decoded timestamps and counted each label and prediction once. It included
a demonstration with no rally. The current mean absolute errors were 0.067 s
at the start and 0.145 s at the end. The largest errors were 0.267 s and
0.495 s respectively. The latest cut in `upload_771dd39c92257787a10dd727.mp4`
barely meets the half-second criterion.

The recordings were used during development. Their small number and shared
broadcast styles limit what these results say about new games. Future tests
should reserve whole games before changing the detector.

**Timing and scoring are separate checks.** On the 11 main labels with
verified outcomes, each version made nine correct winner and fault calls
from fresh tracking. Three review events remain in the current run,
including one disputed serve with a provisional ending. Using previously
saved tracks plus a complete run for a truncated video gave eight correct
calls and three reviews. Both screencast winners remain unconfirmed. The
blank score starts at 0–0 and does not read the broadcast graphic.

### Screencast check

| Rally | Visual reference | Before this CPU update | Current replay | Start and end errors |
| --- | --- | --- | --- | --- |
| 1 | 32–167 | 0–198 | 32–167, 1.399–7.235 s | 0.000 s, 0.000 s |
| 2 | 407–690 | 415–698 | 406–698, 17.709–30.574 s | −0.050 s, +0.318 s |

The first reference ends at the failed return. The second uses the visible
sideline exit because the landing is off camera. The second endpoint is an
estimate. The new replay matched both rallies, up from one of two. Four
direct player detections with two per side were present on all 420 labeled
frames, up from 284. This count measures coverage, not identity accuracy.

The 32.93 s WebM had 753 decoded frames. Its advertised rate would imply
998. Tracking took 270.44 s on CPU, scoring about 3 s and rendering about
17 s. The two replay buttons were checked in Chrome. The local folder
`website-runs/rally-check-20261216/` holds `output.mp4`, `rallies-only.mp4`,
`score_review.json`, telemetry, reference labels and a source hash. These
files stay outside Git. The same folder also contains `benchmark.json`
with the per-clip comparisons and `rally-detection.patch` for a clean
checkout of `5ebb84c`. The full render kept every source frame time relative
to frame zero. The highlights kept all 429 frames from the two inclusive
predicted windows with the original timing within each rally.

### Implementation and checks

- Calibrated doubles tracking reserves two slots per half. A cropped head
  at the bottom edge can no longer take the missing far receiver's slot.
- Sparse baseline ball detections can establish a descending release before
  a continuous opening flight. They never award a point. Real timestamps
  govern track gaps and variable-rate boundary comparisons.
- A visible incoming flight can rule out a false serve when the ball's
  estimated court depth jumps. Short handling movements and one-sided
  activity in a severely distorted close-up have additional checks.
- The replay ends before a sequence of diminishing dead-ball bounces.
  The net replay retains the last verified drop by the post. A disputed
  serve and its linked outcome can share a single replay while the dispute
  stays open. The original tracking window remains available for inspection.
- The detector no longer splits the rally in `match2` at a return, or
  the second rally in `match_hd_1min` when the receiver advances. It also
  rejects the vertical dribble before the opening serve in the clip with
  reference frames 183–420. The net-post ending in the additional set now
  reaches frame 136 instead of 128. The practice clip has no detections.
- Without video replays, all 114 readable saved tracking records retained
  the same call times, winners and fault types as before this CPU update.
  This comparison includes duplicates and has no ground truth for most
  clips. The `match11` tracking file contains a filename only. The video is
  byte-identical to `match1`, which is included.

### Reproduce or continue

Run `python frontend/serve.py` in this checkout and use Clip Lab at
`http://localhost:3000`. Select doubles, leave the score blank and run the
full recording. Use **Play rally** for the detected span. **Replay ending**
and the frame controls are available for manual verification.

```bash
python scripts/eval_scoring.py --clip-lab --automatic-doubles --boundaries-only
python scripts/eval_scoring.py --clip-lab --automatic-doubles --boundaries-only \
  --ground-truth tests/rally_boundaries.json
run=website-runs/rally-check-20261216
python scripts/eval_scoring.py --clip-lab --automatic-doubles --boundaries-only \
  --ground-truth "$run/labels.json" --telemetry-dir "$run" \
  --clips-dir "$HOME/Videos/Screencasts"
```

Use `--fresh` in place of any `--telemetry-dir` to include perception.
The next priority is collecting independent full games with manually marked
starts and ends. Include pauses, practice, camera changes, occlusions, long
lobs and short failed returns. Track split and merged rallies, early and late
endpoints and unconfirmed winners separately. Keep unresolved winners open
when a player blocks the contact or the ball lands off camera. A GPU would
speed up tracking and allow testing larger inputs and additional passes.
Measure each change on held-out games before enabling it by default.

### Local verification state

The main set with a supplied starting score also matched 11 of 11 windows.
It had seven correct winner and reason calls and four correct final scores
in eight videos. The configured score benchmark still reports one missed
outcome without an on-time review. Playback at the base of the net ends at
233 in `match_mlp`. The provisional score stays anchored at contact.

The test run passed 1,135 tests, including a separately run localhost
preflight and the two optional historical tests. The historical fixture was
restored locally from the existing project copy to the ignored file
`data/match1_full_telemetry.json`. It identifies the far server as P4.
A new detection run assigns that same person P3, as did the earlier tracker.
The old tests require their original file. Eleven stored playbacks changed
for the net drop, including ten repeated cases. No saved call changed in
the automatic tracking-only comparison.

The 17 December check confirmed all 14 source hashes, decoded the full and
highlights videos, and checked both replay controls in Chrome. The code
patch was applied in a temporary copy of the files from `5ebb84c` and
checked byte for byte against this checkout.

### Next work

1. Label unseen full games in the format of `tests/rally_boundaries.json`
   before looking at predictions. Use the independent evaluation below.
2. Inspect the largest errors in `benchmark.json` at normal speed and
   frame by frame. The four outside 0.25 s involve the start of the third
   one-minute-match rally, two delayed endings and the screencast exit.
3. For winner estimation, measure paddle contact and whether the ball
   lands in view. Keep a separate review queue for obscured impacts and
   offscreen landings. Check any changes against both score modes.
4. For a local rerun of this specific comparison, the temporary folder
   `/tmp/rally-cpu-Am9C6QgJ` contains `base/` (before the CPU update),
   `prior/`, `telemetry/`, raw detector caches and `finalfresh.py`.
   Temporary files can disappear. The main reproducible commands above
   use the project and the local results folder.

## Earlier benchmark before the CPU update

Clip Lab was run in automatic doubles mode with a blank starting score and
without saved review feedback. A match requires both the start and the end
to be within 0.5 seconds of the labeled frames, rounded to the nearest frame.
Pairing follows video order and uses each rally at most once. Split F1 is
twice the number of matches divided by the total labeled and detected rallies.
An empty practice clip contributes any false detections to that denominator.

| Local regression set | Labeled rallies | Before (5ebb84c) | After |
| --- | ---: | ---: | ---: |
| [Main set](../tests/ground_truth.json), 8 videos | 11 | 9 of 11 detected windows matched (81.8% F1) | 11 of 11 matched (100%) |
| [Additional set](../tests/rally_boundaries.json), 5 videos including a demonstration | 4 | 3 of 5 matched (66.7% F1) | 3 of 4 matched (75.0%) |
| Combined | 15 | 12 of 16 matched (77.4% F1) | 14 of 15 matched (93.3%) |

Both versions used the same corrected labels, input tracks and tolerance.
The old main result with the original labels and partial tracking was 8 of 11.
These examples informed development. Their performance does not establish
accuracy on new games.

## What changed

- In `match_hd_1min.mp4`, the second rally now starts at frame 380, one frame
  before the visible serve. The earlier window began during setup at 280.
- A copy trimmed by seven frames (`upload_b52a47db1a6b67ced3425651.mp4`)
  now produces four windows instead of seven. All four still require review
  and the endpoints vary between encodings. This copy is excluded from the totals.
- In `upload_a2b9a665e117b5021fe80d07.mp4`, the last direct observations
  extend the review from frame 246 to 326. The gap stays visible to the reviewer.
- The baseline demonstration in `test_pro_tour_rally.mp4` produces no rally.
  The timing miss at that stage was `upload_8b8e5ad9f4b1d849fc147867.mp4`.
  The detector returned frames 27–128 against a label of 32–140. At 22.18 fps,
  the end is 0.54 seconds early, one frame beyond the allowed difference.

On the main set, automatic doubles called eight winners and reasons correctly
and sent three to review, unchanged on identical inputs. With a supplied
starting score and serve, 10 of 11 windows matched, seven outcomes were
correct and four of eight final scores matched. The configured review on
`match_mlp.mp4` was outside the timing tolerance.

## Video label review

Frames are inclusive and start at zero. The second serve in `match_hd_1min.mp4`
was moved from 600 to 381 after viewing the contact and return. In
`match_mlp.mp4`, play continued after frame 25. The two overlapping entries
were replaced by one rally ending in a net fault at 234. In
`upload_a2b9a665e117b5021fe80d07.mp4`, the serve was returned after frame 85.
The second bounce at roughly 332 is estimated from the descent and rebound
because the tape hides contact. The saved file stopped at 300 frames, so
both comparisons used the same full 470-frame tracking run.

The additional set records timings only. Its companion SHA-256 manifest
identifies the recordings. The four rally labels were marked from video
before evaluating the set. The demonstration was used to refine the filter.

## Independent evaluation

Collect separately labeled games across courts, camera angles, lighting and
frame rates. Keep footage from each game together, including re-encodings,
and exclude all development games. Include no-rally footage and label every
rally in each test video. Use the additional set as the JSON format example.

```bash
python scripts/eval_scoring.py --clip-lab --automatic-doubles --boundaries-only \
  --fresh --exclude-reviewed --min-verified-rallies 200 \
  --clips-dir /path/to/independent/clips --ground-truth /path/to/independent/labels.json
```

The minimum is checked after removing exact duplicate files and previously
reviewed recordings. It cannot detect other encodings or guarantee independence.
Use `--leave-one-out` to inspect sensitivity to individual videos. The local
sets are too small for the 200-rally check.
