# Simple rallies on one fixed camera

22 December 2026. The [diagnosis](baseline.md) records the pre-change failures and the [inventory](inventory.json) lists each source. The user-provided labels contain **11 verified rallies across eight unique recordings**. They do not identify a “clear” subset. All 11 count here, including both rallies with large tracking gaps. The hand-labelled cases are a separate rule test. Neither result estimates accuracy on unseen matches.

## Results on identical tracking inputs

| Scoring mode | Auto-called | Correct winners | Wrong awards | Reviews | CPU seconds | Wall seconds |
|---|---:|---:|---:|---:|---:|---:|
| [Automatic before](before.json) | 9/11 | 9 | 0 | 2 | 44.99 | 28.49 |
| [Automatic after](after.json) | 8/11 | 8 | 0 | 3 | 42.22 | 26.09 |
| [Configured before](configured-before.json) | 8/11 | 8 | 0 | 3 | 47.16 | 30.71 |
| [Configured after](configured-after.json) | 8/11 | 8 | 0 | 3 | 47.20 | 29.53 |

Automatic boundary matches stayed at 11/11 within 0.5 seconds. Configured matches stayed at 10/11. Its three review cards include a misplaced card in the portrait recording. That label has no matching decision, so the JSON counts two paired reviews, one missing label match and one extra review. No extra awards in either mode. All automatic winners also have the labelled reason.

CPU time is process time for scoring, video replays, website prediction and timeline application over all eight clips. It excludes initial tracking, model loading, hashing and label matching outside the evaluator. These are single runs on the same CPU affinity with the same input hashes. Small timing differences can be noise.

## Default Clip Lab evaluation

The [ordinary evaluator](default-run.txt) used the current output-JSON files and retracked the portrait video through all 470 frames because the saved track stopped at 299. It matched all 11 windows in both runs. Correct automatic awards stayed **8/11 → 8/11**, wrong awards **0 → 0**, review cards **3 → 3**. The corrected shoe switch and the newly deferred sideline flight offset each other. Mean frame error on the eight paired calls changed from 4.9 to 4.0, with a different set of called rallies. The CPU figures above use the matched frozen inputs and exclude retracking.

## What changed

- **Rule controls** went from [5/9](manual-before.txt) to [9/9](manual-after.txt) with no wrong winners. The legal serve control stays open. A short return, a short serve, an exact kitchen-line serve and a second bounce outside after a legal first bounce now score. A separate test verifies a directly observed dead ball and rejects loss of tracking. The ten controls including the legal serve took a median [5.61 CPU seconds before](control-before.json) and [5.62 after](control-after.json) over five runs after one warm-up, including fixture construction and integrated scoring.
- **Configured net fault** in `match_mlp.mp4` now awards B at 222 and plays through the first rebound at 233. The automatic scorer already had this outcome. The incoming ball at 204 and outgoing ball at 209 overlap the same A player. No paddle timestamp was created for 205–208. The continuous below-tape flight and visible near-side rebound corroborate the existing net-drop call. That evidence can settle this specific configured review without a separate mesh flag.
- **Shoe switch** in `upload_21041af2f4365c2e4d2a2062.mp4` now gives A a net win at 94 against label 96. The last measured B strike is at 83. The ball tracker jumps to footwear after 87. A bounded source replay follows the moving ball through the low at 94 and the subsequent low rebound. The pinned track previously got the right winner via a weak stop at 100. The [ordinary saved track before](current-before.json) was unresolved. The [same saved track after](current-after.json) now scores the replayed bounce.
- **Airborne exit** moved from an automatic award to mandatory review in both modes. This accounts for the loss of one correct automatic winner on the pinned tracks. The configured net-fault gain offsets it in configured scoring. The stricter policy did not improve total automatic coverage.

## Every remaining unresolved label

| Clip | Expected and detected end | Missing evidence and cause |
|---|---|---|
| `match_hd_1min.mp4`, rally 3 | A out at 1414. Automatic marker 1412, configured 1402 | **Tracking and contact detection.** Last logged hit A at 1356. No measured B hit followed by a confirmed out first bounce. Gaps surround 1403. The possible first turn projects in and the later one at 1427 overlaps a defender. No reliable serve pair. |
| `upload_a2b9a665e117b5021fe80d07.mp4` | A double bounce at 332. Automatic marker 332. Configured review at 86, window ends 246 | **Tracking, calibration and segmentation.** Missing direct samples 247–317 and 327–341, no supported last stroke after A at 103. The proposed turns at 332 and 372 have weak pixels, uncertain side and unresolved paddle reach. Configured scoring groups the early hypothesis instead of matching the final turn. |
| `upload_f458a9a94af226e322ef588a.mp4` | B out at 163. Review at 172 | **Detection limit and bounce-only rule.** Near volley 164, sideline crossing 172, last replay sample 179. The ball leaves the image in flight. No observed first bounce or next serve. The prior award was label-correct but used an airborne exit. |

## How to reproduce

Run from the project root with the project's Python environment and local model files. The audit script selects verified entries using the existing source manifest, checks the saved tracking and video hashes, and runs the existing Clip Lab evaluator without feedback. The regression manifest provides tracking paths and hashes only. Labels never select winners. See each JSON file for times, hits, bounces, tracking gaps and call evidence. Frame indices are zero-based and reported only for diagnosis.

```sh
export PICKVIZ_DEVICE=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset -c 0,1 python scripts/audit_simple_rallies.py /tmp/automatic.json
taskset -c 0,1 python scripts/audit_simple_rallies.py --configured /tmp/configured.json
python -m pbbase.tests.simple_events
python -m pytest -q pbbase/tests
python scripts/eval_scoring.py --clip-lab --automatic-doubles
python scripts/check_rally_regressions.py
```

The “before” runs used the working source copied before logic edits, including pre-existing local changes. Both modes use the same scoring engine and existing review store. Human edits take precedence and the score timeline is rebuilt from the opening state. Under doubles side-out rules a receiving-team win can change the server without incrementing the points. The next-serve check uses the serving order and refuses uncertain continuity. No frontend changes, model training, OCR or multicamera changes are part of this patch.

## Additional regression checks

The desktop project passed **1,900 tests and 9 subtests**, including 78 new tests and the existing replay test for `upload_04448bcb07166e58c447c4aa.mp4`. The test verifies Team B at 174 and paddle contact at 171. No change to existing test expectations. The workstation copy includes four local development videos and a full match trace used by two tests that the worktree lacks.

The [saved regression check](regressions.txt) covers 67 entries, some sharing footage. Running the same check on the pre-change snapshot found zero regressions. The final run **exited with two lost awards**, including the airborne out described above. The other change was [a net award before](review-before.json) that is [now in review](review-after.json) because contact 161 has no direct sample. The benchmark's saved expectations were preserved. No thresholds were tuned on this supplementary set.

Among the [39 additional review labels](additional-reviews.json), the final run produced 31 correct winners and reasons, one disagreement and seven reviews. These are separate from the 11 verified labels. Each row below uses the unique upload prefix. The linked JSON gives full names, observed contacts and gaps.

| Recording | Label frame → decision frame | Outcome and cause |
|---|---:|---|
| 2593de01 | 137 → 137 | **Detection and tracking.** B unreturned win expected. A hit at 107, no later floor event, missing observations at 119, 132 and 136. No actionable ending. |
| 1b99ba48 | 125 → 125 | **Detection.** A unreturned win expected. B hit at 76, bounce at 91, no later identified A strike and landing. |
| f8a06191 | 468 → 445 | **Conflicting labels and tracking.** The review reference says A out. The same recording in latest15_benchmark says B unreturned winner at 445. Scoring gives B. There are turns at 437 and 468 with a gap from 446 through 456. The pre-existing disagreement counts against the review reference. |
| 98bb1f4f | 180 → 180 | **Tracking.** A net win expected. B at 150, missing 161–172, no supported terminal drop or grounded turn. |
| fc862d6d | 382 → 382 | **Tracking.** A unreturned win expected. The last floor event is at 355. Loss at 379–381 prevents a clear ending. |
| 3532837d | 104 → 131 | **Detection and segmentation.** A net win expected. No confirmed stroke after 24 or floor event after 69. The window runs past the labelled ending. |
| 7d3a51ef | 158 → 158 | **Contact detection.** A unreturned win expected. B candidates at 103 and 109, last floor event at 74, no later grounded winning shot. |
| 397c92f8 | 162 → 161 | **Tracking and rules.** A net win expected. The last logged hitter is B at 107, with ground events at 124 and 161. Existing net and rebound flags support the old winner but the decisive sample at 161 is absent. The new missing-contact check requires review. |
