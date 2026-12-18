# Pickviz validation · 18 December 2026

[Open the two ending reviews](../../outputs/endings_1218/index.html) · [Watch the video](../../outputs/endings_1218/endings.mp4) · [Inspect motion evidence](../../outputs/endings_1218/endings.json)

**The broader replay located all 11 rallies and automatically scored 9 correctly.** Both remaining calls are in review. The earlier version ended the phone rally 86 frames early. The new version identifies the labeled review frame. Neither uncertain ending counts as an automatic success.

## Two disputed endings

| Recording | Evidence from the video | Decision |
| --- | --- | --- |
| `upload_a2b9a665` | The last continuous track stopped at 246. Two short fragments at 318–326 and 342–348 anchor 43 additional motion positions at 291–317 and 349–364. Fitting the two adjacent arcs and checking changes behind the mesh identifies a low turn at 332. Weaker motion suggests another at 372. | The verified label credits Team A with a double bounce at 332. The footage suggests a missed return on the far side. It leaves the order of the contacts in doubt. Review 332 and 372 before awarding a point. |
| `match_hd_1min`, rally 3 | Weak motion at 1401–1407 puts the low turn beside a far player's shoe at 1403–1404. Ten additional motion positions at 1416–1425 show the ball rising and falling above the baseline in the image. The 3D model estimates a height of 3.2 ft at 1412. The [broadcast graphic](graphic.json) changes from 6–6 to 7–6 at the first confirmed sample at 1512. | Team A won according to the broadcast. The verified label says out at 1414. A landing after a deflection and an unreturned in-court bounce are difficult to distinguish. The scorer cannot verify last touch and an out landing. The graphic check uses the project's existing team mapping and stays outside automatic scoring. |

The 15.8-second silent video plays at quarter speed. Green rings indicate detector observations, blue indicates motion and amber indicates weaker local changes. No artificial ball positions were written into the original tracking. The new replay reads source frames only for unresolved cases. All 474 exported frames decoded, and desktop playback, jumps, single-frame controls and the 390-pixel layout passed in Chrome.

## Separate development checks

| Check | Result |
| --- | --- |
| [Desktop suite](pytest.log) | 1,381 passed plus 9 subtests, up from 1,362 plus 9. No failures or skips. |
| [Development](development.json) | 18/18 correct winners and reasons across 15 clips, 18/18 matched windows. No double bounces in this manifest. |
| [Broader replay](scoring.log) · [before](scoring_before.log) | 11/11 matched windows, up from 10/11. Both unresolved outcomes now matched to review. 9/9 automatic decisions correct, 9/11 coverage, unchanged. |
| [Boundary-only](boundaries.log) | 4/4 positive windows, zero extras including the empty clip. |
| [Bounce benchmark](bounces.json) | 6 correct, zero extra or missed. No leaks from 3 dribbles or 8 paddle contacts. Mean error 0.29 ft. |
| [Double-bounce calibration](calibration.json) · [with source replay](calibration_replay.json) | 45 true negatives, 1 false negative, no automatic positives. The new review cue matched the sole positive and none of the 45 negatives. Precision for automatic double bounces is undefined. |
| [Recent uploads](../../outputs/validation/index.html) | Rebuilt video and JSON matched the existing outputs byte for byte. 17/18 automatic calls measures coverage. The existing saved label disagreement remains visible. |

The new automatic double-bounce path requires a verified first landing, a continuous measured low point in both image space and fitted height, a gravity-consistent hop, a return check and separation from players. Synthetic cases exercise the new path. Real positive coverage remains unproven. No labels, manual reviews, footage, calibration files or weights were replaced. The active ball model remains `ball_yolo26_tuned.pt`.

**No blind accuracy was measured.** These overlapping development sets use existing project footage. The independent 200-rally protocol remains pending. Do not pool the counts.

## CPU comparison

Each run scored the same eight clips using the same saved telemetry and source videos, automatic doubles, website predictions, active model and disabled review feedback. Times include verification, targeted video replay and scoring. They exclude initial tracking, model construction, source hashing and telemetry loading. CPU time sums work across threads. The wall time measures elapsed time. Each row reports the median of three runs. The total is the median of the three sums.

| Measure | Before | Final | Change |
| --- | ---: | ---: | ---: |
| Total CPU | 121.41 s | 86.21 s | -29.0% |
| Total elapsed | 17.44 s | 13.24 s | -24.1% |
| `d1571ee5ea99f` | 3.75 s | 3.30 s | -12.2% |
| `match1` | 0.05 s | 0.03 s | -35.3% |
| `match2` | 19.63 s | 12.55 s | -36.0% |
| `match_hd_1min` | 45.54 s | 36.79 s | -19.2% |
| `match_mlp` | 0.04 s | 0.04 s | -3.6% |
| `f458a9a94af22` | 2.43 s | 2.27 s | -6.5% |
| `21041af2f4365` | 12.84 s | 12.99 s | +1.2% |
| `a2b9a665e117b` | 36.05 s | 18.03 s | -50.0% |

[Before](cpu_before.json) · [Final](cpu_final.json) · [First optimization pass](cpu_first_pass.json). The per-recording rows show CPU seconds. The original code was Desktop commit `9ee8cf5`. Small CPU scoring crops up to 96 px now use 320 px inference. Other patch paths retain 640 px. A faster replay can change which tiny objects are recovered. These measurements establish neither end-to-end speed nor unseen accuracy.

## Reproduction

Run from the active Desktop root. Use a new output path for each timing or video run. For the before run use the same timing harness against the unmodified revision.

```bash
python -m pytest -q pbbase/tests
python scripts/benchmark_rallies.py --manifest tests/latest15_benchmark.json
python scripts/eval_scoring.py --clip-lab --automatic-doubles --telemetry-dir outputs/validation/tracked --telemetry-dir output-JSON
python scripts/eval_scoring.py --ground-truth tests/rally_boundaries.json --boundaries-only --clip-lab --automatic-doubles --telemetry-dir output-JSON
python scripts/benchmark_bounces.py data/bounce_benchmark.json --mode reanalyze
python scripts/step5_calibration.py evaluate --csv reports/step5_labels.csv --telemetry-dir outputs/validation/tracked --replay
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 python scripts/benchmark_scoring_cpu.py --output /tmp/pickviz_cpu_repeat.json
python scripts/review_temporal_endings.py outputs/validation/tracked/upload_a2b9a665*_base_telemetry.json output-JSON/match_hd_1min_base_telemetry.json --output outputs/endings_repeat
python scripts/probe_broadcast_overlay.py clips/match_hd_1min.mp4 --output /tmp/pickviz_graphic_repeat.json
```
