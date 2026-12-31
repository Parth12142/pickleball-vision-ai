# PickViz minimap and Ball X-ray review

_31 December 2026 · Focused review of court projection, video overlays, saved telemetry, and playback in both Clip Lab layouts. Source references marked “before” refer to commit `8f90bee`._

## Summary

The original camera reticle and two minimaps could show different positions for the same detection. X-ray also dropped some observations that the video displayed. The replacement uses a shared position for each frame and shows when the estimate is less certain. Reprojection checks confirm agreement with camera detections. The physical accuracy of airborne depth still needs independent measurements.

| Severity | Findings | Result |
|---|---:|---|
| Critical | 0 | |
| High | 3 | Shared projection, gap handling and a general flight check implemented |
| Medium | 2 | Bounce placement corrected and older videos identified |
| Low | 0 | |

## Project map and scorecard

The Python pipeline in `pbbase/pipeline.py` detects and reconstructs the ball. The CLI and Clip Lab render H.264 video through `frontend/clip_score_review.py`. The X-ray request reads saved telemetry through `frontend/shot_view.py` and the browser draws it using `frontend/js/shot-court.js`. Both paths now call `build_court_track` in `pbbase/court/ball_view.py:202`. This display layer leaves detector weights, saved scoring inputs and score decisions alone.

| Area | Assessment | Evidence |
|---|---|---|
| Frame alignment | Good on tested clips | Both views agreed on positions and missing frames across eight saved streams. |
| Physical depth | Estimated | One image pixel constrains a ray. The fitted height and camera pose determine the court coordinates. |
| Compatibility | Mixed | New renders use the replacement. Saved MP4s contain the older graphics. Explicitly reviewed camera and shot pairs remain paired. |

## Findings

### High 1. The displayed flight could drift away from the detected center

The fit blends camera and motion estimates in `pbbase/tracking/ball_3d_tracker.py:652`. Before the change, `pbbase/court/broadcast_minimap.py:165` preferred the stored shadow and `frontend/shot_view.py:240` preferred the court position. Even when those fields matched, the fit could project tens of pixels away from the detector. This can change the apparent net crossing.

**Implemented fix.** `pbbase/court/ball_view.py:115` intersects the detected camera ray with the fitted height plane after checking the fit. For newly tracked moving-camera footage, `pbbase/pipeline.py:470` and `:751` also record a reference pixel when stabilization succeeds. Gross conflicts produce a gap. The regression at `pbbase/tests/test_shot_view.py:240` checks a synthetic crossing with a known near-side location and a biased fit. Confidence in the original discrepancy is high.

### High 2. Missing frames could appear as movement or a frozen ball

Before the change, `pbbase/court/minimap.py:60` allowed a 36-frame hold, and `pbbase/court/broadcast_minimap.py:183` extrapolated movement during gaps. X-ray skipped missing heights inside 3D paths at `frontend/shot_view.py:106`. A viewer could see three different accounts of a missed detection.

**Implemented fix.** The shared track keeps only short interpolations bracketed by compatible observations within 160 ms. A missing fix clears the marker. Cuts, track changes and impossible steps break trails. A single 2D estimate can appear as a hollow marker without fabricating a 3D segment at `frontend/shot_view.py:218`. Confidence is high.

### High 3. The right image pixel can still land on the wrong side of the net

In the supplied export, the map showed the near kitchen at 3 seconds and near left at 5 seconds. A fresh run on the matching clean recording placed the ball at 7.93 feet high at 5 seconds. The ray then intersected the near court even though the return had reached the far player. The fit had missed the low turn and the following far-side strike.

The display now checks the observed motion, player reach and travel time in `pbbase/court/flight_depth.py`. With enough evidence it splits the flight into shorter arcs and recomputes depth on the original camera rays. It limits pre-serve motion to the observed server during a supported setup. Both views flag the resulting positions as estimates. X-ray omits speed values from the superseded fit and stops assigning the incoming team's color at an inferred strike. These visual estimates never add bounce calls or modify scoring.

The original correction required a particular sequence ending in a near-side hit. The current implementation works from measured contacts and landings on either side. Each continuous track is evaluated independently. The solver compares gravity arcs and horizontal travel on the camera rays and penalizes unnecessary changes of direction. It uses presentation times and player positions without relying on team names, clip identifiers or fixed event frames.

When the detector pixel and 3D fit conflict, an area estimate requires three consecutive direct observations with agreement on the highlighted area. It carries no height, speed or heading. Camera cuts, track changes, long gaps, or insufficient evidence prevent a new flight from being fitted. A detector miss or a poorly calibrated court can still leave a gap or a wrong location.

### Medium 1. A player could displace a landing marker

Before the change, `pbbase/court/broadcast_minimap.py:284` relocated a landing pin if it overlapped a player. The connecting line was easy to miss in small videos.

**Implemented fix.** `pbbase/court/minimap.py:180` draws players first and centers the landing ring and current ball on the recorded bounce. Off-panel positions get a directional arrow. Confidence is high.

### Medium 2. A saved review may contain an earlier map

`frontend/serve.py:525` can reuse a completed manual review and its rendered video. Opening that MP4 cannot change its existing graphics.

**Implemented mitigation.** New renders record the court view version. `frontend/clip_score_review.py:1203` identifies older previews and `frontend/js/shot-view.js:123` shows a notice. To keep a previous review, upload the original as a new clip and select **Fresh run**. This also reruns detection and scoring. Confidence is high.

## Checks run

| Check | Result |
|---|---|
| Python suite in `pbbase/tests` | 2,462 passed and 9 subtests passed |
| JavaScript syntax and browser playback | Both modules passed Node syntax checks. Tested Classic and Simple in headless Chrome, including frame stepping, mobile layout, side view, path selection controls, and the 2D fallback. |
| Supplied 10-second rally | Both views agreed for 198 displayed frames. Frame 72 showed far left moving toward the near side. Frame 120 showed far left moving toward the far side. The score timeline marked the final 43 frames inactive. |
| Synthetic flights in `pbbase/tests/test_flight_depth.py` | 54 straight volley, diagonal volley and serve cases with known endpoints and 18 cases with missed strikes. Three camera poses, two directions, 24/30/60 fps. The suite also covers high lobs, inconsistent player evidence, track breaks and preservation of landing markers. |
| Fresh Clip Lab tracking with automatic court calibration | Two additional recordings were analyzed in isolation and re-rendered through the shared display code. Both displays agreed on 166 and 137 displayed frames respectively. Chrome checked frame stepping, side view, phone layout and eight event jumps. |
| Development recording from the project bounce benchmark | Distance from the map to the three marked landings was 0.45, 0.10 and 0.04 feet at the closest presentation timestamps. |
| Variable-rate recording from the benchmark's unseen split | Errors on its three marked landings were 0.05, 0.04 and 0.03 feet. The near volley after a recorder pause used an area estimate. This recording informed that safeguard and is no longer independent evidence for it. |
| Original saved rally from 30 December | 103 live frames agreed, including two recorded bounces. The example MP4 contains all 131 frames at 24 fps. |
| Eight saved telemetry streams, full spans without score-window trimming | 4,027 frames compared. Both views produced the same 2,829 locations and left the same 1,198 frames empty. The empty frames included 86 rows with a non-interpolated ball record. |
| Reprojection of 2,083 retained, non-bounce, non-interpolated 3D observations with source heights | Median pixel residual fell from 4.05 to 0.008. The 95th percentile fell from 36.18 to 0.019 pixels. This measures consistency with the detector used to construct the ray. |
| Local tools | OpenCV, FFmpeg, pytest, Node, Chrome and git diff checks ran. Graphify and Ruff were unavailable. The code paths were mapped manually. |

The comparison used the 30 December upload, the three Rally clips beginning 0934, 0941 and 0945, Rally-review-ec074, Serve-review-10a8, Net-review-6639 and match_hd_1min. An empty frame can indicate no ball, a camera cut, a rejected fit or an unsupported interpolation. No ground-truth detection rate can be inferred from these counts.

## Cross-clip comparison

The before and after comparison covered 269 readable saved streams from `output-JSON` and `datasets/youtube_dev/tracked_after`, excluding the supplied example. One malformed telemetry file was skipped. Removing exact duplicates of the ball pixel sequence left 193 sequences and 65,487 frames. Different encodings or detector runs can still represent the same game.

| Check | Earlier correction | General flight check |
|---|---:|---:|
| Frames with a displayed location | 49,605 | 49,775 |
| Marker on the recorded hitter's half at contact | 1,020 | 1,042 |
| Marker on the opposite half at contact | 34 | 26 |
| No marker at contact | 48 | 34 |

The comparison used 1,102 recorded paddle contacts. All 903 recorded ground bounce markers were unchanged. The updated checks added 175 displayed frames and removed five. These counts measure agreement with the project's contact records, which also help constrain the estimate. They cannot establish true airborne accuracy. The comparison did not use the independent Step 6 holdout.

## Recommended next checks

1. Label near/far side, lane, bounce and net-crossing frame on a held-out set with lobs, fast drives, occlusions and camera motion. Count incorrect side labels and missing positions separately.
2. Measure bounce distance error in feet against independently marked contacts. Check the four court pins and interior painted lines before attributing error to the detector.
3. For independently measured airborne depth, record synchronized views from two calibrated cameras.

The review did not retrain or benchmark the detector, reprocess the existing video library, or audit unrelated scoring, security and deployment code.
