# PickViz minimap and Ball X-ray review

_31 December 2026 · Focused review of court projection, video overlays, saved telemetry, and playback in both Clip Lab layouts. Source references marked “before” refer to commit `8f90bee`._

## Summary

The original camera reticle and two minimaps could show different positions for the same detection. X-ray also dropped some observations that the video displayed. The replacement uses a shared position for each frame and shows when the estimate is less certain. Reprojection checks confirm agreement with camera detections. The physical accuracy of airborne depth still needs independent measurements.

| Severity | Findings | Result |
|---|---:|---|
| Critical | 0 | |
| High | 2 | Shared projection and gap handling implemented |
| Medium | 2 | Bounce placement corrected and older videos identified |
| Low | 0 | |

## Project map and scorecard

The Python pipeline in `pbbase/pipeline.py` detects and reconstructs the ball. The CLI and Clip Lab render H.264 video through `frontend/clip_score_review.py`. The X-ray request reads saved telemetry through `frontend/shot_view.py` and the browser draws it using `frontend/js/shot-court.js`. Both paths now call `build_court_track` in `pbbase/court/ball_view.py:160`. This display layer leaves detector weights, saved scoring inputs and score decisions alone.

| Area | Assessment | Evidence |
|---|---|---|
| Frame alignment | Good on tested clips | Both views agreed on positions and missing frames across eight saved streams. |
| Physical depth | Estimated | One image pixel constrains a ray. The fitted height and camera pose determine the court coordinates. |
| Compatibility | Mixed | New renders use the replacement. Saved MP4s contain the older graphics. Explicitly reviewed camera and shot pairs remain paired. |

## Findings

### High 1. The displayed flight could drift away from the detected center

The fit blends camera and motion estimates in `pbbase/tracking/ball_3d_tracker.py:652`. Before the change, `pbbase/court/broadcast_minimap.py:165` preferred the stored shadow and `frontend/shot_view.py:240` preferred the court position. Even when those fields matched, the fit could project tens of pixels away from the detector. This can change the apparent net crossing.

**Implemented fix.** `pbbase/court/ball_view.py:105` intersects the detected camera ray with the fitted height plane after checking the fit. For newly tracked moving-camera footage, `pbbase/pipeline.py:470` and `:751` also record a reference pixel when stabilization succeeds. Gross conflicts produce a gap. The regression at `pbbase/tests/test_shot_view.py:240` checks a synthetic crossing with a known near-side location and a biased fit. Confidence in the original discrepancy is high.

### High 2. Missing frames could appear as movement or a frozen ball

Before the change, `pbbase/court/minimap.py:60` allowed a 36-frame hold, and `pbbase/court/broadcast_minimap.py:183` extrapolated movement during gaps. X-ray skipped missing heights inside 3D paths at `frontend/shot_view.py:106`. A viewer could see three different accounts of a missed detection.

**Implemented fix.** The shared track keeps only short interpolations bracketed by compatible observations within 160 ms. A missing fix clears the marker. Cuts, track changes and impossible steps break trails. A single 2D estimate can appear as a hollow marker without fabricating a 3D segment at `frontend/shot_view.py:218`. Confidence is high.

### Medium 1. A player could displace a landing marker

Before the change, `pbbase/court/broadcast_minimap.py:284` relocated a landing pin if it overlapped a player. The connecting line was easy to miss in small videos.

**Implemented fix.** `pbbase/court/minimap.py:180` draws players first and centers the landing ring and current ball on the recorded bounce. Off-panel positions get a directional arrow. Confidence is high.

### Medium 2. A saved review may contain an earlier map

`frontend/serve.py:525` can reuse a completed manual review and its rendered video. Opening that MP4 cannot change its existing graphics.

**Implemented mitigation.** New renders record the court view version. `frontend/clip_score_review.py:1203` identifies older previews and `frontend/js/shot-view.js:123` shows a notice. To keep a previous review, upload the original as a new clip and select **Fresh run**. This also reruns detection and scoring. Confidence is high.

## Checks run

| Check | Result |
|---|---|
| Python suite in `pbbase/tests` | 2,385 passed and 9 subtests passed |
| JavaScript syntax and browser playback | Both modules passed Node syntax checks. Tested Classic and Simple in headless Chrome, including frame stepping, mobile layout, side view, path selection controls, and the 2D fallback. |
| Original saved rally from 30 December | 103 live frames agreed, including two recorded bounces. The example MP4 contains all 131 frames at 24 fps. |
| Eight saved telemetry streams, full spans without score-window trimming | 4,027 frames compared. Both views produced the same 2,817 locations and left the same 1,210 frames empty. The empty frames included 94 rows with a non-interpolated ball record. |
| Reprojection of the 2,074 retained, non-bounce, non-interpolated 3D observations | Median pixel residual fell from 4.02 to 0.008. The 95th percentile fell from 34.91 to 0.019 pixels. This measures consistency with the detector used to construct the ray. |
| Local tools | OpenCV, FFmpeg, pytest, Node, Chrome and git diff checks ran. Graphify and Ruff were unavailable. The code paths were mapped manually. |

The comparison used the 30 December upload, the three Rally clips beginning 0934, 0941 and 0945, Rally-review-ec074, Serve-review-10a8, Net-review-6639 and match_hd_1min. An empty frame can indicate no ball, a camera cut, a rejected fit or an unsupported interpolation. No ground-truth detection rate can be inferred from these counts.

## Recommended next checks

1. Label near/far side, lane, bounce and net-crossing frame on a held-out set with lobs, fast drives, occlusions and camera motion. Count incorrect side labels and missing positions separately.
2. Measure bounce distance error in feet against independently marked contacts. Check the four court pins and interior painted lines before attributing error to the detector.
3. For independently measured airborne depth, record synchronized views from two calibrated cameras.

The review did not retrain or benchmark the detector, reprocess the existing video library, or audit unrelated scoring, security and deployment code.
