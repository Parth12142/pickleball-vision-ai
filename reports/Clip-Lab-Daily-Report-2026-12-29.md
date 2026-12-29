# PickViz Clip Lab daily report

**29 December 2026** · Installed and tested on the local website

Clip Lab now returns the scored video first. Users can select **Run X-ray** to build a synchronized court replay from the saved tracking. The review screen shows separate times for tracking, rally analysis and X-ray.

**Key finding.** Repeating the same clip with detector results still in memory cut analysis time from 100.85 s to 13.56 s in one test. A new clip still needs full detection. First-time processing remains the main performance issue.

## What changed

- **Main analysis** tracks players and the ball, checks bounces and contacts, identifies rallies, calculates the score and exports the scored video. The main pass retains the 3D checks used in scoring.
- **Optional X-ray** loads the saved observations and builds the replay paths only on request. The browser loads the 3D court at that point. This avoids another upload and a second detector run. Hiding X-ray returns to the scored video at the same playback position.
- **Replay controls** follow one ball with a short trail, show all paths on request and support baseline, side and top views. Users can rotate the court, select a shot and step through frames. Short gaps filled by interpolation are marked.
- **Processing improvements** reuse detector results for identical image pixels, model and settings. The cache is bounded and held in memory. Tracking and scoring still run again. Compatible constant-frame-rate videos now go straight to H.264 during rendering. Variable-frame-rate videos retain the timestamp-preserving export path.

## Single-camera review

The test source was `Screencast From 2026-12-25 15-08-35.webm`. Clip Lab analyzed 183 frames at 24 fps and 1336 × 746 pixels, about 7.6 seconds of video.

The automatic run reported 72.7% ball coverage and one bounce. Manual review corrected the serve toss, the missed first bounce and the final shot path. The reviewed replay contains **five shots and three bounces**. These corrections apply to this clip. The original automatic observations remain available.

| Event | Frame numbers, starting at zero |
| --- | --- |
| Paddle contacts | 16, 40, 71, 94, 105 |
| Ground bounces | 34, 62, 121 |
| Interpolated ball positions | 38, 94, 95, 96 |

The replay covers 106 frames from the serve through the last bounce. A single camera provides an estimate of ball height and depth. The reviewed paths do not establish automatic accuracy on other clips.

## Performance measurements

| Measurement | Time | Scope |
| --- | ---: | --- |
| Original saved analysis | 98.40 s | Historical result displayed for the reviewed clip |
| First analysis in the repeat test | 100.85 s | Full CPU analysis of all 183 frames |
| Repeat with cached detections | 13.56 s | Same clip, same model settings, same server process |
| X-ray from automatic tracking | 18.56 to 20.32 ms | Server time to load saved data and prepare paths |
| X-ray from reviewed paths | 9.94 to 11.95 ms | Server time in the two live interfaces |

The paired analysis runs saved 87.29 s, or 86.6%, on the repeat. Cache entries may expire or disappear after a restart. The X-ray timer excludes network transfer and browser drawing. The original saved time and the paired benchmark come from separate runs.

### Original analysis breakdown

| Stage | Time |
| --- | ---: |
| Ball detection and tracking | 72.56 s |
| Player detection and tracking | 13.84 s |
| Bounce and 3D contact checks | 4.81 s |
| Court calibration | 0.04 s |
| **Tracking subtotal shown in the review** | **91.25 s** |
| Rally analysis and scoring | 1.46 s |
| Scored video render | 4.13 s |
| Initialization and remaining overhead | 1.56 s |
| **Main analysis total** | **98.40 s** |

In a separate export-only comparison, the original export took 3.59 s and the single-pass export took 3.11 s. Both outputs contained 183 frames at 24 fps.

### CPU and validation

Tests ran on an Intel Core i5-11400 with 12 logical processors. During local Chrome playback, the video alone used about 1.56% of total CPU, follow mode used 1.80% and all paths used 2.08%. Chrome reported no dropped frames. The idle server used 0% over a five-second sample.

- A 36-frame tracking test took 15.03 s with 12 logical processors available and 17.81 s with four. The tracking data matched. This short sample cannot establish how every system load affects accuracy.
- The two full runs produced matching frame data, bounces, contacts, score events and X-ray paths. All 114 selected regression tests passed in both the development and desktop copies.
- Live browser checks covered both review interfaces, desktop and mobile layouts, frame stepping, camera changes, repeat requests and recovery after a failed X-ray request. The main analysis time stayed unchanged.

**Next priority.** Profile ball detection across new, unseen clips. Measure first-run time and compare missed contacts and bounces against manually reviewed frames before changing model settings.

## Local deliverables

- [Open the saved review and choose Run X-ray](http://localhost:3000/simple/?review=upload_e111b36a94c14d5ab2f30486.mp4)
- [Watch the side-by-side replay](http://localhost:3000/outputs/Ball-Xray-2026-12-25-15-08-35.mp4) · H.264 MP4, 1920 × 864, 24 fps

Both links use the local PickViz server. The saved score review and tracking files are in `output-JSON/` under the clip identifier `upload_e111b36a94c14d5ab2f30486`.
