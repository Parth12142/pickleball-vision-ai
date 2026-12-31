# Pickviz daily report

**30 December 2026**

## Live tracking on the current PC

Pickviz Live tracks players and the ball during playback. Across three runs of a 5.46-second clip, all 34 AI results matched their frames. Gaps in ball tracking remain.

## What changed today

- **Built a separate tracking website.** Pickviz Live runs on port 3100 and uses the existing ball and player models. The Clip Lab demo on port 3000 keeps its original analysis and scoring workflow.
- **Fixed clip setup and court calibration.** Users can open a new clip, mark the four outer corners in any order and start tracking. We checked the start button, calibration, pause, seeking and restart in the browser.
- **Matched results to the right frames.** One marker had appeared ten frames late and 204 pixels from the ball. The browser now holds frames for 600 ms to one second and discards results that arrive too late.
- **Added motion estimates between AI updates.** Solid outlines show AI detections. Dashed outlines show estimates based on visible movement. If the tracker loses the ball, it hides the marker. Users can switch to analyzed frames only.

## CPU results

We tested a 131-frame recording at 24 frames per second on an Intel Core i5-11400. All three runs used OpenVINO and the same 1336 x 746 video.

The median display delay was **630 ms** from browser capture to display. The end-of-run AI rate was **1.9 to 2.0 updates per second**. Total playback time was **6.03 to 6.16 seconds** including the buffer.

Clip Lab took 37.76 seconds to analyze all 131 frames and render a replay. It flagged the landing for review. Live sampled frames for a preview and left scoring to Clip Lab.

| Run | Displayed | AI frames | Detected | Estimated | Blank | Delay | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 123 | 11 | 10 | 64 | 49 | 627 ms | 6.03 s |
| 2 | 124 | 12 | 11 | 72 | 41 | 627 ms | 6.07 s |
| 3 | 121 | 11 | 9 | 51 | 61 | 646 ms | 6.16 s |

AI frames count model responses. Detected and Estimated count ball markers. Blank means no marker. Delay is the median for each run.

Live displayed 368 of 393 source frames across three runs. The ball had a marker on 217 displayed frames (59%). Of those markers, 30 came from the AI and 187 came from motion estimates. The other 151 displayed frames had no ball marker.

Clip Lab placed the serve at frame 28. The ball marker appeared on 19 of 78 displayed frames before the serve (24%) and 198 of 290 during the rally (68%). All three runs lost the marker on frames 3 to 22.

All 368 displayed frames showed four player markers. The percentages measure visibility. We need human labels to verify ball positions and player IDs.

## Documentation completed

We produced a CPU test report and a six-page implementation and user guide with calibration screenshots and a fillable sheet for comparing ball models.

- [CPU test report](../output/pdf/Pickviz-Live-Tracking-Report.pdf)
- [Implementation and user guide](../output/pdf/Pickviz-Live-Implementation-and-User-Guide.pdf)

## Next test

Record a rally with a fixed camera. Label the ball and players by hand and compare both models on the same frames before switching.

**Test reference.** The source clip was `upload_28ff2ed1cb5ce6330a7bff85.mp4`. The live preview used the YOLO26s ball model at 1312 pixels and YOLO26n player model at 1280 pixels. The performance test used a recording. The screenshot in the [PDF report](../output/pdf/Pickviz-Daily-Report-2026-12-30.pdf) comes from the separate sample clip `match1.mp4`.
