# Reviewing ground contacts

The tracker estimates where the ball touched the ground. A physical bounce
can occur during a point, during a reset or before a serve. The total
includes contacts outside the lines. A marker alone does not establish the
start or winner of a rally.

## Watch the detections

From the repository root, use the original recording and its telemetry.
The script reads the source path from the telemetry. Use `--source` if
the recording moved.

```bash
python scripts/review_bounces.py output-JSON/clip_base_telemetry.json outputs/contacts.mp4
```

To compare two analyses of the same recording, keep a copy of the earlier
telemetry and supply it with `--previous`.

```bash
python scripts/review_bounces.py output-JSON/clip_base_telemetry.json outputs/changes.mp4 \
    --previous previous_run/clip_base_telemetry.json
```

The review shows the full court and a fixed close-up at quarter speed.
The ring marks the estimated position on the nearest available image.
The frame number refers to the event's stored marker. An impact can fall
between images. The comparison pairs events within 120 milliseconds and
labels added, retained and removed markers. These labels describe changes
between runs. Check the footage for accuracy.

## How the detector works

1. [Ball tracking and continuity](../pbbase/tracking/ball_trajectory.py) uses
   presentation-time-scaled kinematic prediction, dual-hypothesis near-player
   coasting, and tight velocity-aligned rescue for motion blur. During Pass 1
   in [the pipeline](../pbbase/pipeline.py), active-track dropouts trigger a
   zoomed neural crop check (`detect_patch`). [Track continuity recovery](../pbbase/tracking/ball_continuity.py)
   then sweeps short remaining gaps (`<= 0.60 s`) in one forward pass using
   motion-verified crop detections and color-motion spots selected by a
   kinematic chain solver.
2. [The bounce analyzer](../pbbase/tracking/bounce_detector.py) runs visible
   V-turn detection first using local polynomials over unique measured
   observations, followed by continuing-downward perspective velocity-arrest
   detection (handling mid-interval impacts and brief VFR frame drops).
3. Contact disambiguation separates ground bounces from airborne volleys and
   low paddle scoops, while recognizing depth-separated foreground occlusion
   (such as a far kitchen bounce seen behind a near-court player's upper head
   edge). Stationary vertical pre-serve dribbles at a baseline are separated
   into `practice_bounces` rather than gameplay `bounces`.
4. [Video replay](../pbbase/tracking/bounce_replay.py) checks remaining short
   gaps and baseline occlusions for moving spots matching the ball's observed
   color without re-adding filtered pre-serve dribbles.
5. At a visible turn, the detector intersects incoming and outgoing flights
   in time (incorporating downward gravity curvature when supported by three
   or more leg samples). Continuing-downward perspective arrests also emit
   `subframe_pixel`, `subframe_court_ft` and `subframe_timestamp_s`, and
   pose-calibrated runs record ball-radius-compensated `ground_contact_court_ft`.
6. [The pipeline](../pbbase/pipeline.py) supplies accepted gameplay contacts
   to 3D reconstruction, `contact_timeline` and the overlay.

## Benchmarking and checks

Run the unit and regression tests:

```bash
python -m pytest pbbase/tests/test_bounce_replay.py pbbase/tests/test_contact_timeline.py pbbase/tests/test_bounce_continuity.py
```

Evaluate missed bounces, false positives, pre-serve dribble leakage, paddle
confusion, landing errors and tracking continuity against a labeled manifest:

```bash
python scripts/benchmark_bounces.py data/bounce_benchmark.json --mode saved
python scripts/benchmark_bounces.py data/bounce_benchmark.json --mode fresh --split unseen
```

Sub-frame positions remain estimates. Fully obscured bounces, nearly vertical
shots, weak color contrast, heavy recorder frame drops and a moving camera
remain difficult. A single image near a painted line may be insufficient to
decide a close call.
