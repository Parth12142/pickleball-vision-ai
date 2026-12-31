# 🏓 PickleBallVisualizer — Core Perception Engine

PickleBallVisualizer tracks players, the ball, and court geometry from pickleball video. The perception pipeline produces telemetry for rally review, scoring, visualization, and coaching.

---

## 🌟 Architecture & Core Capabilities

```
Video Clip ──► Court Homography (H) ──► Player Tracker (P1-P4) ──► Ball Trajectory ──► Structured Telemetry JSON
                                                                                      └──► Diagnostic Preview MP4
```

1. **Court Calibration & Homography (`pbbase/court/homography.py`)**:
   - 4-corner baseline projective transformation mapping camera pixels $(u, v)$ to official USA Pickleball (USAP) 2D regulation plane ($20 \times 44\text{ ft}$).
   - Sub-millimeter numerical precision (reprojection RMSE $< 10^{-4}\text{ ft}$).

2. **Canonical Multi-Player Tracking (`pbbase/tracking/player_tracker.py`)**:
   - YOLO26 NMS-free end-to-end person detection with dynamic court-polygon distance gating (filters spectators and referee).
   - Hungarian optimal bipartite association preventing partner ID swaps.
   - Ground-contact foot coordinate estimation $(x_{\text{foot}}, y_{\text{foot}})$ with metric velocity estimation (mph).

3. **High-Resolution Micro-Ball Trajectory (`pbbase/tracking/ball_trajectory.py`)**:
   - Specialist high-resolution ($1280\text{p}$) ball detection.
   - Kinematic velocity gating with physical momentum prediction.
   - Parabolic gravitational arc interpolation bridging 1–4 frame paddle/net occlusions.
   - Speed-responsive dynamic color trail (Electric Orange $> 22\text{ px/f}$, Laser Chartreuse $10\text{--}22\text{ px/f}$, Ice Cyan $< 10\text{ px/f}$).

---

## Where to find things

Start with the [project context](docs/PROJECT_CONTEXT.md) for the full system map or the [documentation index](docs/README.md) to find a specific guide or benchmark.

| Looking for | Start here |
| --- | --- |
| Run a clip or change defaults | [Quick start](#-quick-start), [CLI](run_base.py), [configuration](config.yaml) |
| Clip Lab, score review, or Ball X-ray | [Web server](frontend/serve.py), [browser code](frontend/js/), [Simple interface](frontend_simple/) |
| Detection, tracking, and court geometry | [Pipeline](pbbase/pipeline.py), [models](pbbase/models/), [tracking](pbbase/tracking/), [court](pbbase/court/) |
| Rally boundaries, calls, and scoring | [Rules engine](pbbase/rules/), [scoreboard guide](docs/SCOREBOARD_SYSTEM.md) |
| Stroke analysis and live coaching | [Coach code](pbbase/coach/), [coach CLI](run_coach.py), [live pose app](live/) |
| Training, labeling, and validation tools | [Notebooks](notebooks/), [scripts](scripts/), [model weights](weights/) |
| Tests, labels, and evaluation results | [Python tests](pbbase/tests/), [evaluation labels](tests/), [reports](reports/), [run accuracy report](RUN_ACCURACY_REPORT.md) |
| Input clips and saved runs | [Clips](clips/), [rendered outputs](outputs/), [telemetry JSON](output-JSON/), [Clip Lab run folders](website-runs/README.md) |

## 🚀 Quick Start

### Kitchen and doubles score review

First run the perception pipeline below to create a telemetry JSON file for each
**single rally**, in match order. To review one rally without deciding its winner:

```bash
python scripts/analyze_rules.py output-JSON/match1_base_telemetry.json \
  --serving-team A --winners '?' --output outputs/rules_review.json
```

Team A is the near court and Team B is the far court. Use `--winners A B A`
with three telemetry paths to record confirmed rally winners in order. A `?`
is allowed only for the final rally because subsequent scores depend on its
outcome. The score begins at 0-0-2, so start with the opening rally; the tool
does not recover an existing score or handle ends changing during a game.
The output includes frame-by-frame kitchen positions, possible violations,
suggested outcomes, and the doubles score and service history. Only supplied
winners advance the score. Confirm the opening serving team and winners from
the footage; the default player IDs and service positions are estimates.

Kitchen results are **review aids**, not verified referee decisions. Foot
positions are estimated from player boxes, and contacts, ball bounces and
court calibration can be wrong or missing. In particular, a single estimated
foot point cannot establish both feet, line contact, or momentum with certainty.
Review the original video and calibrate the court before relying on a call.
This command processes one rally per file and does not segment full matches.

For a broadcast-style review with a confirmed rally-scoring result, run:

```bash
python scripts/render_broadcast_animation.py --clips match_mlp \
  --out-video outputs/match_mlp_review.mp4 --rally-score 0 0 --winner B
```

Scores are ordered near team (A), far team (B). The confirmed winner receives
one point on the final frame unless `--outcome-frame` specifies the actual
zero-based ending frame. Omit the score and winner to leave the scoreboard
unverified. The animation uses offline analysis so it can place the highlight
at the estimated impact frame; this does not make the detector real-time.
Detected bounces and serve calls still require video review, especially when
ball contact or the start of a serve is outside the clip.

To show a score visible in the original broadcast without assuming the rally
winner, use `--starting-score NEAR FAR` and omit `--winner`. The two-bounce
indicators show `?` when the serve cannot be verified. Add `--use-existing-events` to render
the bounce events already saved in the telemetry rather than detecting them
again. Both `match_mlp` and `clip1` show a starting score of 0–0 in the source
footage.

The renderer supports `--scoring rally` (a point for either rally winner) and
`--scoring side-out` (only the serving team scores). For side-out scoring,
supplying a winner also requires `--serving-team A|B --server-number 1|2`.
The renderer applies the reviewed outcome at `--outcome-frame`, or the final
frame if omitted. These options do not automatically detect rally winners,
starting scores, scoring formats, or serving teams.

In Clip Lab, enter Team A’s score (near the camera), Team B’s score (far
side), and the serving team before starting analysis. Enter both zeros for a
new game. In doubles, choose server 1 or 2. The preview shows the serving
team’s score first. For example, Team B serving with 8 points to Team A’s 3
on server 1 appears as `8-3-1`.

The video scorer accepts either receiving service box, including the centerline.
Net, kitchen and out-of-bounds faults still count. Partner positions alone
cannot award points or switch servers in Clip Lab.

The command-line automatic mode still estimates the serving side at `0-0-2`.

```bash
python run_base.py --clip clips/match1.mp4 --out-dir outputs/match1-review
```

In Clip Lab, supported calls update the scoreboard first and open
on the first predicted frame with **Yes, correct**, **No, fix call**, frame-step
and replay controls so you can verify or adjust the call without re-running
detection. When a rally ending has no usable evidence for either side, the
scorer leaves it unresolved and continues to apply later supported decisions
provisionally until resolved.

For an unresolved exchange, Clip Lab checks up to three seconds of the original
video around the ending. It compares the ball motion with the painted court
edges, player positions and any continued play. A supported replay can move the
score change to the landing or net contact. The score report stores this evidence
under `review_replay`, including the original review frame. The detector data
stays unchanged.

When a near-side volley slows at the tape and falls back, Clip Lab checks for
two diminishing bounces on the hitter’s side. It updates the score at the
tape contact and shows the drop during **Play rally**. The review includes
shortcuts to the shot and both rebounds. Continued play or conflicting
touches prevent this automatic call.

The review counter tracks confirmed and corrected rallies. Each save moves
the video to the next unanswered decision. **Yes, correct** accepts the current
call once. **No, fix call** lets you change the winner, reason or frame, or
remove a false rally. Saving recalculates the rest of the scoreboard. A
side-out can change the serving team without changing either team's points.

Use **Play rally** on a call card to watch the detected span, including a
rally whose winner is still pending. Playback pauses at the detected end.
**Replay ending** starts just before the decision frame so you can inspect
the call. Older reports without saved rally boundaries still support
replaying the ending.

When a low block is trapped in the net, the score uses the estimated
contact frame. Playback includes the first visible drop. Later dead-ball
bounces can confirm the call without extending the rally. Keep the original
video available for short replays when the player hides the ball.

Use one continuous recording from a fixed camera behind the baseline. For a
clip that starts mid-game, enter the opening score and serve. Keep both
baselines, sidelines and players in view so the scorer can check where the
ball landed and whether play continued.

Open `website-runs/latest` to find the newest Clip Lab upload.
`website-runs/latest-completed` opens the most recent finished render.
Each [upload folder](website-runs/README.md)
links to the input, scored video, score review and tracking data. Saved
corrections update the linked files automatically.

For short gaps near the net or baselines, the scorer can retry detection in
crops between two observed ball positions. A recovered out landing still needs
an observed rebound and a traceable incoming shot.

Clip Lab automatically checks the flight before and after a possible net
contact. For an uncertain rebound, it compares tape movement with the fixed
court and checks which player struck the ball and where the ball dropped.
To inspect a specific zero-based frame from a processed clip, run

```bash
python scripts/check_fault_frame.py clip1.mp4 247
```

The command uses the matching upload in `clips/` and saved tracking data.
It keeps the full rally in view so a later return can rule out a fault.
It reports a supported net or out call within 0.12 seconds of the requested
frame, or `REVIEW` if there is no unique match. It leaves saved scores and
videos unchanged.

A new serve can separate two rallies even when ball tracking is continuous.
The scorer applies the split when both outcomes are supported and the
observed server matches the doubles serving order.

For a clip with a known starting score and serve:

```bash
python run_base.py --clip clips/clip1.mp4 --rally-score 0 0 --serving-team B --server-number 2
```

Scores are Team A (near camera), Team B (far camera). Doubles side-out scoring
requires the current server number. Use `--score-format singles` for singles
side-out scoring or `--score-format rally` for a point on every rally.
Inferred outcomes are labeled ESTIMATED SCORE. Automatic rally separation
depends on gaps in ball tracking, so it can miss rallies in a full game.

### Train from manual rally reviews

In Clip Lab, place the decision frame at the rally ending, select the winner
and reason, then choose **Save and re-render**. The backend imports the label
and its nearby ball motion and court evidence on the next analysis or training run.
Existing manual reviews are imported automatically, and a fresh run leaves those labels available
for learning. Exact duplicate videos count once. The clip being scored and its
byte-identical uploads are excluded from its training examples.

As reviews accumulate, the next analysis refits a small CPU classifier for
net faults and out landings. Each class needs at least five distinct reviewed
videos of that outcome and five contrasting videos with usable tracking. The
classifier holds out at least two whole videos of each group, requires zero
false positives and at least 75% recall on those validation rallies. New calls
also need support from similar examples and current-clip evidence of the
hitter or landing. When evidence is insufficient, the scoreboard keeps the
outcome for review. The detector weights and existing rules remain in use.

To check training status and compare scoring with and without feedback:

```bash
python -m pbbase.feedback_store
python scripts/eval_scoring.py --clip-lab
python scripts/eval_scoring.py --clip-lab --with-review-feedback
```

The local training records are under `.score-feedback/reviews/`, and
`.score-feedback/model.json` records the approved models and validation counts.
The score audit includes the number of matching reviewed clips and the model
score for a call made through feedback. The benchmark uses saved telemetry by
default. If it ends before a verified rally, the evaluator tracks that video
again in memory. An explicit `--telemetry-dir` keeps saved inputs fixed.

To evaluate automatic doubles rally starts and ends independently of winner
predictions, run both local checks. Each match requires both boundaries to
fall within half a second.

```bash
python scripts/eval_scoring.py --clip-lab --automatic-doubles --boundaries-only
python scripts/eval_scoring.py --clip-lab --automatic-doubles --boundaries-only --ground-truth tests/rally_boundaries.json
```

See the [rally detection report](reports/RALLY_BOUNDARIES.md) for the video
labels, known misses, and instructions for testing separately recorded games.

To reuse a correction after refreshing Clip Lab, upload the same original video
and enter the same opening details. Choose **Run without saving pins**. The backend checks the video bytes and
reuses the latest complete manual review with its starting score, rally changes,
and annotated video. Leave the frame limit blank. Edited or re-encoded videos, a frame limit, or a different entered
starting state start a fresh analysis. **Open a saved score review** also opens
the corrected video directly.

PickViz updates its scoreboard from detected rally outcomes at their decision
frames. For a clip that starts mid-game, enter the opening score and serve once.

For multiple reviewed rallies, create a JSON file in chronological order:

```json
[
  {"frame_idx": 120, "winner_team": "A"},
  {"frame_idx": 350, "winner_team": "B"}
]
```

Pass `--score-events path/to/events.json` with the starting score and serve.
Frame numbers are zero-based. Use `null` for an unknown winner: this and all
subsequent scores remain under review until the event is corrected. Reviewed
events replace automatic outcome inference. The runner writes an event audit to
`output-JSON/<clip>_score_review.json`. Court sides must remain fixed; clips
with end changes require separate segments and updated team mapping.

### 1. Run Base Perception on Video Clip
```bash
python run_base.py --clip clips/match1.mp4
```

To run on a subset of frames:
```bash
python run_base.py --clip clips/match1.mp4 --max-frames 90
```

Outputs will be saved in `outputs/`:
- `outputs/match1_base_telemetry.json`: Clean per-frame spatial coordinates, speeds, and player tracks.
- `outputs/match1_base_preview.mp4`: Diagnostic H.264 video with ground halos, laser trajectory ribbon, and HUD.

### 2. Run Automated Unit Tests
```bash
python -m unittest pbbase/tests/test_base.py
```

### 3. Evaluate Model Accuracy on Held-Out Test Splits
```bash
python evaluate_base.py
```
Outputs verifiable evaluation metrics to `reports/BASE_MODEL_ACCURACY_REPORT.md`.

### 4. Fine-Tune Ball Model
```bash
python pbbase/models/train_ball.py --epochs 20 --batch 8 --imgsz 960
```

### Reading the minimap and Ball X-ray

Start with the original camera video. Pin the four outside corners in the order
far left, far right, near right, near left. In the result, select **Run X-ray**.
The initial **Top** view matches the minimap. **Side**, **Baseline**, and **Far**
show the estimated 3D flight when the clip has usable height data.

- Near is at the bottom. Left and right always refer to the view from the near
  baseline, even when you rotate the 3D camera.
- The highlighted area is under the ball. The arrow shows recent travel. A
  landing ring appears at a recorded ground bounce.
- A hollow marker or dashed trail signals less certain tracking. A tracking gap
  clears the ball. Use the frame buttons to compare with the camera reticle.

New analyses apply the same tracking checks automatically on both court halves.
The minimap and X-ray share positions from `pbbase/court/ball_view.py`. When the
height appears wrong or missing, `pbbase/court/flight_depth.py` uses the measured
ball pixels, elapsed time, player reach and recorded bounces to check possible
flights. An inferred strike starts a new trail. These estimates leave scores and
recorded bounces unchanged.

**Area estimate** means several consecutive detections support the same court
area despite conflicting height measurements. Use the highlighted area for
orientation. Height, speed and direction are hidden for those frames. A single
camera cannot measure exact airborne depth. If the court lines do not align,
check the corner pins before relying on the map.

An existing MP4 keeps the overlay it was encoded with. To get the new map while
keeping the old review, upload the original as a new clip and select **Fresh run**.
That run computes its own detections and scores. Saving an edited score review
also redraws the video from its saved tracking.

### Clip Lab inference and scoring checks

To start Clip Lab with OpenVINO CPU inference, run this from the project root
with `openvino` installed in your Python environment.

```bash
bash scripts/serve_clip_lab_openvino.sh
```

Clip Lab uses `weights/ball_yolo26s_best.pt` when it is available. The server
warms both detectors on a bundled clip before it prints the web address. Open
`http://localhost:3000` when it is ready. The warm-up runs once per server
start, so you can analyze your own clip first.

The OpenVINO launcher uses a 960-pixel input for the player detector to reduce
processing time. The ball detector keeps its usual input size for the clip.
For a run with the 1280-pixel player input, set
`PICKVIZ_CLIP_LAB_PLAYER_IMGSZ=1280` when starting the launcher.

Clip Lab uses one FIFO worker. Both YOLO models, including ball crop replays,
use the device selected by `PICKVIZ_DEVICE`. The default `auto` selects the
first CUDA device when PyTorch reports one available and otherwise uses CPU.
Set `PICKVIZ_DEVICE=cpu` for a CPU run. On a CUDA host, run the following
commands from the project root to verify the device and start the worker.

```bash
python -c "import torch; print(torch.cuda.get_device_name(0))"
PICKVIZ_DEVICE=cuda:0 python frontend/serve.py
```

An explicit unavailable device fails the job with a configuration error.
Check `inference_device`, `processing_fps`, and the stage timings in the
output telemetry. Measure upload-to-result latency on the target server
including queueing, replay, and rendering.

The telemetry field `contact_timeline` lists observed ground impacts and
probable paddle contacts. A hit needs a sharp direction change and a single
tracked player in reach. The score review's `rally_contacts` groups the
evidence by rally and adds supported serves and outcomes. A lost track or
ambiguous player can leave gaps. Use the bounce's `timestamp_s`, `pixel`,
and `court_ft` for the estimated impact. The raw ball pixel at `frame_idx`
still describes the decoded image.

Use the saved-telemetry check for scoring regressions. For an independent
test, supply a separate directory of labeled clips with the same schema as
`tests/ground_truth.json` and run fresh perception. Keep recordings of the
same match together when splitting training and evaluation footage.

```bash
python scripts/eval_scoring.py --clip-lab --automatic-doubles --report-review-reuse
python scripts/eval_scoring.py --clip-lab --automatic-doubles --fresh --exclude-reviewed \
  --clips-dir /path/to/holdout/clips --ground-truth /path/to/holdout/ground_truth.json
```

Report correct winner and reason, coverage, incorrect calls, reviews, and
missed rallies together. Saved telemetry does not exercise a new detector
or a full reconstruction. A small set of successful calls cannot establish
accuracy on unfamiliar cameras.
See the [single-camera validation results](reports/GENERAL_CLIP_VALIDATION.md)
for measured coverage and remaining failure cases.

### Court-position coach

Start the existing frontend server with `python3 frontend/serve.py`, open the
site, and choose **AI Coach**. Select a pipeline-generated telemetry JSON file
(such as one in `output-JSON/`) and the player's P1–P4 slot. The coach reports
where that player was observed and suggests a practice focus. Files are read
locally in the browser. The review uses simple position thresholds, not a
language model or pose analysis; verify the player slot and calibrated court
against the video. Missing, coasting, and off-court observations are excluded.

### Live pose coach

Open **AI Coach** and select **Start camera** or choose a local video. The
server runs `weights/yolo26n-pose.pt` on sampled frames and overlays up to 17
COCO keypoints for every detected person. Video remains in the browser; sampled
JPEG frames are sent to the local server for inference. The canvas shows the
exact frame used for each prediction, so it may update more slowly than the
source. Camera access requires localhost or HTTPS. Install `requirements.txt`
first and start `frontend/serve.py`. The model is loaded on the first frame.
Detections are per-frame estimates and do not maintain player identities or
assess stroke technique.

The pose view also shows approximate 2D elbow and knee angles and whether a
visible wrist is above the nose in the image. These help review overhead reach;
they do not measure a player's physical height, ball contact, or an ideal smash
height. Person numbers are frame-local and can change between frames.

If you only need the coach and do not have the database dependencies installed,
run `python scripts/serve_coach.py` from an environment with OpenCV, NumPy,
Ultralytics and PyTorch installed, then open `http://localhost:3000`. This
coach-only server does not provide account or match-pipeline API endpoints.
File video advances between pose inferences; processing can be slower than the
original playback, especially on CPU. Stop and restart the server after changes.
