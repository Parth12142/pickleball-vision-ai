# PickleBallVisualizer documentation

Start with the [root README](../README.md) to run the project or the [project context](PROJECT_CONTEXT.md) for the architecture, training history, and reproduction commands.

## Features and implementation

| Topic | Guides | Code |
| --- | --- | --- |
| Pipeline, telemetry JSON, and rendered overlays | [Output and telemetry reference](reference/OUTPUT_EXPLANATION.md) | [Pipeline](../pbbase/pipeline.py), [CLI](../run_base.py) |
| Ball tracking, bounces, and minimap | [Velocity checks](reference/VELOCITY_CHECKING_EXPLAINED.md), [bounce tracking](BOUNCE_TRACKING.md), [minimap](MINIMAP_SYSTEM.md) | [Tracking](../pbbase/tracking/), [court](../pbbase/court/), [X-ray](../frontend/shot_view.py) |
| Rally boundaries, scoring, and manual review | [Scoreboard](SCOREBOARD_SYSTEM.md), [Clip Lab saved runs](../website-runs/README.md) | [Rules engine](../pbbase/rules/), [review backend](../frontend/clip_score_review.py) |
| Stroke analysis and live pose coaching | [Stroke Lab](STROKE_LAB.md), [AI coach implementation](AI_COACH_IMPLEMENTATION_GUIDE.md) | [Coach package](../pbbase/coach/), [live app](../live/) |
| Datasets and model training | [Data sources](PROJECT_CONTEXT.md#2-data-sources-and-yolo-labels), [training runs](PROJECT_CONTEXT.md#4-how-the-models-were-trained) | [Dataset preparation](../pbbase/data/), [model code](../pbbase/models/), [Colab notebooks](../notebooks/) |

## Tests and validation

| Evidence | Where to look |
| --- | --- |
| Automated Python tests and manual evaluation labels | [Python tests](../pbbase/tests/), [ground truth](../tests/ground_truth.json), [rally boundaries](../tests/rally_boundaries.json) |
| Pipeline runtime and model accuracy | [Run accuracy ledger](../RUN_ACCURACY_REPORT.md), [base model benchmark](../reports/BASE_MODEL_ACCURACY_REPORT.md) |
| Rally and scoring reliability | [Rally reliability benchmark](../reports/RALLY_RELIABILITY_REPORT.md), [scoring baseline](../reports/SCORING_BASELINE.md), [Step 6 evaluation](../reports/STEP6_VALIDATION.md) |
| Unseen video and display checks | [Unseen video validation](UNSEEN_VIDEO_VALIDATION.md), [project health report](../HEALTH_REPORT.md) |
| Experiments and saved evidence | [Reports directory](../reports/) |

## Planning and history

- [Five-week plan](planning/5_WEEK_TASK_MASTER_LIST.md) and [future ideas](planning/FUTURE_IDEAS.md).
- Weekly notes for [Week 1](week1/README.md), [Week 2](week2/README.md), [Week 3](week3/README.md), and Week 4 ([Day 14](week4/day14.md), [Day 15](week4/day15.md), [Day 16](week4/day16.md)).
- [Presentations](history/presentations/), [coordination notes](history/AGENT_COLLAB.md), and [session exports](../archive/session-exports/).
- [Early frontend](../archive/frontend-v1/), [legacy implementation](../archive/legacy_v0/), and [one-off workbench artifacts](../archive/workbench/).

Put implementation guides in this directory, schemas and detailed references in [reference](reference/), plans in [planning](planning/), historical material in [history](history/), and measured results in [reports](../reports/). Add a link here when you add a guide or benchmark that people will need to find again.
