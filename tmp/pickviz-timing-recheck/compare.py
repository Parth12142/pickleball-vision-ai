from collections import Counter
from contextlib import nullcontext
import copy
import json
from pathlib import Path
from unittest.mock import patch

import cv2
from pbbase.models.detector import BallDetector
from pbbase.rules.match_tracker import MatchScoreTracker, _resolve_fps
from pbbase.tracking.timing import stream_times
from run_base import verify_and_refine_telemetry
from scripts.benchmark_rallies import _predict, measure_clip

cv2.setNumThreads(2)
folder = Path("datasets/step6")
scratch = Path("tmp/pickviz-timing-recheck")
manifest = json.loads((folder / "independent_200_rallies.json").read_bytes())
report = {}
for path in sorted(scratch.glob("step6_g*.json")):
    name = path.stem + ".mp4"
    raw = json.loads(path.read_bytes())
    preliminary = MatchScoreTracker().analyze_clip_telemetry(raw, enable_nvz_faults=False)
    telemetry, _, _ = verify_and_refine_telemetry(raw, preliminary)
    fps = _resolve_fps(telemetry)
    stream = telemetry["telemetry_stream"]
    timestamps = {row["frame_idx"]:t for row, t in zip(stream, stream_times(stream, fps))}
    labels = [r for r in manifest["clips"][name]["rallies"] if r["end_frame"] < len(stream)]
    detector = BallDetector("weights/ball_yolo26s_best.pt", conf_thresh=.08, device="cpu",
                            imgsz=1312, patch_imgsz=1280, backend="openvino")
    variants = {}
    for variant in ("before", "after"):
        context = (patch("pbbase.rules.multipass_analyzer.refine_unresolved_windows", return_value=None)
                   if variant == "before" else nullcontext())
        with context:
            result = _predict(copy.deepcopy(telemetry), str(folder / "clips" / name), detector)
        totals, _, _, details = measure_clip(labels, result, timestamps, fps)
        variants[variant] = dict(
            counts=dict(totals),
            labels=[[r["start_frame"], r["end_frame"], r["winner_team"], r["reason"]] for r in labels],
            rows=[{key:r[key] for key in ("frame_idx", "winner_team", "rally_window", "fault_type",
                                        "reason", "tracking_window", "serve_frame", "rule_review_required",
                                        "hypotheses", "next_serve", "close_landing", "service_reset") if key in r}
                  for r in result],
        )
    report[name] = variants
    print(name, json.dumps(variants), flush=True)
(scratch / "sample-comparison.json").write_text(json.dumps(report, indent=2)+"\n")
