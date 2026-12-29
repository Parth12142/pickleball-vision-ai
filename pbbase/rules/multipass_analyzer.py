"""Offline 6-pass CPU rally analysis orchestrator with bounded video frame caching.

Passes:
  Pass 1 — Standard detection and tracking (reuses saved telemetry when supplied).
  Pass 2 — Uncertainty & candidate scan (rally windows, pre-serve / post-rally filters).
  Pass 3 — Targeted high-resolution ROI replay on uncertain regions (with frame caching).
  Pass 4 — Forward & backward trajectory physics validation (parabolic arcs, gaps, contacts).
  Pass 5 — Rule & physical evidence arbitration (confidence + multi-evidence breakdown).
  Pass 6 — Final rally timeline, 12-state lifecycle timeline, and diagnostic metrics.
"""

from collections import OrderedDict
import resource
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2

from pbbase.rules.decision_arbitrator import evaluate_ending_hypotheses, score_decision_evidence
from pbbase.rules.general_scoring import observed_positions
from pbbase.rules.match_tracker import _resolve_fps
from pbbase.rules.net_recovery import net_projection
from pbbase.rules.rally_boundaries import refine_unresolved_windows
from pbbase.rules.rally_state_machine import build_rally_state_timeline
from pbbase.tracking.physics_3d import (
    calibrator_from_telemetry,
    verify_ground_contact_vs_airborne_3d,
    verify_net_clearance_3d,
)
from pbbase.tracking.replay import seek_replay_frame
from pbbase.tracking.timing import observed_pixel


class ReplayFrameCache:
    """Per-clip bounded LRU cache of decoded BGR frames to avoid duplicate video seeks."""

    def __init__(self, max_frames: int = 180):
        self.max_frames = max(16, int(max_frames))
        self._cache: OrderedDict[Tuple[str, int], Any] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get_range(
        self,
        video_path: Any,
        start_frame: int,
        end_frame: int,
        frames_map: Dict[int, Dict[str, Any]],
    ) -> Dict[int, Any]:
        """Return `{frame_idx: bgr_image}` for `[start_frame, end_frame]` using cached frames."""
        key_path = str(video_path)
        result: Dict[int, Any] = {}
        missing: List[int] = []
        for f in range(start_frame, end_frame + 1):
            k = (key_path, f)
            if k in self._cache:
                self._cache.move_to_end(k)
                result[f] = self._cache[k]
                self.hits += 1
            else:
                missing.append(f)

        if not missing:
            return result

        self.misses += len(missing)
        lo, hi = missing[0], missing[-1]
        cap = cv2.VideoCapture(key_path)
        try:
            if not seek_replay_frame(cap, lo, frames_map):
                return result
            missing_set = set(missing)
            for f in range(lo, hi + 1):
                ok, im = cap.read()
                if not ok:
                    break
                if f in missing_set:
                    img_copy = im.copy()
                    k = (key_path, f)
                    self._cache[k] = img_copy
                    self._cache.move_to_end(k)
                    while len(self._cache) > self.max_frames:
                        self._cache.popitem(last=False)
                    result[f] = img_copy
        finally:
            cap.release()
        return result

    def stats(self) -> Dict[str, int]:
        return {"hits": self.hits, "misses": self.misses, "cached_frames": len(self._cache)}


class MultiPassRallyAnalyzer:
    """Explicit 6-pass CPU analysis wrapper over perception telemetry and scoring."""

    def __init__(self, *, max_cache_frames: int = 180):
        self.max_cache_frames = max_cache_frames

    def analyze(
        self,
        telemetry: Dict[str, Any],
        *,
        video_path: Optional[str] = None,
        automatic_doubles: bool = True,
        starting_state_known: bool = False,
        starting_serving_team: Optional[str] = None,
        ball_detector=None,
        review_feedback=None,
        apply_website_predictions: bool = True,
        enable_nvz_faults: bool = False,
        enable_double_bounce_recovery: bool = False,
        full_bounce_review: bool = False,
    ) -> Dict[str, Any]:
        """Execute Passes 2–6 on Pass-1 telemetry and return full timeline + diagnostics."""
        from pbbase.rules.basic_scoring import score_clip_rallies
        from frontend.clip_score_review import predict_rally_calls

        t0 = time.perf_counter()
        frame_cache = ReplayFrameCache(max_frames=self.max_cache_frames)

        # Passes 2–5: candidate scan, targeted high-res ROI replay, forward/backward physics, rule validation
        t_score_0 = time.perf_counter()
        serving, decisions = score_clip_rallies(
            telemetry,
            automatic_doubles=automatic_doubles,
            starting_state_known=starting_state_known,
            starting_serving_team=starting_serving_team,
            video_path=video_path,
            ball_detector=ball_detector,
            review_feedback=review_feedback,
            frame_cache=frame_cache,
            enable_nvz_faults=enable_nvz_faults,
            full_bounce_review=full_bounce_review,
        )
        if apply_website_predictions and (not automatic_doubles or serving):
            decisions = predict_rally_calls(telemetry, decisions)
        if enable_double_bounce_recovery:
            from pbbase.rules.bounce_review import recover_double_bounces
            decisions = recover_double_bounces(decisions, enabled=True)
        t_score_s = time.perf_counter() - t_score_0

        # Pass 4b + 5b: Attach 3D gravity-constrained physics verification & calibrated
        # multi-evidence confidence breakdown to every rally decision.
        frames = {int(r["frame_idx"]): r for r in telemetry.get("telemetry_stream", [])}
        court = telemetry.get("court", {})
        projection = net_projection(telemetry)
        fps = _resolve_fps(telemetry)
        cal_3d = calibrator_from_telemetry(telemetry)
        observations = observed_positions(telemetry) if court.get("calibrated") else []
        ground_bounces = [
            b for b in telemetry.get("bounces", [])
            if b.get("is_ground_bounce", True) and b.get("court_ft")
        ]

        t_3d_0 = time.perf_counter()
        enriched: List[Dict[str, Any]] = []
        for dec in decisions:
            dec_aug = dict(dec)
            f_idx = int(dec_aug.get("frame_idx", 0))
            fault = dec_aug.get("fault_type")
            if cal_3d is not None and f_idx in frames:
                if fault == "NET_FAULT":
                    nc_3d = verify_net_clearance_3d(telemetry, f_idx, calibrator=cal_3d)
                    if nc_3d.get("available"):
                        dec_aug["net_crossing_3d"] = nc_3d
                # The last direct sample can precede an occluded replay marker.
                # Never present its height as a measurement at the hidden frame.
                elif not dec_aug.get("temporal_replay") or observed_pixel(frames[f_idx]):
                    replay = dec_aug.get("temporal_replay") if dec_aug.get("winner_team") is None else None
                    p3d = verify_ground_contact_vs_airborne_3d(
                        telemetry, f_idx, calibrator=cal_3d, replay=replay
                    )
                    if p3d.get("available"):
                        dec_aug["physics_3d"] = p3d
                        # Provide informative 3D trajectory note for unresolved REVIEW rallies
                        if dec_aug.get("winner_team") is None and p3d.get("is_clearly_airborne"):
                            land = p3d.get("landing_3d") or {}
                            notes = list(dec_aug.get("review_notes") or [])
                            if p3d.get("replay_check"):
                                check = p3d["replay_check"]
                                notes.append(
                                    f"Motion through frame {check['last_frame']} changes the predicted landing "
                                    "from one side of the line to the other. Verify the actual landing."
                                )
                                dec_aug["review_notes"] = notes
                            elif land.get("court_xy_ft"):
                                lx, ly = land["court_xy_ft"]
                                status = "in bounds" if land.get("in_bounds") else f"{land.get('out_margin_ft')} ft out"
                                note = (
                                    f"3D gravity fit (RMSE {p3d['reproj_rmse_free_px']} px): ball was "
                                    f"~{p3d['estimated_height_ft']} ft airborne at frame {f_idx}; "
                                    f"projected landing ({lx}, {ly}) ft ({status}) in {land.get('extrap_s')} s."
                                )
                                if note not in notes:
                                    notes.append(note)
                                    dec_aug["review_notes"] = notes

            rw = dec_aug.get("tracking_window") or dec_aug.get("rally_window")
            if rw and len(rw) == 2:
                track = [(f, pt) for f, pt in observations if rw[0] <= f <= rw[1]]
                bncs = [b for b in ground_bounces if rw[0] <= int(b["frame_idx"]) <= rw[1]]
            else:
                track = observations
                bncs = ground_bounces
            conf, breakdown = score_decision_evidence(dec_aug, track, bncs, frames, court, projection, fps)
            hyp_eval = evaluate_ending_hypotheses(dec_aug, track, bncs, frames, court, projection, fps)
            enriched.append({
                **dec_aug,
                "confidence": conf,
                "supporting_evidence": breakdown,
                "hypothesis_scores": hyp_eval["scores"],
            })
        t_3d_s = time.perf_counter() - t_3d_0

        # Pass 6: Build 12-state rally lifecycle timeline and summary telemetry
        t_state_0 = time.perf_counter()
        refine_unresolved_windows(enriched, telemetry, frames, fps, projection=projection)
        state_timeline = build_rally_state_timeline(telemetry, enriched, fps=fps)
        t_state_s = time.perf_counter() - t_state_0

        elapsed_total = time.perf_counter() - t0
        rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

        return {
            "serving_team": serving,
            "decisions": enriched,
            "rally_state_timeline": state_timeline,
            "diagnostics": {
                "passes_executed": [
                    "Pass 1: perception_telemetry_reused",
                    "Pass 2: candidate_window_and_uncertainty_scan",
                    "Pass 3: targeted_highres_roi_replay",
                    "Pass 4: forward_backward_trajectory_physics",
                    "Pass 5: rule_and_evidence_validation",
                    "Pass 6: rally_timeline_and_state_machine",
                ],
                "scoring_time_s": round(t_score_s, 4),
                "physics_3d_time_s": round(t_3d_s, 4),
                "state_machine_time_s": round(t_state_s, 4),
                "total_analysis_time_s": round(elapsed_total, 4),
                "peak_rss_mb": round(rss_mb, 1),
                "replay_cache": frame_cache.stats(),
            },
        }
