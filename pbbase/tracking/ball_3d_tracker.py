"""
ball_3d_tracker.py - 3D Camera-Ray Ballistic Reconstruction for Unified 1-to-1 Minimap Tracking.
Ensures the video overlay ball and 2D minimap dot always represent the EXACT SAME ball:
  1. Works strictly from genuine model detections (ignoring stale/coasted interpolations)
     and scrubs isolated teleport outliers.
  2. Segments rallies by Ground Bounces (Z=0) and Player Paddle Contacts, resolving exact
     contact vertices inside close-player hitting envelopes during motion-blur gaps.
  3. Fits bounded 3D gravity arcs (X(t), Y(t), Z(t)) via solvePnP extrinsics.
  4. On every observed frame, projects the EXACT model pixel (u_obs, v_obs) at solved height Z(t)
     so video reticle and minimap dot stay locked 1-to-1 (< 2 px discrepancy).
  5. On occluded frames, computes synchronized 3D point (X, Y, Z) -> both video pixel & minimap.
"""
from dataclasses import dataclass
from typing import Dict, List, NamedTuple, Optional, Tuple, Any
import numpy as np
from scipy.optimize import least_squares

from pbbase.court.homography import CourtCalibrator, CourtGeometry
from pbbase.tracking.contacts import contact_timeline
from pbbase.tracking.physics_3d import GRAVITY_FT_S2, fit_3d_free_flight
from pbbase.tracking.timing import repeated_pixel, stream_times


@dataclass
class ShotAnchor:
    """Represents a shot boundary (ground bounce, paddle contact, or segment endpoint)."""
    frame_idx: int
    timestamp_s: float
    kind: str  # 'ground_bounce' | 'paddle_hit' | 'endpoint'
    court_xy_ft: Tuple[float, float]
    height_ft: float
    pixel_xy: Optional[Tuple[float, float]] = None


class FlightPoint(NamedTuple):
    x: float
    y: float
    height: float
    observed: bool
    height_source: str


class Ball3DReconstructor:
    """
    Reconstructs physically accurate top-down court positions (X_ft, Y_ft) and
    estimated flight height (height_ft) while keeping 1-to-1 sync with model tracking.
    """

    def __init__(
        self,
        gravity_ft_s2: float = 30.0,
        max_outlier_jump_px: float = 135.0,
        paddle_prox_px: float = 95.0,
    ):
        self.gravity_ft_s2 = gravity_ft_s2
        self.max_outlier_jump_px = max_outlier_jump_px
        self.paddle_prox_px = paddle_prox_px

    @staticmethod
    def _dist_point_to_box(px: float, py: float, box: List[float]) -> float:
        x1, y1, x2, y2 = box
        dx = max(x1 - px, 0.0, px - x2)
        dy = max(y1 - py, 0.0, py - y2)
        return float(np.hypot(dx, dy))

    @staticmethod
    def _estimate_paddle_height_ft(py: float, box: List[float]) -> float:
        """Estimate 3D height of ball contact along player bounding box."""
        _, y1, _, y2 = box
        bh = max(20.0, y2 - y1)
        frac = (y2 - py) / bh
        return float(np.clip(frac * 5.8, 0.6, 6.2))

    @staticmethod
    def _find_closest_player_box(
        px: float, py: float, players: List[Dict[str, Any]]
    ) -> Optional[Dict[str, Any]]:
        """Finds the player most physically consistent with touching the ball at (px, py)."""
        valid = [p for p in players if p.get("box")]
        if not valid:
            return None

        def score_player(p: Dict[str, Any]) -> float:
            x1, y1, x2, y2 = p["box"]
            dx = max(x1 - px, 0.0, px - x2)
            dy = max(y1 - py, 0.0, py - y2)
            box_d = float(np.hypot(dx, dy))
            bh = max(20.0, y2 - y1)
            torso_y = y1 + 0.45 * bh
            center_x = 0.5 * (x1 + x2)
            center_d = float(np.hypot(center_x - px, torso_y - py))
            return box_d * 10.0 + center_d * 0.25

        return min(valid, key=score_player)

    def _scrub_outliers(
        self,
        telemetry_stream: List[Dict[str, Any]],
        scale_px: float = 1.0,
    ) -> List[Optional[Tuple[float, float]]]:
        """
        Extracts ONLY genuine observed pixel centers (interpolated=False) from
        telemetry_stream and removes isolated teleport spikes (> max_outlier_jump_px * scale_px).
        """
        eff_max_jump = self.max_outlier_jump_px * max(0.45, scale_px)
        cleaned: List[Optional[Tuple[float, float]]] = []
        for rec in telemetry_stream:
            b = rec.get("ball")
            if b and b.get("pixel") and not b.get("interpolated", False):
                cleaned.append((float(b["pixel"][0]), float(b["pixel"][1])))
            else:
                cleaned.append(None)

        valid_indices = [i for i, p in enumerate(cleaned) if p is not None]
        for idx_pos, i in enumerate(valid_indices):
            p_curr = cleaned[i]
            prev_pts = [cleaned[valid_indices[j]] for j in range(max(0, idx_pos - 2), idx_pos) if cleaned[valid_indices[j]] is not None]
            next_pts = [cleaned[valid_indices[j]] for j in range(idx_pos + 1, min(len(valid_indices), idx_pos + 3)) if cleaned[valid_indices[j]] is not None]

            if prev_pts and next_pts:
                p_prev = prev_pts[-1]
                p_next = next_pts[0]
                d_prev = np.hypot(p_curr[0] - p_prev[0], p_curr[1] - p_prev[1])
                d_next = np.hypot(p_next[0] - p_curr[0], p_next[1] - p_curr[1])
                d_bridge = np.hypot(p_next[0] - p_prev[0], p_next[1] - p_prev[1])

                if d_prev > eff_max_jump and d_next > eff_max_jump and d_bridge < eff_max_jump * 1.4:
                    cleaned[i] = None

        return cleaned

    def _find_shot_anchors(
        self,
        telemetry_stream: List[Dict[str, Any]],
        clean_pts: List[Optional[Tuple[float, float]]],
        bounces: List[Dict[str, Any]],
        calibrator: CourtCalibrator,
        contacts=None,
        practice_bounces: Optional[List[Dict[str, Any]]] = None,
    ) -> Tuple[List[ShotAnchor], List[Dict[str, Any]]]:
        """
        Finds ordered ShotAnchors partitioning the rally into individual ballistic flights.
        Handles close-player occlusion hits cleanly by resolving contact vertices inside
        the hitting player's envelope rather than letting gap noise pull anchors astray.
        """
        n = len(telemetry_stream)
        times = stream_times(telemetry_stream)
        if contacts is None:
            contacts = contact_timeline(telemetry_stream, bounces, 30)

        def velocity(first, last):
            # Velocity thresholds use equivalent 30 Hz steps.
            return np.subtract(clean_pts[last], clean_pts[first]) / (30 * (times[last] - times[first]))

        # Keep repeated frames in the output but give them no weight in
        # velocity estimates, hit detection or the ballistic least squares.
        clean_pts = [None if i and repeated_pixel(telemetry_stream[i-1], telemetry_stream[i]) else p
                     for i, p in enumerate(clean_pts)]
        valid_frames = [i for i, p in enumerate(clean_pts) if p is not None]
        if not valid_frames:
            return [], bounces

        scale_px = calibrator.get_court_pixel_scale() if calibrator is not None else 1.0
        norm_px = max(0.45, scale_px)
        eff_paddle_prox = self.paddle_prox_px * norm_px

        anchors: Dict[int, ShotAnchor] = {}
        updated_bounces = [dict(b) for b in bounces]

        # 1. Ground bounces and low/torso bounces from BallBounceDetector
        ground_bounce_frames: List[int] = []
        for b in updated_bounces:
            f_idx = int(b["frame_idx"])
            if f_idx >= n:
                continue
            px = tuple(b["pixel"])
            ts = float(b.get("timestamp_s", times[f_idx]))
            players = telemetry_stream[f_idx].get("players", [])
            is_ground = bool(b.get("is_ground_bounce", True))

            p_height = 0.0
            if not is_ground:
                best_p = self._find_closest_player_box(px[0], px[1], players)
                if best_p and self._dist_point_to_box(px[0], px[1], best_p["box"]) < 120.0 * norm_px:
                    p_height = self._estimate_paddle_height_ft(px[1], best_p["box"])
                else:
                    p_height = 2.5

            if is_ground:
                cft = calibrator.pixel_to_court_ft(px[0], px[1]) or tuple(b["court_ft"])
                ground_bounce_frames.append(f_idx)
            else:
                cft = calibrator.pixel_to_court_at_height_ft(px[0], px[1], p_height) or tuple(b["court_ft"])

            anchors[f_idx] = ShotAnchor(
                frame_idx=f_idx,
                timestamp_s=ts,
                kind="ground_bounce" if is_ground else "paddle_hit",
                court_xy_ft=(float(cft[0]), float(cft[1])),
                height_ft=p_height,
                pixel_xy=(float(px[0]), float(px[1])),
            )

        # Anchor filtered pre-serve / dead-ball dribbles at Z=0 so 3D ballistic
        # fitting stays pinned near the baseline instead of drifting upward and
        # projecting across the net, while keeping them out of gameplay bounces.
        for pb in practice_bounces or []:
            f_idx = int(pb["frame_idx"])
            if f_idx >= n or f_idx in anchors or not pb.get("pixel"):
                continue
            px = tuple(pb["pixel"])
            ts = float(pb.get("timestamp_s", times[f_idx]))
            cft = calibrator.pixel_to_court_ft(px[0], px[1]) or tuple(pb.get("court_ft") or (0.0, 0.0))
            anchors[f_idx] = ShotAnchor(
                frame_idx=f_idx,
                timestamp_s=ts,
                kind="ground_bounce",
                court_xy_ft=(float(cft[0]), float(cft[1])),
                height_ft=0.0,
                pixel_xy=(float(px[0]), float(px[1])),
            )

        # Direct strikes take precedence over the less certain occlusion
        # anchors below, which are useful for rendering but never for scoring.
        for hit in contacts:
            k = hit["frame_idx"]
            if hit["kind"] != "paddle_hit" or k in anchors or clean_pts[k] is None:
                continue
            player = next((p for p in telemetry_stream[k].get("players", [])
                           if p.get("id") == hit["player_id"] and p.get("box") and p.get("court_ft")
                           and not p.get("is_coasting")), None)
            if player is None:
                continue
            px = clean_pts[k]
            height = self._estimate_paddle_height_ft(px[1], player["box"])
            ray = calibrator.pixel_to_court_at_height_ft(*px, height)
            feet = player["court_ft"]
            point = tuple((u + v) / 2 for u, v in zip(ray, feet)) if ray else tuple(feet)
            anchors[k] = ShotAnchor(k, times[k], "paddle_hit", point, height, px)

        # 2. Detect post-bounce far-court return hits (local pixel-y minimum after a ground bounce)
        for gb_f in ground_bounce_frames:
            gb_anchor = anchors[gb_f]
            if gb_anchor.court_xy_ft[1] < 24.0:
                best_min_y = float("inf")
                best_f = None
                for k in range(gb_f + 5, min(n - 3, gb_f + 28)):
                    if clean_pts[k] is None:
                        continue
                    if any(a_f > gb_f and a_f <= k for a_f in anchors.keys()):
                        break
                    pre_pts = [j for j in range(max(0, k - 4), k) if clean_pts[j] is not None]
                    post_pts = [j for j in range(k + 1, min(n, k + 5)) if clean_pts[j] is not None]
                    if not pre_pts or not post_pts:
                        continue
                    if max(times[k] - times[pre_pts[0]], times[post_pts[-1]] - times[k]) > 0.25:
                        continue
                    vy_in = velocity(pre_pts[0], k)[1]
                    vy_out = velocity(k, post_pts[-1])[1]
                    if vy_in < -0.8 * norm_px and vy_out > 0.3 * norm_px and clean_pts[k][1] < best_min_y:
                        players = telemetry_stream[k].get("players", [])
                        if any(self._dist_point_to_box(clean_pts[k][0], clean_pts[k][1], p["box"]) < eff_paddle_prox for p in players if p.get("box")):
                            best_min_y = clean_pts[k][1]
                            best_f = k

                if best_f is not None and not any(abs(best_f - af) < 6 for af in anchors):
                    px = clean_pts[best_f]
                    players = telemetry_stream[best_f].get("players", [])
                    best_p = self._find_closest_player_box(px[0], px[1], players)
                    p_h = self._estimate_paddle_height_ft(px[1], best_p["box"]) if best_p else 3.2
                    cft = calibrator.pixel_to_court_at_height_ft(px[0], px[1], p_h) or calibrator.pixel_to_court_ft(px[0], px[1])
                    if cft:
                        anchors[best_f] = ShotAnchor(
                            frame_idx=best_f,
                            timestamp_s=times[best_f],
                            kind="paddle_hit",
                            court_xy_ft=(float(cft[0]), float(cft[1])),
                            height_ft=p_h,
                            pixel_xy=px,
                        )

        # 2b. Detect unanchored sharp upward turnaround vertices in far-court regions
        # (e.g. a soft far-baseline bounce or lob return missed by bounce_detector so
        # 3-D fitting never stretches a single near-side parabola across a far return).
        for i in range(3, n - 4):
            if clean_pts[i] is None or any(abs(i - af) < 6 for af in anchors):
                continue
            pre_idx = next((j for j in range(i - 1, max(-1, i - 4), -1) if clean_pts[j] is not None), None)
            post_idx = next((j for j in range(i + 1, min(n, i + 4)) if clean_pts[j] is not None), None)
            post2_idx = next((j for j in range(post_idx + 1, min(n, post_idx + 4)) if clean_pts[j] is not None), None) if post_idx is not None else None
            if pre_idx is None or post_idx is None or post2_idx is None:
                continue
            if max(times[i] - times[pre_idx], times[post2_idx] - times[i]) > 0.25:
                continue
            v_in = velocity(pre_idx, i)
            v_out1 = velocity(i, post_idx)
            v_out2 = velocity(post_idx, post2_idx)
            # Sharp downward-to-strong-upward inflection (ground bounce or low far-court lob)
            if v_in[1] > 0.8 * norm_px and v_out1[1] < -4.0 * norm_px and v_out2[1] < -2.0 * norm_px:
                px = clean_pts[i]
                g_cft = calibrator.pixel_to_court_ft(px[0], px[1])
                if g_cft is not None and -4.0 <= g_cft[0] <= 24.0 and -6.0 <= g_cft[1] <= CourtGeometry.NET_Y_FT - 2.0:
                    anchors[i] = ShotAnchor(
                        frame_idx=i,
                        timestamp_s=times[i],
                        kind="ground_bounce",
                        court_xy_ft=(float(g_cft[0]), float(g_cft[1])),
                        height_ft=0.0,
                        pixel_xy=px,
                    )

        # 3. Detect fast-hit occlusion reversals & close-player strikes
        for i in range(4, n - 4):
            if any(abs(i - af) < 7 for af in anchors):
                continue
            if clean_pts[i] is None:
                continue

            pre_idx = next((j for j in range(i - 1, max(-1, i - 5), -1) if clean_pts[j] is not None), None)
            pre_far = next((j for j in range(i - 3, max(-1, i - 7), -1) if clean_pts[j] is not None), pre_idx)
            post_idx = next((j for j in range(i + 1, min(n, i + 16)) if clean_pts[j] is not None), None)
            if pre_idx is None or post_idx is None:
                continue

            gap = post_idx - i
            p_curr = clean_pts[i]
            players = telemetry_stream[i].get("players", [])
            near_players = [
                p for p in players
                if p.get("box") and self._dist_point_to_box(p_curr[0], p_curr[1], p["box"]) < 105.0 * norm_px
            ]
            if not near_players:
                continue

            if times[post_idx] - times[i] > 0.45:
                continue
            pre_ref = pre_far if pre_far is not None else pre_idx
            v_in = velocity(pre_ref, i)
            if gap == 1:
                post_ref = next((j for j in range(post_idx + 1, min(n, post_idx + 3))
                                 if clean_pts[j] is not None), post_idx)
                v_out = velocity(i, post_ref)
            else:
                post_ref = next((j for j in range(post_idx + 2, min(n, post_idx + 6))
                                 if clean_pts[j] is not None), post_idx)
                v_out = velocity(post_idx if post_ref > post_idx else i, post_ref)
            ids = {(telemetry_stream[j].get("ball") or {}).get("track_id")
                   for j in (pre_ref, i, post_idx, post_ref)}
            if len(ids - {None}) > 1 or max(times[i] - times[pre_ref], times[post_ref] - times[post_idx]) > 0.25:
                continue

            n_in, n_out = np.linalg.norm(v_in), np.linalg.norm(v_out)
            if n_in > 3.0 * norm_px and n_out > 2.5 * norm_px:
                cos_theta = float(np.dot(v_in, v_out) / (n_in * n_out))
                is_gap_hit = (gap >= 3 and (v_in[1] * v_out[1] < 0 or cos_theta < 0.35))
                is_antigravity_hit = (v_in[1] > 1.5 * norm_px and v_out[1] < -1.5 * norm_px and cos_theta < 0.45)
                is_lateral_kink = (v_in[0] * v_out[0] < -1.0 * (norm_px ** 2) and cos_theta < 0.25)
                speed_jump = max(n_in, n_out) / max(0.5, min(n_in, n_out))
                is_acute_impulse = (cos_theta < -0.55 and speed_jump > 1.45)

                if is_gap_hit or is_antigravity_hit or is_lateral_kink or is_acute_impulse:
                    # Resolve true hit frame & coordinate inside the player's hitting zone if gap > 1
                    hit_frame = i
                    hit_px = p_curr
                    if gap >= 2:
                        mid_k = i + max(1, min(gap - 1, gap // 3 if gap >= 6 else gap // 2))
                        hit_frame = mid_k
                        best_p = self._find_closest_player_box(p_curr[0], p_curr[1], telemetry_stream[min(n - 1, hit_frame)].get("players", near_players))
                        if best_p and best_p.get("box"):
                            bx1, by1, bx2, by2 = best_p["box"]
                            pred_px = (
                                float(np.clip(p_curr[0] + v_in[0] * 30 * (times[hit_frame] - times[i]), bx1 - 15.0 * norm_px, bx2 + 15.0 * norm_px)),
                                float(np.clip(p_curr[1] + v_in[1] * 30 * (times[hit_frame] - times[i]), by1, by2 - 0.15 * (by2 - by1))),
                            )
                            hit_px = pred_px
                            players_hit = telemetry_stream[hit_frame].get("players", near_players)
                            best_p = self._find_closest_player_box(hit_px[0], hit_px[1], players_hit)
                    else:
                        # Refine to local turnaround extremum in [i, i+2] if ball still travels further before reversing
                        best_i = i
                        if i + 1 < n and clean_pts[i + 1] is not None and cos_theta > -0.7:
                            # If ball moved along v_in direction to i+1 before snapping back, advance hit_frame to i+1
                            step1 = velocity(i, i + 1)
                            if np.dot(step1, v_in) > 0 and i + 2 < n and clean_pts[i + 2] is not None:
                                step2 = velocity(i + 1, i + 2)
                                if np.dot(step1, step2) < np.dot(v_in, step1):
                                    best_i = i + 1
                                    hit_px = clean_pts[best_i]
                        hit_frame = best_i
                        best_p = self._find_closest_player_box(hit_px[0], hit_px[1], telemetry_stream[hit_frame].get("players", near_players))

                    if best_p is None or any(abs(hit_frame - af) < 6 for af in anchors):
                        continue

                    p_h = self._estimate_paddle_height_ft(hit_px[1], best_p["box"])
                    ray_cft = calibrator.pixel_to_court_at_height_ft(hit_px[0], hit_px[1], p_h) or calibrator.pixel_to_court_ft(hit_px[0], hit_px[1])
                    if best_p.get("court_ft") and ray_cft is not None:
                        px_ft, py_ft = float(best_p["court_ft"][0]), float(best_p["court_ft"][1])
                        cft = (float(0.6 * ray_cft[0] + 0.4 * px_ft), float(0.5 * ray_cft[1] + 0.5 * py_ft))
                    elif best_p.get("court_ft"):
                        cft = (float(best_p["court_ft"][0]), float(best_p["court_ft"][1]))
                    else:
                        cft = ray_cft

                    if cft:
                        anchors[hit_frame] = ShotAnchor(
                            frame_idx=hit_frame,
                            timestamp_s=times[hit_frame],
                            kind="paddle_hit",
                            court_xy_ft=(float(cft[0]), float(cft[1])),
                            height_ft=p_h,
                            pixel_xy=hit_px,
                        )

        # 4. Ensure start and end endpoints are anchored
        f_start = valid_frames[0]
        if not any(abs(f_start - af) < 5 for af in anchors):
            px = clean_pts[f_start]
            players = telemetry_stream[f_start].get("players", [])
            best_p = self._find_closest_player_box(px[0], px[1], players)
            h_start = self._estimate_paddle_height_ft(px[1], best_p["box"]) if best_p and self._dist_point_to_box(px[0], px[1], best_p["box"]) < 140.0 * norm_px else 3.0
            cft = calibrator.pixel_to_court_at_height_ft(px[0], px[1], h_start) or calibrator.pixel_to_court_ft(px[0], px[1])
            if cft:
                anchors[f_start] = ShotAnchor(
                    frame_idx=f_start,
                    timestamp_s=times[f_start],
                    kind="endpoint",
                    court_xy_ft=(float(cft[0]), float(cft[1])),
                    height_ft=h_start,
                    pixel_xy=px,
                )

        f_end = valid_frames[-1]
        if not any(abs(f_end - af) < 4 for af in anchors):
            px = clean_pts[f_end]
            players_end = telemetry_stream[f_end].get("players", [])
            best_p_end = self._find_closest_player_box(px[0], px[1], players_end)
            h_end = (
                self._estimate_paddle_height_ft(px[1], best_p_end["box"])
                if best_p_end and self._dist_point_to_box(px[0], px[1], best_p_end["box"]) < 140.0 * norm_px
                else 2.2
            )
            cft = calibrator.pixel_to_court_at_height_ft(px[0], px[1], h_end) or calibrator.pixel_to_court_ft(px[0], px[1])
            if cft:
                anchors[f_end] = ShotAnchor(
                    frame_idx=f_end,
                    timestamp_s=times[f_end],
                    kind="endpoint",
                    court_xy_ft=(float(cft[0]), float(cft[1])),
                    height_ft=h_end,
                    pixel_xy=px,
                )

        sorted_anchors = [anchors[k] for k in sorted(anchors.keys())]
        return sorted_anchors, updated_bounces

    def _reconstruct_segment(
        self,
        telemetry_stream: List[Dict[str, Any]],
        clean_pts: List[Optional[Tuple[float, float]]],
        a1: ShotAnchor,
        a2: ShotAnchor,
        calibrator: CourtCalibrator,
        prev_anchor_state: Optional[Tuple[float, float, float]] = None,
    ) -> Dict[int, FlightPoint]:
        """
        Reconstructs the 3D trajectory between anchors a1 and a2.
        Uses smooth Gaussian ray-to-ballistic blending and interior low-pass stabilization
        to prevent camera-ray longitudinal sliding jitter on the 2D minimap.
        """
        k1, k2 = a1.frame_idx, a2.frame_idx
        t1, t2 = a1.timestamp_s, a2.timestamp_s
        dt_total = max(1e-3, t2 - t1)

        segment_times = stream_times(telemetry_stream[k1:k2+1])
        obs_k, obs_t, obs_u, obs_v = [], [], [], []
        for k in range(k1, k2 + 1):
            if clean_pts[k] is not None and not (k and repeated_pixel(telemetry_stream[k-1], telemetry_stream[k])):
                obs_k.append(k)
                obs_t.append(segment_times[k-k1])
                obs_u.append(clean_pts[k][0])
                obs_v.append(clean_pts[k][1])

        obs_t_arr = np.array(obs_t, dtype=np.float64)
        obs_u_arr = np.array(obs_u, dtype=np.float64)
        obs_v_arr = np.array(obs_v, dtype=np.float64)

        a1_x, a1_y = a1.court_xy_ft
        a2_x, a2_y = a2.court_xy_ft
        if prev_anchor_state is not None and np.hypot(prev_anchor_state[0] - a1_x, prev_anchor_state[1] - a1_y) < 5.5:
            x1_init, y1_init, z1_init = prev_anchor_state
            use_prev = True
        else:
            x1_init, y1_init = a1_x, a1_y
            z1_init = float(a1.height_ft)
            use_prev = False

        x2_init, y2_init = a2_x, a2_y
        z2_init = float(a2.height_ft)
        g_eff = self.gravity_ft_s2
        k_d = 0.25
        optimized = False
        scale_px = calibrator.get_court_pixel_scale() if calibrator is not None else 1.0
        norm_px = max(0.45, scale_px)

        if calibrator.result.pose_calibrated and len(obs_k) >= 3:
            n_obs = len(obs_k)
            is_gap1 = a1.kind == "airborne_gap"
            is_gap2 = a2.kind == "airborne_gap"
            w_end1 = 0.8 if is_gap1 else (max(5.5, 0.35 * n_obs) if a1.kind == "ground_bounce" else max(4.2, 0.28 * n_obs))
            w_end2 = 0.8 if is_gap2 else (max(5.5, 0.35 * n_obs) if a2.kind == "ground_bounce" else max(4.2, 0.28 * n_obs))
            if use_prev:
                w_end1 += 4.0
            wz1 = 0.4 if is_gap1 else (12.0 if a1.kind == "ground_bounce" else (7.0 if use_prev else 5.0))
            wz2 = 0.4 if is_gap2 else (12.0 if a2.kind == "ground_bounce" else 5.0)
            z1_min = 0.0 if a1.kind == "ground_bounce" else (0.5 if (use_prev or is_gap1) else (1.2 if a1.height_ft >= 1.5 else 0.5))
            z1_max = 0.05 if a1.kind == "ground_bounce" else (22.0 if is_gap1 else 7.2)
            z2_min = 0.0 if a2.kind == "ground_bounce" else (0.5 if is_gap2 else (1.2 if a2.height_ft >= 1.5 else 0.5))
            z2_max = 0.05 if a2.kind == "ground_bounce" else (22.0 if is_gap2 else 7.2)

            dx1_tol = 12.0 if is_gap1 else (3.5 if a1.kind == "ground_bounce" else 6.0)
            dy1_tol = 18.0 if is_gap1 else (4.5 if a1.kind == "ground_bounce" else 8.5)
            dx2_tol = 12.0 if is_gap2 else (3.5 if a2.kind == "ground_bounce" else 6.0)
            dy2_tol = 18.0 if is_gap2 else (4.5 if a2.kind == "ground_bounce" else 8.5)
            z_peak_cap = 22.0 if (is_gap1 or is_gap2) else 11.5

            def residuals(params):
                px1, py1, pz1, px2, py2, pz2, kd, g = params
                tau = (obs_t_arr - t1) / dt_total
                dt = obs_t_arr - t1
                s_tau = (1.0 - np.exp(-kd * tau)) / (1.0 - np.exp(-kd)) if abs(kd) > 1e-3 else tau

                X = px1 + (px2 - px1) * s_tau
                Y = py1 + (py2 - py1) * s_tau
                vz0 = (pz2 - pz1) / dt_total + 0.5 * g * dt_total
                Z = np.maximum(0.0, pz1 + vz0 * dt - 0.5 * g * (dt ** 2))

                proj_u = np.empty_like(X)
                proj_v = np.empty_like(Y)
                for idx in range(len(X)):
                    uv = calibrator.court_3d_to_pixel(X[idx], Y[idx], Z[idx])
                    if uv:
                        proj_u[idx], proj_v[idx] = uv
                    else:
                        proj_u[idx], proj_v[idx] = obs_u_arr[idx], obs_v_arr[idx]

                z_peak_excess = max(0.0, float(np.max(Z)) - z_peak_cap)
                res_px = np.concatenate([proj_u - obs_u_arr, proj_v - obs_v_arr])
                priors = np.array([
                    (px1 - x1_init) * w_end1,
                    (py1 - y1_init) * w_end1,
                    (pz1 - z1_init) * wz1,
                    (px2 - x2_init) * w_end2,
                    (py2 - y2_init) * w_end2,
                    (pz2 - z2_init) * wz2,
                    (kd - 0.25) * 4.0,
                    (g - 30.0) * 0.8,
                    z_peak_excess * 12.0,
                ])
                return np.concatenate([res_px, priors])

            lb1_x = max(-15.0, a1_x - dx1_tol)
            ub1_x = min(38.0, a1_x + dx1_tol)
            lb1_y = max(-18.0, a1_y - dy1_tol)
            ub1_y = min(60.0, a1_y + dy1_tol)
            lb2_x = max(-15.0, a2_x - dx2_tol)
            ub2_x = min(38.0, a2_x + dx2_tol)
            lb2_y = max(-18.0, a2_y - dy2_tol)
            ub2_y = min(60.0, a2_y + dy2_tol)

            if use_prev:
                lb1_x = max(lb1_x, x1_init - 1.2)
                ub1_x = min(ub1_x, x1_init + 1.2)
                lb1_y = max(lb1_y, y1_init - 1.5)
                ub1_y = min(ub1_y, y1_init + 1.5)
                z1_lo = max(z1_min, z1_init - 0.8)
                z1_hi = min(z1_max, z1_init + 0.8)
            else:
                z1_lo, z1_hi = z1_min, z1_max

            if z1_lo >= z1_hi:
                z1_hi = z1_lo + 0.05

            x0 = [
                float(np.clip(x1_init, lb1_x, ub1_x)),
                float(np.clip(y1_init, lb1_y, ub1_y)),
                float(np.clip(z1_init, z1_lo, z1_hi)),
                float(np.clip(x2_init, lb2_x, ub2_x)),
                float(np.clip(y2_init, lb2_y, ub2_y)),
                float(np.clip(z2_init, z2_min, z2_max)),
                0.25,
                30.0,
            ]
            lb = [lb1_x, lb1_y, z1_lo, lb2_x, lb2_y, z2_min, 0.0, 22.0]
            ub = [ub1_x, ub1_y, z1_hi, ub2_x, ub2_y, z2_max, 1.2, 36.0]

            try:
                opt = least_squares(residuals, x0, bounds=(lb, ub), max_nfev=80)
                if np.all(np.isfinite(opt.x)):
                    cand_x1, cand_y1, cand_z1, cand_x2, cand_y2, cand_z2, cand_kd, cand_g = opt.x
                    res_vec = residuals(opt.x)
                    n_px = len(obs_k)
                    px_errs = np.hypot(res_vec[:n_px], res_vec[n_px : 2 * n_px])
                    med_err = float(np.median(px_errs)) if len(px_errs) else 0.0
                    if np.isfinite(med_err) and med_err <= max(55.0, 75.0 * norm_px):
                        x1_init, y1_init, z1_init, x2_init, y2_init, z2_init, k_d, g_eff = (
                            cand_x1, cand_y1, cand_z1, cand_x2, cand_y2, cand_z2, cand_kd, cand_g
                        )
                        optimized = True
            except Exception:
                pass

        # Never let synthetic airborne-gap anchors overwrite observed positions when
        # 3D pose optimization could not run or failed to converge reliably.
        if not optimized and (a1.kind == "airborne_gap" or a2.kind == "airborne_gap"):
            return {}

        vz0 = (z2_init - z1_init) / dt_total + 0.5 * g_eff * dt_total
        segment_out: Dict[int, FlightPoint] = {}
        source = "ballistic" if optimized else "fallback"

        for k in range(k1, k2 + 1):
            t = segment_times[k-k1]
            dt = max(0.0, t - t1)
            tau = np.clip(dt / dt_total, 0.0, 1.0)
            s_tau = (1.0 - np.exp(-k_d * tau)) / (1.0 - np.exp(-k_d)) if abs(k_d) > 1e-3 else tau

            x_fit = x1_init + (x2_init - x1_init) * s_tau
            y_fit = y1_init + (y2_init - y1_init) * s_tau
            z_fit = float(max(0.0, z1_init + vz0 * dt - 0.5 * g_eff * (dt ** 2)))

            px = clean_pts[k]
            if px is not None:
                if not optimized:
                    # Preserve reliable observed court coordinates when pose-calibrated 3D optimization
                    # is unavailable or failed; never overwrite observed positions with straight-line guesses.
                    existing_ball = telemetry_stream[k].get("ball") or {}
                    obs_cft = existing_ball.get("court_ft") or calibrator.pixel_to_court_ft(px[0], px[1])
                    if obs_cft is not None and len(obs_cft) >= 2 and np.isfinite(obs_cft[0]) and np.isfinite(obs_cft[1]):
                        segment_out[k] = FlightPoint(float(obs_cft[0]), float(obs_cft[1]),
                                                     float(existing_ball.get("height_ft") or 0.0), True, source)
                    continue
                if calibrator.result.pose_calibrated:
                    # Smooth Gaussian ray-to-curve fusion (eliminates hard threshold jumps & ray sliding)
                    if k == k1 or k == k2:
                        segment_out[k] = FlightPoint(float(x_fit), float(y_fit), z_fit, True, source)
                        continue
                    ray_xy = calibrator.pixel_to_court_at_height_ft(px[0], px[1], z_fit)
                    if ray_xy is not None:
                        rx, ry = ray_xy
                        err_ft = float(np.hypot(rx - x_fit, (ry - y_fit) * 0.75))
                        w_ray = float(0.42 * np.exp(-0.5 * ((err_ft / 5.0) ** 2)))
                        bx = w_ray * rx + (1.0 - w_ray) * x_fit
                        by = w_ray * ry + (1.0 - w_ray) * y_fit
                        segment_out[k] = FlightPoint(float(bx), float(by), z_fit, True, source)
                        continue

            segment_out[k] = FlightPoint(float(x_fit), float(y_fit), z_fit, px is not None, source)

        # Light 3-point zero-phase interior smoothing along optimized 3D segments to suppress per-frame bbox jitter
        if optimized and (k2 - k1) >= 4:
            ks = list(range(k1, k2 + 1))
            xs_seg = [segment_out[k][0] for k in ks]
            ys_seg = [segment_out[k][1] for k in ks]
            for idx_s in range(1, len(ks) - 1):
                k_curr = ks[idx_s]
                t0, tm, t2 = segment_times[idx_s-1:idx_s+2]
                frac = (tm - t0) / (t2 - t0)
                sx, sy = (0.56 * axis[idx_s] + 0.44 * ((1-frac)*axis[idx_s-1] + frac*axis[idx_s+1])
                          for axis in (xs_seg, ys_seg))
                segment_out[k_curr] = segment_out[k_curr]._replace(x=float(sx), y=float(sy))

        return segment_out

    def reconstruct_stream(
        self,
        telemetry_stream: List[Dict[str, Any]],
        bounces: List[Dict[str, Any]],
        calibrator: CourtCalibrator,
        *, contacts=None, practice_bounces: Optional[List[Dict[str, Any]]] = None,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """
        Post-processes the full rally telemetry_stream so camera reticle AND 2D minimap
        remain 1-to-1 locked onto the exact same physical 3D ball across all frames,
        without fabricating phantom balls across long untracked non-rally intervals.
        """
        if not telemetry_stream or not calibrator.result.calibrated:
            return telemetry_stream, bounces

        scale_px = calibrator.get_court_pixel_scale()
        clean_pts = self._scrub_outliers(telemetry_stream, scale_px=scale_px)
        anchors, updated_bounces = self._find_shot_anchors(
            telemetry_stream,
            clean_pts,
            bounces,
            calibrator,
            contacts,
            practice_bounces=practice_bounces,
        )

        if len(anchors) < 2:
            return telemetry_stream, updated_bounces

        times = stream_times(telemetry_stream)
        max_gap_s = 0.45
        obs_indices = [i for i, p in enumerate(clean_pts) if p is not None]

        norm_px = max(0.45, scale_px)
        img_sz = calibrator.result.image_size

        def _gap_span_at(k_idx: int) -> float:
            if clean_pts[k_idx] is not None:
                return 0
            # Binary search in obs_indices
            pos = int(np.searchsorted(obs_indices, k_idx))
            if pos == 0 or pos >= len(obs_indices):
                return 999999
            return times[obs_indices[pos]] - times[obs_indices[pos - 1]]

        def _broken(first, last):
            dt = times[last] - times[first]
            p0, p1 = clean_pts[first], clean_pts[last]
            distance = float(np.hypot(p1[0] - p0[0], p1[1] - p0[1]))
            tid0 = telemetry_stream[first]["ball"].get("track_id")
            tid1 = telemetry_stream[last]["ball"].get("track_id")
            gap = last > first + 1
            return (dt > max_gap_s or (gap and distance > norm_px * max(95, 42 * dt * 30))
                    or (tid0 is not None and tid1 is not None and tid0 != tid1
                        and (gap or distance > 85 * norm_px)))

        def _split_broken_runs(a1: ShotAnchor, a2: ShotAnchor) -> List[List[int]]:
            runs = []
            for k in range(a1.frame_idx, a2.frame_idx + 1):
                if clean_pts[k] is None:
                    continue
                if not runs or _broken(runs[-1][-1], k):
                    runs.append([])
                runs[-1].append(k)
            return runs

        def _make_airborne_gap_anchor(frame_k: int, ref_anchor: ShotAnchor, descending_to_ref: bool) -> Optional[ShotAnchor]:
            px = clean_pts[frame_k]
            if px is None:
                return None
            t_k = times[frame_k]
            dt_ref = abs(ref_anchor.timestamp_s - t_k)
            if descending_to_ref and ref_anchor.kind == "ground_bounce":
                h_est = float(np.clip(0.5 * self.gravity_ft_s2 * (dt_ref ** 2) + 8.0 * dt_ref, 3.0, 16.0))
            else:
                h_est = float(np.clip(ref_anchor.height_ft + 5.0 * dt_ref + 2.5, 3.0, 14.0))
            cft = (
                calibrator.pixel_to_court_at_height_ft(px[0], px[1], h_est)
                if calibrator.result.pose_calibrated
                else calibrator.pixel_to_court_ft(px[0], px[1])
            )
            rx, ry = ref_anchor.court_xy_ft
            if (
                cft is None
                or abs(float(cft[0]) - rx) > 14.0
                or abs(float(cft[1]) - ry) > 22.0
                or float(cft[1]) < -14.0
                or float(cft[1]) > 58.0
            ):
                # Keep initial guess physically near the paired anchor so least_squares converges cleanly
                y_shift = 4.0 if ry < 22.0 else -4.0
                cft_xy = (float(np.clip(rx, -6.0, 26.0)), float(np.clip(ry + y_shift, -8.0, 52.0)))
            else:
                cft_xy = (float(cft[0]), float(cft[1]))
            return ShotAnchor(
                frame_idx=frame_k,
                timestamp_s=t_k,
                kind="airborne_gap",
                court_xy_ft=cft_xy,
                height_ft=h_est,
                pixel_xy=px,
            )

        reconstructed: Dict[int, FlightPoint] = {}
        failed_opt_frames: set = set()
        prev_state: Optional[Tuple[float, float, float]] = None
        for i in range(len(anchors) - 1):
            a1, a2 = anchors[i], anchors[i + 1]
            runs = _split_broken_runs(a1, a2)
            if len(runs) > 1 or a2.timestamp_s - a1.timestamp_s > 2.4:
                if not calibrator.result.pose_calibrated:
                    prev_state = None
                    continue
                # Reconstruct unbroken leading/trailing runs around an out-of-frame gap
                # (e.g., high lob descending into a far bounce) instead of dropping them to flat z=2.5 ft.
                end_state: Optional[Tuple[float, float, float]] = None
                for run in runs:
                    if len(run) < 3 or run[-1] <= run[0]:
                        continue
                    r0, r1 = run[0], run[-1]
                    t0 = times[r0]
                    t1 = times[r1]
                    if (t1 - t0) > 2.4:
                        continue
                    if r0 == a1.frame_idx:
                        if a1.kind == "endpoint" and len(run) >= 5:
                            # Neither end is a physical bounce/paddle anchor; solve via fixed-gravity free flight.
                            continue
                        sub_a1 = a1
                        sub_a2 = _make_airborne_gap_anchor(r1, a1, descending_to_ref=False)
                        sub_prev = prev_state
                    elif r1 == a2.frame_idx:
                        if a2.kind == "endpoint" and len(run) >= 5:
                            # Neither end is a physical bounce/paddle anchor; let fixed-gravity free flight solve it.
                            continue
                        sub_a1 = _make_airborne_gap_anchor(r0, a2, descending_to_ref=True)
                        sub_a2 = a2
                        sub_prev = None
                    else:
                        continue
                    if sub_a1 is None or sub_a2 is None:
                        continue
                    sub_seg = self._reconstruct_segment(
                        telemetry_stream,
                        clean_pts,
                        sub_a1,
                        sub_a2,
                        calibrator,
                        prev_anchor_state=sub_prev,
                    )
                    if not sub_seg:
                        failed_opt_frames.update(run)
                        continue
                    reconstructed.update(sub_seg)
                    if r1 == a2.frame_idx and a2.frame_idx in sub_seg and a2.kind != "endpoint":
                        end_state = (sub_seg[a2.frame_idx][0], sub_seg[a2.frame_idx][1], sub_seg[a2.frame_idx][2])
                prev_state = end_state
                continue
            seg = self._reconstruct_segment(
                telemetry_stream,
                clean_pts,
                a1,
                a2,
                calibrator,
                prev_anchor_state=prev_state,
            )
            reconstructed.update(seg)
            end_k = a2.frame_idx
            if end_k in seg and a2.kind != "endpoint":
                prev_state = (seg[end_k][0], seg[end_k][1], seg[end_k][2])
            else:
                prev_state = None

        box_half = max(3.5, round(6.0 * scale_px, 1))
        # For unbroken observed runs that lacked two-sided anchors (e.g., high trailing lobs
        # or deep baseline exits), fit a fixed-gravity 3D RK4 free-flight arc before falling
        # back to flat height=2.5 ft projection.
        if calibrator.result.pose_calibrated:
            unrec = [k for k in obs_indices if k not in reconstructed and k not in failed_opt_frames]
            free_runs: List[List[int]] = []
            for k in unrec:
                if not free_runs:
                    free_runs.append([k])
                    continue
                prev_k = free_runs[-1][-1]
                tid_a = (telemetry_stream[prev_k].get("ball") or {}).get("track_id")
                tid_b = (telemetry_stream[k].get("ball") or {}).get("track_id")
                if (
                    (times[k] - times[prev_k]) <= 0.28
                    and (tid_a is None or tid_b is None or tid_a == tid_b)
                    and (times[k] - times[free_runs[-1][0]]) <= 2.4
                ):
                    free_runs[-1].append(k)
                else:
                    free_runs.append([k])

            for run in free_runs:
                if len(run) < 5:
                    continue
                samples_3d = [
                    (times[k], clean_pts[k][0], clean_pts[k][1])
                    for k in run
                    if clean_pts[k] is not None
                ]
                arc = fit_3d_free_flight(samples_3d, calibrator, optimizer=least_squares)
                if arc is not None and arc.reproj_rmse_px <= max(12.0, 16.0 * norm_px):
                    for k in run:
                        (fx, fy, fz), _ = arc.evaluate(times[k])
                        reconstructed[k] = FlightPoint(float(fx), float(fy), float(max(0.0, fz)), True, "free_flight")
                else:
                    failed_opt_frames.update(run)

            # Fallback for remaining short isolated observed frames
            for k in obs_indices:
                if k in reconstructed or k in failed_opt_frames:
                    continue
                px_k = clean_pts[k]
                if px_k is None:
                    continue
                cft_h = calibrator.pixel_to_court_at_height_ft(px_k[0], px_k[1], 2.5)
                if cft_h is not None:
                    reconstructed[k] = FlightPoint(float(cft_h[0]), float(cft_h[1]), 2.5, True, "fallback")

        keys = sorted(reconstructed.keys())
        for k in keys:
            mx, my, mz, is_obs, height_source = reconstructed[k]
            mx_r, my_r, mz_r = round(float(mx), 2), round(float(my), 2), round(float(mz), 2)
            rec = telemetry_stream[k]
            ball = rec.get("ball")

            if is_obs and ball is not None and not ball.get("interpolated", False):
                # Observed frame: keep EXACT tracked pixel, sync minimap_court_ft to 3D ballistic Ground Shadow
                ball["minimap_court_ft"] = [mx_r, my_r]
                ball["ground_shadow_ft"] = [mx_r, my_r]
                ball["court_ft"] = [mx_r, my_r]
                ball["height_ft"] = mz_r
            else:
                # Do not fabricate balls across long untracked non-rally intervals (> 0.45s gap)
                gap_span = _gap_span_at(k)
                if gap_span > max_gap_s:
                    continue

                pos = int(np.searchsorted(obs_indices, k))
                chord_pt: Optional[Tuple[float, float]] = None
                chord_dist = 0.0
                if 0 < pos < len(obs_indices):
                    ip, inx = obs_indices[pos - 1], obs_indices[pos]
                    tid_p = (telemetry_stream[ip].get("ball") or {}).get("track_id")
                    tid_n = (telemetry_stream[inx].get("ball") or {}).get("track_id")
                    p_prev, p_next = clean_pts[ip], clean_pts[inx]
                    chord_dist = float(np.hypot(p_next[0] - p_prev[0], p_next[1] - p_prev[1]))
                    if (tid_p is not None and tid_n is not None and tid_p != tid_n) or chord_dist > max(95.0 * norm_px, 42.0 * norm_px * 30 * (times[inx] - times[ip])):
                        if ball is not None and ball.get("interpolated", False):
                            rec["ball"] = None
                        continue
                    frac = (times[k] - times[ip]) / (times[inx] - times[ip])
                    chord_pt = (p_prev[0] + frac * (p_next[0] - p_prev[0]), p_prev[1] + frac * (p_next[1] - p_prev[1]))

                px_proj = calibrator.court_3d_to_pixel(mx, my, mz)
                # Without camera pose the projection assumes z=0, so use
                # the observed image chord at the frame's presentation time.
                px_ok = px_proj is not None and calibrator.result.pose_calibrated
                if px_ok and img_sz is not None:
                    iw, ih = img_sz
                    if px_proj[0] < -20.0 or px_proj[0] > (iw + 20.0) or px_proj[1] < -20.0 or px_proj[1] > (ih + 20.0):
                        px_ok = False
                if px_ok and chord_pt is not None:
                    dev_lim = max(42.0 * norm_px, 0.40 * chord_dist + 18.0 * norm_px)
                    if float(np.hypot(px_proj[0] - chord_pt[0], px_proj[1] - chord_pt[1])) > dev_lim:
                        px_ok = False

                if px_ok:
                    px_list = [round(px_proj[0], 1), round(px_proj[1], 1)]
                elif chord_pt is not None:
                    # On a flat calibration keep minimap and image coordinates in sync.
                    if not calibrator.result.pose_calibrated:
                        xy = calibrator.pixel_to_court_ft(*chord_pt)
                        if xy:
                            mx_r, my_r = (round(v, 2) for v in xy)
                    existing_px = ball.get("pixel") if ball else None
                    dev_lim = max(42.0 * norm_px, 0.40 * chord_dist + 18.0 * norm_px)
                    if calibrator.result.pose_calibrated and existing_px and float(np.hypot(existing_px[0] - chord_pt[0], existing_px[1] - chord_pt[1])) <= dev_lim:
                        px_list = [round(float(existing_px[0]), 1), round(float(existing_px[1]), 1)]
                    else:
                        px_list = [round(chord_pt[0], 1), round(chord_pt[1], 1)]
                else:
                    px_list = ball.get("pixel") if ball else None

                if px_list is None:
                    continue

                box_list = [round(px_list[0] - box_half, 1), round(px_list[1] - box_half, 1), round(px_list[0] + box_half, 1), round(px_list[1] + box_half, 1)]
                if ball is not None:
                    ball["pixel"] = px_list
                    ball["box"] = box_list
                    ball["court_ft"] = [mx_r, my_r]
                    ball["minimap_court_ft"] = [mx_r, my_r]
                    ball["ground_shadow_ft"] = [mx_r, my_r]
                    ball["height_ft"] = mz_r
                    ball["interpolated"] = True
                else:
                    tid_inherit = (telemetry_stream[obs_indices[pos - 1]].get("ball") or {}).get("track_id") if pos > 0 else None
                    rec["ball"] = {
                        "frame_idx": k,
                        "timestamp_s": times[k],
                        "pixel": px_list,
                        "box": box_list,
                        "conf": 0.0,
                        "speed_mph": 0.0,
                        "speed_px_per_frame": 0.0,
                        "court_ft": [mx_r, my_r],
                        "minimap_court_ft": [mx_r, my_r],
                        "ground_shadow_ft": [mx_r, my_r],
                        "height_ft": mz_r,
                        "interpolated": True,
                        "track_id": tid_inherit,
                    }

            rec["ball"]["height_source"] = height_source

        return telemetry_stream, updated_bounces
