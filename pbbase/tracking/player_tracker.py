"""
player_tracker.py - Multi-Person Tracking with Court Perspective & Persistent Canonical Slots.
Pure spatial tracking: NO scoring rules or foul judgments.
"""
from typing import Dict, List, Optional, Tuple, Any
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from pbbase.court.homography import CourtCalibrator


def _box_iou(b1: List[float], b2: List[float]) -> float:
    xA = max(b1[0], b2[0])
    yA = max(b1[1], b2[1])
    xB = min(b1[2], b2[2])
    yB = min(b1[3], b2[3])
    inter = max(0.0, xB - xA) * max(0.0, yB - yA)
    if inter <= 0.0:
        return 0.0
    area1 = max(0.0, b1[2] - b1[0]) * max(0.0, b1[3] - b1[1])
    area2 = max(0.0, b2[2] - b2[0]) * max(0.0, b2[3] - b2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0.0 else 0.0


def _center(box: List[float]) -> Tuple[float, float]:
    return float((box[0] + box[2]) / 2.0), float((box[1] + box[3]) / 2.0)


def _extract_appearance_feature(frame: Optional[np.ndarray], box: List[float]) -> Optional[np.ndarray]:
    """
    Extracts a multi-cue upper+lower HSV appearance descriptor (torso 15%-55%,
    shorts/skirt 55%-85%, central 60% width to minimize court background bleed).
    Captures Hue (on chromatic pixels), Saturation, and Value so partners wearing
    white/black/neutral kits remain reliably separated across crossovers and breaks.
    """
    if frame is None or frame.size == 0:
        return None
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    bw = max(6, x2 - x1)
    bh = max(10, y2 - y1)

    cx1 = max(0, min(w - 1, x1 + int(0.20 * bw)))
    cx2 = max(cx1 + 4, min(w, x2 - int(0.20 * bw)))

    def _region_desc(frac_lo: float, frac_hi: float) -> Optional[np.ndarray]:
        ry1 = max(0, min(h - 1, y1 + int(frac_lo * bh)))
        ry2 = max(ry1 + 4, min(h, y1 + int(frac_hi * bh)))
        patch = frame[ry1:ry2, cx1:cx2]
        if patch.size == 0 or patch.shape[0] < 4 or patch.shape[1] < 4:
            return None
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        chroma_mask = (hsv[:, :, 1] >= 30).astype(np.uint8) * 255
        if int(np.count_nonzero(chroma_mask)) >= 8:
            h_hist = cv2.calcHist([hsv], [0], chroma_mask, [12], [0, 180]).flatten()
        else:
            h_hist = np.zeros(12, dtype=np.float32)
        s_hist = cv2.calcHist([hsv], [1], None, [8], [0, 256]).flatten()
        v_hist = cv2.calcHist([hsv], [2], None, [8], [0, 256]).flatten()
        parts = []
        for hist in (h_hist, s_hist, v_hist):
            total = float(np.sum(hist))
            parts.append((hist / total) if total > 1e-6 else np.zeros_like(hist, dtype=np.float32))
        return np.concatenate(parts).astype(np.float32)

    upper = _region_desc(0.15, 0.55)
    lower = _region_desc(0.55, 0.85)
    if upper is None and lower is None:
        return None
    if upper is None:
        upper = np.zeros(28, dtype=np.float32)
    if lower is None:
        lower = np.zeros(28, dtype=np.float32)
    desc = np.concatenate([upper, lower]).astype(np.float32)
    total = float(np.sum(desc))
    if total > 1e-6:
        desc = desc / total
    return desc


def _compare_appearance(hist1: Optional[np.ndarray], hist2: Optional[np.ndarray]) -> float:
    """Computes Bhattacharyya distance in [0.0, 1.0], preserving strong chromatic Hue
    discrimination while falling back cleanly to Saturation/Value on neutral kits."""
    if hist1 is None or hist2 is None or hist1.shape != hist2.shape:
        return 0.5
    try:
        a = hist1.astype(np.float32)
        b = hist2.astype(np.float32)
        if a.size == 56:
            def _bhatt(u: np.ndarray, v: np.ndarray) -> Optional[float]:
                su, sv = float(np.sum(u)), float(np.sum(v))
                if su <= 1e-6 or sv <= 1e-6:
                    return None
                d = cv2.compareHist(u / su, v / sv, cv2.HISTCMP_BHATTACHARYYA)
                return float(np.clip(d, 0.0, 1.0)) if np.isfinite(d) else None

            region_dists = []
            for offset in (0, 28):
                h_d = _bhatt(a[offset:offset + 12], b[offset:offset + 12])
                s_d = _bhatt(a[offset + 12:offset + 20], b[offset + 12:offset + 20])
                v_d = _bhatt(a[offset + 20:offset + 28], b[offset + 20:offset + 28])
                sv_vals = [d for d in (s_d, v_d) if d is not None]
                sv_d = float(np.mean(sv_vals)) if sv_vals else None
                if h_d is not None and sv_d is not None:
                    region_dists.append(max(0.80 * h_d + 0.20 * sv_d, 0.70 * sv_d + 0.30 * h_d))
                elif h_d is not None:
                    region_dists.append(h_d)
                elif sv_d is not None:
                    region_dists.append(sv_d)
            if region_dists:
                return float(np.clip(np.mean(region_dists), 0.0, 1.0))

        dist = cv2.compareHist(a, b, cv2.HISTCMP_BHATTACHARYYA)
        if np.isnan(dist) or np.isinf(dist):
            return 0.5
        return float(np.clip(dist, 0.0, 1.0))
    except Exception:
        return 0.5


class CanonicalPlayerTracker:
    """
    Robust Multi-Object Player Tracker with:
    - Canonical 4-Player Doubles Slots (P1, P2 near court; P3, P4 far court)
    - Metric Court Envelope Spectator Rejection (rejects bench warmers and spectators)
    - Net Partition Barrier (infinite cost across the 22ft net line)
    - Multi-Objective Hungarian matching (motion prediction + IoU + Torso HSV appearance)
    - Appearance-aware association during cross-overs and kitchen stacking
    - Motion-prediction coasting across brief player swings/occlusions
    - Ground foot projection via CourtCalibrator
    """
    def __init__(
        self,
        max_players: int = 4,
        max_lost_frames: int = 60,
        max_coast_frames: int = 10,
        smooth_alpha: float = 0.70,
    ):
        self.max_players = max_players
        self.max_lost_frames = max_lost_frames
        self.max_coast_frames = max_coast_frames
        self.smooth_alpha = smooth_alpha

        self.slots: Dict[int, Dict[str, Any]] = {}
        self.next_slot_id = 1
        self.prev_court_pos: Dict[int, Tuple[float, float, float]] = {}  # id -> (X_ft, Y_ft, timestamp)
        # Persistent appearance gallery survives dead-ball departures and camera cuts
        # so partners re-acquire their canonical IDs (P1 vs P2, P3 vs P4) across points.
        self.appearance_gallery: Dict[int, Dict[str, Any]] = {}

    def reset(self):
        """Reset all active tracking slots (e.g., on new clip)."""
        self.slots.clear()
        self.next_slot_id = 1
        self.prev_court_pos.clear()
        self.appearance_gallery.clear()

    def pause_for_cut(self):
        """Clear transient boxes/velocities across a camera cut while preserving player Re-ID gallery."""
        self.slots.clear()
        self.prev_court_pos.clear()

    def update(
        self,
        raw_detections: List[Dict[str, Any]],
        frame_shape: Tuple[int, int],
        timestamp_s: float,
        court_calibrator: CourtCalibrator,
        frame: Optional[np.ndarray] = None,
    ) -> List[Dict[str, Any]]:
        h, w = frame_shape[:2]

        # 1. Filter out spectators and bench sitters outside court athletic perimeter
        valid_cands = []
        court_calibrated = court_calibrator.result.calibrated
        court_corners = court_calibrator.result.corners_px
        court_poly = np.array(court_corners, dtype=np.int32) if len(court_corners) == 4 else None

        for det in raw_detections:
            box = det["box"]
            bw = box[2] - box[0]
            bh = box[3] - box[1]
            foot_x, foot_y = det["foot_px"]

            # Aspect ratio & minimum size filter
            if bh < 0.05 * h or bw < 0.015 * w:
                continue

            # A head at the near edge can project *inside* the athletic apron
            # because the detector puts its feet at the bottom of the image.
            if court_calibrated and box[3] >= h - 2 and bh < 0.16 * h:
                continue

            court_ft = None
            if court_calibrated:
                court_ft = court_calibrator.pixel_to_court_ft(foot_x, foot_y)
                if court_ft is not None:
                    cx_ft, cy_ft = court_ft
                    # A few pixels of foot error can move a deep receiver
                    # outside the baseline margin. Allow that uncertainty only
                    # for a full, upright detection between the sidelines.
                    margin = 8.0
                    if (0 <= cx_ft <= 20 and bh > bw and box[1] > 0 and box[3] < h - 1
                            and det["conf"] >= 0.5):
                        margin += 2.0
                    if not (-6.0 <= cx_ft <= 26.0 and -margin <= cy_ft <= 44.0 + margin):
                        continue
            elif court_poly is not None:
                scale_px = court_calibrator.get_court_pixel_scale((h, w)) if court_calibrator is not None else 1.0
                dist = cv2.pointPolygonTest(court_poly, (foot_x, foot_y), measureDist=True)
                if dist < (-55.0 * scale_px):
                    continue

            # Net side determination
            if court_ft is not None:
                side = "near" if court_ft[1] > 22.0 else "far"
            else:
                side = "near" if foot_y > 0.45 * h else "far"

            # Appearance signature
            app_feat = _extract_appearance_feature(frame, box)

            valid_cands.append({
                "box": box,
                "conf": det["conf"],
                "foot_px": (foot_x, foot_y),
                "side": side,
                "appearance": app_feat,
            })

        # 2. Candidate NMS Deduplication (highest confidence first)
        valid_cands.sort(key=lambda c: c["conf"], reverse=True)
        deduped = []
        for cand in valid_cands:
            b = cand["box"]
            is_dup = False
            for kept in deduped:
                if _box_iou(b, kept["box"]) > 0.35:
                    is_dup = True
                    break
                cx, cy = _center(b)
                kb = kept["box"]
                if kb[0] <= cx <= kb[2] and kb[1] <= cy <= kb[3]:
                    is_dup = True
                    break
            if not is_dup:
                deduped.append(cand)

        # 3. Hungarian Multi-Objective Association with existing slots
        slot_ids = list(self.slots.keys())
        num_slots = len(slot_ids)
        num_cands = len(deduped)
        max_dist = 0.35 * np.hypot(w, h)

        assigned_slots = {}
        matched_cands = set()

        if num_slots > 0 and num_cands > 0:
            cost_matrix = np.full((num_slots, num_cands), 1e5, dtype=np.float32)

            for s_idx, sid in enumerate(slot_ids):
                slot = self.slots[sid]
                s_box = slot["smooth_box"]
                vel = slot.get("velocity", [0.0, 0.0])
                c_pred = (_center(s_box)[0] + vel[0], _center(s_box)[1] + vel[1])
                slot_side = slot.get("side", "unknown")
                slot_app = slot.get("appearance")

                for c_idx, cand in enumerate(deduped):
                    # Strict Net Partition Barrier: Player cannot jump across the net!
                    if slot_side != "unknown" and cand["side"] != "unknown" and slot_side != cand["side"]:
                        continue

                    c_det = _center(cand["box"])
                    dist = np.hypot(c_pred[0] - c_det[0], c_pred[1] - c_det[1])
                    if dist > max_dist:
                        continue

                    iou = _box_iou(s_box, cand["box"])
                    dist_norm = dist / max_dist
                    app_dist = _compare_appearance(slot_app, cand.get("appearance"))

                    # Multi-objective weighted cost function with appearance preservation
                    app_penalty = 0.35 if app_dist > 0.65 else 0.0
                    cost = 0.30 * dist_norm + 0.25 * (1.0 - iou) + 0.45 * app_dist + app_penalty
                    cost_matrix[s_idx, c_idx] = cost

            cost_matrix = np.nan_to_num(cost_matrix, nan=1e5, posinf=1e5, neginf=1e5)
            row_ind, col_ind = linear_sum_assignment(cost_matrix)
            for r, c in zip(row_ind, col_ind):
                if cost_matrix[r, c] < 0.88:
                    sid = slot_ids[r]
                    assigned_slots[sid] = deduped[c]
                    matched_cands.add(c)

        # 4. Update matched slots
        for sid, cand in assigned_slots.items():
            slot = self.slots[sid]
            curr_box = cand["box"]
            prev_center = _center(slot["smooth_box"])
            new_center = _center(curr_box)
            vx = new_center[0] - prev_center[0]
            vy = new_center[1] - prev_center[1]

            prev_vx, prev_vy = slot.get("velocity", [0.0, 0.0])
            slot["velocity"] = [0.6 * vx + 0.4 * prev_vx, 0.6 * vy + 0.4 * prev_vy]
            slot["box"] = curr_box

            a = self.smooth_alpha
            s_box = slot["smooth_box"]
            slot["smooth_box"] = [a * c + (1.0 - a) * p for c, p in zip(curr_box, s_box)]
            slot["lost"] = 0
            slot["hits"] += 1
            slot["side"] = cand["side"]

            # Running appearance blend + persistent gallery refresh
            if cand.get("appearance") is not None:
                if slot.get("appearance") is None:
                    slot["appearance"] = cand["appearance"]
                else:
                    slot["appearance"] = 0.80 * slot["appearance"] + 0.20 * cand["appearance"]
                if slot["hits"] >= 5:
                    self.appearance_gallery[sid] = {
                        "side": cand["side"],
                        "appearance": slot["appearance"].copy(),
                    }

            fx = (slot["smooth_box"][0] + slot["smooth_box"][2]) / 2.0
            fy = slot["smooth_box"][3]
            slot.setdefault("history", []).append((int(fx), int(fy)))
            if len(slot["history"]) > 25:
                slot["history"].pop(0)

        # 5. Handle unmatched slots (coasting)
        for sid in slot_ids:
            if sid not in assigned_slots:
                slot = self.slots[sid]
                slot["lost"] += 1
                vel = slot.get("velocity", [0.0, 0.0])
                decay = 0.75 ** slot["lost"]
                dx, dy = vel[0] * decay, vel[1] * decay
                s_box = slot["smooth_box"]
                slot["smooth_box"] = [s_box[0] + dx, s_box[1] + dy, s_box[2] + dx, s_box[3] + dy]

        # Purge stale tracks
        for sid in list(self.slots.keys()):
            if self.slots[sid]["lost"] > self.max_lost_frames:
                del self.slots[sid]
                self.prev_court_pos.pop(sid, None)

        # 6. Allocate canonical slots for unmatched high-confidence candidates,
        # using the persistent appearance gallery to re-identify returning players
        # after dead-ball departures, side switches, or broadcast cuts.
        unmatched_cands = [deduped[i] for i in range(num_cands) if i not in matched_cands]
        for side_name, side_ids in (("near", [1, 2]), ("far", [3, 4])):
            side_cands = [c for c in unmatched_cands if c.get("side", "near") == side_name]
            if not side_cands:
                continue
            used_ids = set(self.slots.keys())
            free_side_ids = [sid for sid in side_ids if sid not in used_ids and sid <= self.max_players]
            if len(free_side_ids) >= 1 and any(sid in self.appearance_gallery for sid in free_side_ids):
                cost_reid = np.full((len(side_cands), len(free_side_ids)), 0.5, dtype=np.float32)
                for ci, cand in enumerate(side_cands):
                    for fi, sid in enumerate(free_side_ids):
                        gal = self.appearance_gallery.get(sid)
                        if gal is not None and gal.get("side") == side_name:
                            cost_reid[ci, fi] = _compare_appearance(gal.get("appearance"), cand.get("appearance"))
                r_ind, c_ind = linear_sum_assignment(cost_reid)
                reid_assigned = set()
                for r, c in zip(r_ind, c_ind):
                    if len(self.slots) >= self.max_players:
                        break
                    sid = free_side_ids[c]
                    cand = side_cands[r]
                    box = cand["box"]
                    fx = (box[0] + box[2]) / 2.0
                    fy = box[3]
                    gal = self.appearance_gallery.get(sid)
                    init_app = cand.get("appearance")
                    if init_app is None and gal is not None:
                        init_app = gal.get("appearance")
                    self.slots[sid] = {
                        "box": box,
                        "smooth_box": list(box),
                        "lost": 0,
                        "hits": 1,
                        "side": cand["side"],
                        "appearance": init_app,
                        "velocity": [0.0, 0.0],
                        "history": [(int(fx), int(fy))],
                    }
                    reid_assigned.add(id(cand))
                unmatched_cands = [c for c in unmatched_cands if id(c) not in reid_assigned]

        for cand in unmatched_cands:
            if len(self.slots) < self.max_players:
                used_ids = set(self.slots.keys())
                cand_side = cand.get("side", "near")
                preferred = [1, 2, 3, 4] if cand_side == "near" else [3, 4, 1, 2]
                if court_calibrated and self.max_players == 4:
                    # Never let a third person on one side occupy the slot
                    # of an obscured opponent. They cannot match across the net.
                    preferred = preferred[:2]
                    if used_ids.issuperset(preferred):
                        continue
                avail_id = next((i for i in preferred if i not in used_ids and i <= self.max_players), None)
                if avail_id is None:
                    avail_id = next((i for i in range(1, self.max_players + 1) if i not in used_ids), None)
                if avail_id is None:
                    avail_id = self.next_slot_id
                    self.next_slot_id += 1

                box = cand["box"]
                fx = (box[0] + box[2]) / 2.0
                fy = box[3]
                self.slots[avail_id] = {
                    "box": box,
                    "smooth_box": list(box),
                    "lost": 0,
                    "hits": 1,
                    "side": cand["side"],
                    "appearance": cand.get("appearance"),
                    "velocity": [0.0, 0.0],
                    "history": [(int(fx), int(fy))],
                }

        # 7. Compute Metric Court Coordinates & Speed with Split-Step Damping & Court-Space EMA
        active_telemetry = []
        for sid, slot in sorted(self.slots.items()):
            if slot["lost"] <= self.max_coast_frames:
                box = [round(v, 2) for v in slot["smooth_box"]]
                fx = (box[0] + box[2]) / 2.0
                fy = box[3]
                raw_court_ft = court_calibrator.pixel_to_court_ft(fx, fy)
                court_ft = raw_court_ft

                speed_mph = 0.0
                if raw_court_ft is not None:
                    rx, ry = float(raw_court_ft[0]), float(raw_court_ft[1])
                    # Enforce physical net partition boundary on ground projection
                    if slot["side"] == "far":
                        ry = min(21.6, ry)
                    elif slot["side"] == "near":
                        ry = max(22.4, ry)
                    rx = float(np.clip(rx, -5.0, 25.0))
                    ry = float(np.clip(ry, -7.0, 51.0))

                    if sid in self.prev_court_pos:
                        px_prev, py_prev, t_prev = self.prev_court_pos[sid]
                        dt = timestamp_s - t_prev
                        step_ft = float(np.hypot(rx - px_prev, ry - py_prev))
                        if 0.001 < dt < 0.35 and step_ft < 5.0:
                            # Dampen sudden upward y2 bounding-box jumps (split-steps / lunges) in depth Y
                            alpha_x = 0.65
                            alpha_y = 0.38 if (ry < py_prev - 0.6 and abs(rx - px_prev) < 0.8) else 0.55
                            sx = alpha_x * rx + (1.0 - alpha_x) * px_prev
                            sy = alpha_y * ry + (1.0 - alpha_y) * py_prev
                        else:
                            sx, sy = rx, ry

                        if 0.001 < dt < 0.5:
                            dist_ft = float(np.hypot(sx - px_prev, sy - py_prev))
                            speed_ft_s = dist_ft / dt
                            speed_mph = float(np.clip(speed_ft_s * 0.681818, 0.0, 22.0))
                        court_ft = (sx, sy)
                    else:
                        court_ft = (rx, ry)

                    self.prev_court_pos[sid] = (court_ft[0], court_ft[1], timestamp_s)

                active_telemetry.append({
                    "id": sid,
                    "slot": f"P{sid}",
                    "box": box,
                    "foot_px": (round(fx, 1), round(fy, 1)),
                    "court_ft": (round(court_ft[0], 2), round(court_ft[1], 2)) if court_ft else None,
                    "speed_mph": round(speed_mph, 1),
                    "is_coasting": slot["lost"] > 0,
                    "side": slot["side"],
                    "history": list(slot.get("history", [])),
                })

        return active_telemetry
