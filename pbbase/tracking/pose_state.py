"""Lightweight multi-player pose state enrichment (ankles, wrists, facing_net).

Uses the local YOLOv26-pose model (when present) at a configurable frame stride
to populate structured player pose cues consumed by dead-ball reset detection
(`player_state.py`) and future NVZ/paddle contact modules.
"""
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


DEFAULT_POSE_WEIGHTS = os.path.join(
    os.path.dirname(__file__), "..", "..", "weights", "yolo26n-pose.pt"
)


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


def infer_facing_net(
    keypoints: List[List[float]],
    side: str,
    box_width: float,
) -> Optional[bool]:
    """Conservatively infer whether a tracked player is facing the net.

    COCO-17 indices:
      0: nose, 1: left_eye, 2: right_eye, 5: left_shoulder, 6: right_shoulder
    Returns True/False only when shoulder orientation and facial visibility
    clearly agree; returns None when sideways or uncertain.
    """
    if not keypoints or len(keypoints) < 17 or side not in ("near", "far"):
        return None
    nose, l_eye, r_eye = keypoints[0], keypoints[1], keypoints[2]
    l_sh, r_sh = keypoints[5], keypoints[6]
    if min(l_sh[2], r_sh[2]) < 0.35:
        return None

    sh_dx = float(l_sh[0]) - float(r_sh[0])
    min_span = max(8.0, 0.14 * max(20.0, float(box_width)))
    if abs(sh_dx) < min_span:
        return None

    face_visible = float(nose[2]) >= 0.45 and max(float(l_eye[2]), float(r_eye[2])) >= 0.40
    face_hidden = float(nose[2]) < 0.25 and max(float(l_eye[2]), float(r_eye[2])) < 0.25

    # Facing toward camera => person's left shoulder appears to the RIGHT of right shoulder (sh_dx > 0)
    facing_camera = sh_dx > 0.0 and face_visible
    facing_away_from_camera = sh_dx < 0.0 and face_hidden

    if side == "far":
        if facing_camera:
            return True
        if facing_away_from_camera:
            return False
    else:  # side == "near"
        if facing_away_from_camera:
            return True
        if facing_camera:
            return False
    return None


def extract_pose_cues(
    keypoints: List[List[float]],
    side: str,
    box: List[float],
) -> Dict[str, Any]:
    """Extract compact ankle, wrist, and net-facing cues from COCO-17 keypoints."""
    if not keypoints or len(keypoints) < 17:
        return {}
    bw = max(1.0, float(box[2]) - float(box[0]))
    cues: Dict[str, Any] = {}

    facing = infer_facing_net(keypoints, side, bw)
    if facing is not None:
        cues["facing_net"] = facing

    elbows = [
        [round(float(keypoints[i][0]), 1), round(float(keypoints[i][1]), 1)]
        for i in (7, 8)
        if float(keypoints[i][2]) >= 0.35
    ]
    if elbows:
        cues["elbows_px"] = elbows

    wrists = [
        [round(float(keypoints[i][0]), 1), round(float(keypoints[i][1]), 1)]
        for i in (9, 10)
        if float(keypoints[i][2]) >= 0.35
    ]
    if wrists:
        cues["wrists_px"] = wrists

    arms = [
        [
            [round(float(keypoints[ei][0]), 1), round(float(keypoints[ei][1]), 1)],
            [round(float(keypoints[wi][0]), 1), round(float(keypoints[wi][1]), 1)],
        ]
        for ei, wi in ((7, 9), (8, 10))
        if float(keypoints[ei][2]) >= 0.35 and float(keypoints[wi][2]) >= 0.35
    ]
    if arms:
        cues["arms_px"] = arms

    knees = [
        [round(float(keypoints[i][0]), 1), round(float(keypoints[i][1]), 1)]
        for i in (13, 14)
        if float(keypoints[i][2]) >= 0.35
    ]
    if knees:
        cues["knees_px"] = knees

    ankles = [
        [round(float(keypoints[i][0]), 1), round(float(keypoints[i][1]), 1)]
        for i in (15, 16)
        if float(keypoints[i][2]) >= 0.35
    ]
    if ankles:
        cues["ankles_px"] = ankles

    return cues


class PlayerPoseEnricher:
    """Strided YOLOv26-pose runner that attaches pose cues to tracked players."""

    def __init__(
        self,
        weights_path: str = DEFAULT_POSE_WEIGHTS,
        stride: int = 3,
        imgsz: int = 512,
        conf: float = 0.25,
        device: Optional[str] = None,
    ):
        self.weights_path = weights_path
        self.stride = max(1, int(stride))
        self.imgsz = int(imgsz)
        self.conf = float(conf)
        self.device = device
        self._half = False
        self._model = None
        self._load_failed = False
        self._last_cues: Dict[int, Tuple[int, Dict[str, Any]]] = {}

    def reset(self) -> None:
        self._last_cues.clear()

    @property
    def available(self) -> bool:
        return not self._load_failed and os.path.isfile(self.weights_path)

    def _ensure_loaded(self) -> bool:
        if self._model is not None:
            return True
        if not self.available:
            return False
        try:
            from pbbase.models.detector import load_yolo_model, use_cuda_half
            self._half = use_cuda_half(self.device)
            self._model = load_yolo_model(self.weights_path, device=self.device, half=self._half)
            return True
        except Exception:
            self._load_failed = True
            return False

    def enrich(
        self,
        frame: Optional[np.ndarray],
        players: List[Dict[str, Any]],
        frame_idx: int,
    ) -> None:
        """Attach facing_net / wrists_px / ankles_px to active players in-place."""
        if not players or frame is None or frame.size == 0:
            return

        if frame_idx % self.stride == 0 and self._ensure_loaded():
            try:
                kwargs: Dict[str, Any] = {
                    "imgsz": self.imgsz,
                    "conf": self.conf,
                    "verbose": False,
                }
                if self.device:
                    kwargs["device"] = self.device
                if self._half:
                    kwargs["half"] = True
                res = self._model.predict(frame, **kwargs)[0]
                pose_dets: List[Tuple[List[float], List[List[float]]]] = []
                if res.boxes is not None and res.keypoints is not None and res.keypoints.conf is not None:
                    boxes = res.boxes.xyxy.cpu().tolist()
                    kxy = res.keypoints.xy.cpu().tolist()
                    kcf = res.keypoints.conf.cpu().tolist()
                    for box, xy, cf in zip(boxes, kxy, kcf):
                        kps = [[float(x), float(y), float(c)] for (x, y), c in zip(xy, cf)]
                        pose_dets.append((box, kps))

                for player in players:
                    if player.get("is_coasting") or not player.get("box"):
                        continue
                    best_iou = 0.25
                    best_kps = None
                    for pbox, kps in pose_dets:
                        iou = _box_iou(player["box"], pbox)
                        if iou > best_iou:
                            best_iou = iou
                            best_kps = kps
                    if best_kps is not None:
                        cues = extract_pose_cues(best_kps, player.get("side", ""), player["box"])
                        if cues:
                            self._last_cues[int(player["id"])] = (frame_idx, cues)
            except Exception:
                pass

        # Apply freshly computed or recent (<= 2*stride frames) cached pose cues
        max_age = self.stride * 2
        for player in players:
            if player.get("is_coasting"):
                continue
            pid = int(player.get("id", -1))
            cached = self._last_cues.get(pid)
            if cached is not None and 0 <= frame_idx - cached[0] <= max_age:
                player["pose_frame_idx"] = cached[0]
                for key, value in cached[1].items():
                    player[key] = value

    def enrich_player_crop(
        self,
        frame: Optional[np.ndarray],
        player: Dict[str, Any],
        frame_idx: int,
        *,
        pad_frac: float = 0.45,
        min_crop_px: int = 192,
    ) -> Dict[str, Any]:
        """Run zoomed pose inference on a single small/distant player crop without mutating `player`.

        Returns freshly extracted pose cues mapped back into full-frame pixel coordinates,
        or `{}` if the pose model is unavailable or detects no matching person.
        """
        if frame is None or frame.size == 0 or not player.get("box") or not self._ensure_loaded():
            return {}
        box = player["box"]
        if len(box) < 4:
            return {}
        h_img, w_img = frame.shape[:2]
        x1, y1, x2, y2 = (float(v) for v in box[:4])
        bw, bh = max(10.0, x2 - x1), max(10.0, y2 - y1)
        px = max(16.0, pad_frac * max(bw, bh))
        py = max(16.0, pad_frac * bh)
        cx0 = max(0, int(round(x1 - px)))
        cy0 = max(0, int(round(y1 - py)))
        cx1 = min(w_img, int(round(x2 + px)))
        cy1 = min(h_img, int(round(y2 + py)))
        crop = frame[cy0:cy1, cx0:cx1]
        if crop.size == 0:
            return {}
        ch, cw = crop.shape[:2]
        scale = max(1.0, min(3.0, min_crop_px / max(1.0, float(min(cw, ch)))))
        if scale > 1.05:
            import cv2
            inp = cv2.resize(crop, (int(round(cw * scale)), int(round(ch * scale))), interpolation=cv2.INTER_CUBIC)
        else:
            scale = 1.0
            inp = crop
        try:
            kwargs: Dict[str, Any] = {"imgsz": max(256, min(self.imgsz, 384)), "conf": self.conf, "verbose": False}
            if self.device:
                kwargs["device"] = self.device
            if self._half:
                kwargs["half"] = True
            res = self._model.predict(inp, **kwargs)[0]
            if res.boxes is None or res.keypoints is None or res.keypoints.conf is None:
                return {}
            target_local = [(x1 - cx0) * scale, (y1 - cy0) * scale, (x2 - cx0) * scale, (y2 - cy0) * scale]
            best_iou = runner_up = 0.0
            best_kps = None
            for pbox, xy, cf in zip(
                res.boxes.xyxy.cpu().tolist(),
                res.keypoints.xy.cpu().tolist(),
                res.keypoints.conf.cpu().tolist(),
            ):
                iou = _box_iou(target_local, pbox)
                if iou <= best_iou:
                    runner_up = max(runner_up, iou)
                else:
                    runner_up, best_iou = best_iou, iou
                    best_kps = [
                        [cx0 + float(x) / scale, cy0 + float(y) / scale, float(c)]
                        for (x, y), c in zip(xy, cf)
                    ]
            # Overlapping people must not clear each other's paddle risk.
            if best_kps is None or best_iou <= .20 or best_iou - runner_up < .10:
                return {}
            cues = extract_pose_cues(best_kps, player.get("side", ""), box)
            if cues:
                cues["pose_frame_idx"] = int(frame_idx)
            return cues
        except Exception:
            return {}
