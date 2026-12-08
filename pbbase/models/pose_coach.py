"""Per-frame multi-person pose inference for the live coach."""
import os
import threading

import cv2
import numpy as np

POSE_WEIGHTS = os.path.join(os.path.dirname(__file__), '..', '..', 'weights', 'yolo26n-pose.pt')
_model = None
_lock = threading.Lock()


def infer_pose(jpeg: bytes, *, live: bool = False):
    """Return COCO keypoints in image pixels for every detected person."""
    global _model
    image = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.shape[0] > 2160 or image.shape[1] > 3840:
        raise ValueError('Invalid or oversized image')
    with _lock:
        if _model is None:
            if not os.path.isfile(POSE_WEIGHTS):
                raise FileNotFoundError('Pose model missing: weights/yolo26n-pose.pt')
            from ultralytics import YOLO
            _model = YOLO(POSE_WEIGHTS)
        result = _model.predict(image, imgsz=512 if live else 960, conf=0.3, verbose=False)[0]
        people = []
        if result.keypoints is not None and result.keypoints.conf is not None:
            for xy, conf in zip(result.keypoints.xy.cpu().tolist(), result.keypoints.conf.cpu().tolist()):
                people.append([[round(x, 1), round(y, 1), round(c, 3)] for (x, y), c in zip(xy, conf)])
    return {'width': image.shape[1], 'height': image.shape[0], 'people': people}
