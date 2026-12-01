"""
lift3d.py - 2D-to-3D Keypoint Lifter Interface and MotionBERT Implementation.
Gracefully falls back to 2D-only metrics when model weights are not found.
"""
from abc import ABC, abstractmethod
import os
from typing import Optional
import numpy as np


class Lifter(ABC):
    """Abstract Base Class for 2D to 3D keypoint sequence lifting models."""

    @abstractmethod
    def lift(
        self,
        keypoints2d: np.ndarray,
        scores: np.ndarray,
        fps: float = 30.0,
    ) -> Optional[np.ndarray]:
        """
        Lifts 2D keypoint sequence to 3D.
        Args:
            keypoints2d: np.ndarray of shape (T, 17, 2)
            scores: np.ndarray of shape (T, 17)
            fps: video frames per second
        Returns:
            np.ndarray of shape (T, 17, 3) representing (x, y, z) 3D joints,
            or None if lifting is unavailable or weights are missing.
        """
        pass

    @property
    @abstractmethod
    def is_available(self) -> bool:
        """Returns True if the lifting model and weights are ready for inference."""
        pass

    @property
    @abstractmethod
    def status_message(self) -> str:
        """Returns diagnostic message explaining readiness or fallback reason."""
        pass


class MotionBERTLifter(Lifter):
    """
    MotionBERT 2D-to-3D keypoint lifting implementation.
    If the checkpoint is missing, it cleanly disables itself and falls back to 2D-only metrics.
    """
    def __init__(
        self,
        weights_path: str = "weights/motionbert.pt",
        device: str = "cpu",
        enabled: bool = True,
    ):
        self.weights_path = weights_path
        self.device = device
        self.enabled = enabled
        self._is_available = False
        self._status_message = ""
        self._model = None

        if not self.enabled:
            self._status_message = "MotionBERT 3D lifter disabled in config."
            return

        resolved_path = None
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        candidates = [
            weights_path,
            os.path.join(repo_root, weights_path) if not os.path.isabs(weights_path) else None,
            os.path.join(repo_root, "weights", "motionbert.pt"),
            os.path.join(repo_root, "weights", "MB_ft_h36m_global_lite.bin"),
        ]
        for cand in candidates:
            if cand and os.path.exists(cand):
                resolved_path = cand
                break

        if not resolved_path:
            self._status_message = (
                f"MotionBERT weights not found at '{weights_path}'. "
                "Falling back to 2D-only metrics."
            )
            self._is_available = False
            return

        try:
            import torch
            checkpoint = torch.load(resolved_path, map_location=device)
            self._weights_data = checkpoint
            # Inference architecture is not wired yet; stay in honest 2D fallback until lift() produces 3D joints.
            self._is_available = False
            self._status_message = (
                f"MotionBERT checkpoint found at {resolved_path}, but 3D inference model is not wired yet; "
                "using 2D-only metrics."
            )
        except Exception as e:
            self._is_available = False
            self._status_message = f"Failed to initialize MotionBERT ({e}); falling back to 2D-only metrics."

    @property
    def is_available(self) -> bool:
        return self._is_available

    @property
    def status_message(self) -> str:
        return self._status_message

    def lift(
        self,
        keypoints2d: np.ndarray,
        scores: np.ndarray,
        fps: float = 30.0,
    ) -> Optional[np.ndarray]:
        """
        Lifts (T, 17, 2) 2D pose to (T, 17, 3) 3D joints.
        Returns None when weights are missing.
        """
        if not self._is_available:
            return None
        return None
