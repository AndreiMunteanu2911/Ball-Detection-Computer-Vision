"""Detector interfaces."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from ball_tracker.models import DetectionCandidate
from ball_tracker.video_io import VideoFrame


class BallDetector(Protocol):
    """Protocol implemented by all ball candidate detectors."""

    def detect(self, frame: VideoFrame) -> list[DetectionCandidate]:
        """Return possible ball candidates for one frame."""


class PairwiseFrameDetector(Protocol):
    """Protocol for detectors that compare two frames."""

    def detect_between(
        self,
        previous_frame: np.ndarray,
        current_frame: np.ndarray,
        *,
        frame_index: int,
        timestamp_s: float,
    ) -> list[DetectionCandidate]:
        """Return candidates visible in the difference between two frames."""

