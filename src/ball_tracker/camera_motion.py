"""Frame-to-frame camera motion estimation."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ball_tracker.models import Point2D


@dataclass(frozen=True)
class CameraMotionConfig:
    """Controls global translation estimation."""

    enabled: bool = True
    max_shift_px: float = 80.0
    min_response: float = 0.08
    blur_kernel_size: int = 5


class CameraMotionEstimator:
    """Estimate accumulated camera translation using whole-frame phase correlation."""

    def __init__(self, config: CameraMotionConfig | None = None) -> None:
        self.config = config or CameraMotionConfig()
        self._previous_gray: np.ndarray | None = None
        self._offset = Point2D(0.0, 0.0)

    @property
    def offset(self) -> Point2D:
        """Return accumulated image displacement relative to the first frame."""

        return self._offset

    def update(self, frame: np.ndarray) -> Point2D:
        """Update the estimate for a frame and return accumulated camera offset."""

        if not self.config.enabled:
            return Point2D(0.0, 0.0)

        current_gray = _preprocess(frame, self.config.blur_kernel_size)
        if self._previous_gray is None:
            self._previous_gray = current_gray
            return self._offset

        shift, response = cv2.phaseCorrelate(self._previous_gray, current_gray)
        self._previous_gray = current_gray
        dx, dy = float(shift[0]), float(shift[1])
        if response < self.config.min_response:
            return self._offset
        if abs(dx) > self.config.max_shift_px or abs(dy) > self.config.max_shift_px:
            return self._offset

        self._offset = Point2D(self._offset.x + dx, self._offset.y + dy)
        return self._offset

    def reset(self) -> None:
        """Clear frame history and accumulated offset."""

        self._previous_gray = None
        self._offset = Point2D(0.0, 0.0)


def _preprocess(frame: np.ndarray, blur_kernel_size: int) -> np.ndarray:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if blur_kernel_size > 1:
        kernel_size = blur_kernel_size if blur_kernel_size % 2 == 1 else blur_kernel_size + 1
        gray = cv2.GaussianBlur(gray, (kernel_size, kernel_size), 0)
    return gray.astype(np.float32)
