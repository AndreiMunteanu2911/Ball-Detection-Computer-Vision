"""Frame-to-frame camera motion estimation."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ball_tracker.models import Point2D


@dataclass(frozen=True)
class CameraMotionConfig:
    """Controls global image-motion estimation."""

    enabled: bool = True
    max_shift_px: float = 80.0
    min_response: float = 0.08
    blur_kernel_size: int = 5
    max_corners: int = 400
    quality_level: float = 0.01
    min_distance_px: float = 8.0
    min_tracked_points: int = 12
    min_inlier_ratio: float = 0.45


@dataclass(frozen=True)
class CameraMotionEstimate:
    """Accumulated transform from current image coordinates to reference coordinates."""

    offset_px: Point2D
    image_to_reference_transform: tuple[float, float, float, float, float, float]


class CameraMotionEstimator:
    """Estimate accumulated camera motion relative to the first frame."""

    def __init__(self, config: CameraMotionConfig | None = None) -> None:
        self.config = config or CameraMotionConfig()
        self._previous_gray: np.ndarray | None = None
        self._image_to_reference = np.eye(3, dtype=np.float64)

    def estimate(self) -> CameraMotionEstimate:
        """Return the current accumulated camera-motion estimate."""

        transform = self._image_to_reference[:2, :]
        return CameraMotionEstimate(
            offset_px=Point2D(float(-transform[0, 2]), float(-transform[1, 2])),
            image_to_reference_transform=_matrix_to_tuple(transform),
        )

    @property
    def offset(self) -> Point2D:
        """Return approximate accumulated translation relative to the first frame."""

        return self.estimate().offset_px

    def update(self, frame: np.ndarray) -> CameraMotionEstimate:
        """Update the estimate for a frame and return accumulated camera motion."""

        if not self.config.enabled:
            return CameraMotionEstimate(
                offset_px=Point2D(0.0, 0.0),
                image_to_reference_transform=_identity_transform(),
            )

        current_gray = _preprocess(frame, self.config.blur_kernel_size)
        if self._previous_gray is None:
            self._previous_gray = current_gray
            return self.estimate()

        previous_to_current = self._estimate_previous_to_current(
            self._previous_gray,
            current_gray,
        )
        if previous_to_current is None:
            previous_to_current = self._phase_correlation_transform(
                self._previous_gray,
                current_gray,
            )
        self._previous_gray = current_gray

        if previous_to_current is None:
            return self.estimate()

        current_to_previous = cv2.invertAffineTransform(previous_to_current)
        self._image_to_reference = self._image_to_reference @ _affine_to_homogeneous(
            current_to_previous
        )
        return self.estimate()

    def reset(self) -> None:
        """Clear frame history and accumulated offset."""

        self._previous_gray = None
        self._image_to_reference = np.eye(3, dtype=np.float64)

    def _estimate_previous_to_current(
        self,
        previous_gray: np.ndarray,
        current_gray: np.ndarray,
    ) -> np.ndarray | None:
        previous_points = cv2.goodFeaturesToTrack(
            previous_gray,
            maxCorners=self.config.max_corners,
            qualityLevel=self.config.quality_level,
            minDistance=self.config.min_distance_px,
        )
        if previous_points is None or len(previous_points) < self.config.min_tracked_points:
            return None

        current_points, status, _error = cv2.calcOpticalFlowPyrLK(
            previous_gray,
            current_gray,
            previous_points,
            None,
        )
        if current_points is None or status is None:
            return None

        tracked = status.reshape(-1) == 1
        previous_good = previous_points.reshape(-1, 2)[tracked]
        current_good = current_points.reshape(-1, 2)[tracked]
        if len(previous_good) < self.config.min_tracked_points:
            return None

        transform, inliers = cv2.estimateAffinePartial2D(
            previous_good,
            current_good,
            method=cv2.RANSAC,
            ransacReprojThreshold=3.0,
            maxIters=2000,
            confidence=0.99,
        )
        if transform is None or inliers is None:
            return None

        inlier_ratio = float(np.count_nonzero(inliers)) / float(len(inliers))
        if inlier_ratio < self.config.min_inlier_ratio:
            return None
        if abs(float(transform[0, 2])) > self.config.max_shift_px:
            return None
        if abs(float(transform[1, 2])) > self.config.max_shift_px:
            return None

        return transform.astype(np.float64)

    def _phase_correlation_transform(
        self,
        previous_gray: np.ndarray,
        current_gray: np.ndarray,
    ) -> np.ndarray | None:
        shift, response = cv2.phaseCorrelate(
            previous_gray.astype(np.float32),
            current_gray.astype(np.float32),
        )
        dx, dy = float(shift[0]), float(shift[1])
        if response < self.config.min_response:
            return None
        if abs(dx) > self.config.max_shift_px or abs(dy) > self.config.max_shift_px:
            return None
        return np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float64)


def _preprocess(frame: np.ndarray, blur_kernel_size: int) -> np.ndarray:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if blur_kernel_size > 1:
        kernel_size = blur_kernel_size if blur_kernel_size % 2 == 1 else blur_kernel_size + 1
        gray = cv2.GaussianBlur(gray, (kernel_size, kernel_size), 0)
    return gray


def _affine_to_homogeneous(transform: np.ndarray) -> np.ndarray:
    homogeneous = np.eye(3, dtype=np.float64)
    homogeneous[:2, :] = transform
    return homogeneous


def _matrix_to_tuple(transform: np.ndarray) -> tuple[float, float, float, float, float, float]:
    return (
        float(transform[0, 0]),
        float(transform[0, 1]),
        float(transform[0, 2]),
        float(transform[1, 0]),
        float(transform[1, 1]),
        float(transform[1, 2]),
    )


def _identity_transform() -> tuple[float, float, float, float, float, float]:
    return (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
