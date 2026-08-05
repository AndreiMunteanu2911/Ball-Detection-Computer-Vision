"""Generic motion-based ball candidate detector."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ball_tracker.models import (
    BoundingBox,
    DetectionCandidate,
    Point2D,
    combine_confidences,
)
from ball_tracker.video_io import VideoFrame


@dataclass(frozen=True)
class MotionDetectorConfig:
    """Configuration for generic motion candidate extraction."""

    threshold: int = 25
    min_area_px: float = 20.0
    max_area_ratio: float = 0.2
    blur_kernel_size: int = 5
    morph_kernel_size: int = 3
    min_confidence: float = 0.15


class MotionDetector:
    """Detect compact moving objects using frame differencing and shape scoring."""

    source = "motion"

    def __init__(self, config: MotionDetectorConfig | None = None) -> None:
        self.config = config or MotionDetectorConfig()
        self._previous_gray: np.ndarray | None = None

    def detect(self, frame: VideoFrame) -> list[DetectionCandidate]:
        """Return candidates for a frame using the previous frame as context."""

        current_gray = _preprocess_frame(frame.image, self.config.blur_kernel_size)
        if self._previous_gray is None:
            self._previous_gray = current_gray
            return []

        previous_gray = self._previous_gray
        self._previous_gray = current_gray
        return self._detect_from_gray_pair(
            previous_gray,
            current_gray,
            frame_index=frame.index,
            timestamp_s=frame.time_s,
            frame_shape=frame.image.shape,
        )

    def reset(self) -> None:
        """Forget previous-frame state."""

        self._previous_gray = None

    def detect_between(
        self,
        previous_frame: np.ndarray,
        current_frame: np.ndarray,
        *,
        frame_index: int,
        timestamp_s: float,
    ) -> list[DetectionCandidate]:
        """Return candidates from an explicit previous/current frame pair."""

        previous_gray = _preprocess_frame(previous_frame, self.config.blur_kernel_size)
        current_gray = _preprocess_frame(current_frame, self.config.blur_kernel_size)
        return self._detect_from_gray_pair(
            previous_gray,
            current_gray,
            frame_index=frame_index,
            timestamp_s=timestamp_s,
            frame_shape=current_frame.shape,
        )

    def _detect_from_gray_pair(
        self,
        previous_gray: np.ndarray,
        current_gray: np.ndarray,
        *,
        frame_index: int,
        timestamp_s: float,
        frame_shape: tuple[int, ...],
    ) -> list[DetectionCandidate]:
        motion_mask = self._motion_mask(previous_gray, current_gray)
        contours, _hierarchy = cv2.findContours(
            motion_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        frame_area = float(frame_shape[0] * frame_shape[1])
        candidates = [
            self._candidate_from_contour(
                contour,
                motion_mask=motion_mask,
                frame_area=frame_area,
                frame_index=frame_index,
                timestamp_s=timestamp_s,
            )
            for contour in contours
        ]

        return sorted(
            (candidate for candidate in candidates if candidate is not None),
            key=lambda candidate: candidate.confidence,
            reverse=True,
        )

    def _motion_mask(self, previous_gray: np.ndarray, current_gray: np.ndarray) -> np.ndarray:
        diff = cv2.absdiff(previous_gray, current_gray)
        _, thresholded = cv2.threshold(
            diff,
            self.config.threshold,
            255,
            cv2.THRESH_BINARY,
        )

        kernel_size = self.config.morph_kernel_size
        if kernel_size > 1:
            kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
            thresholded = cv2.morphologyEx(thresholded, cv2.MORPH_OPEN, kernel)
            thresholded = cv2.morphologyEx(thresholded, cv2.MORPH_CLOSE, kernel)

        return thresholded

    def _candidate_from_contour(
        self,
        contour: np.ndarray,
        *,
        motion_mask: np.ndarray,
        frame_area: float,
        frame_index: int,
        timestamp_s: float,
    ) -> DetectionCandidate | None:
        area = float(cv2.contourArea(contour))
        if area < self.config.min_area_px:
            return None
        if area > frame_area * self.config.max_area_ratio:
            return None

        x, y, width, height = cv2.boundingRect(contour)
        if width <= 0 or height <= 0:
            return None

        bbox = BoundingBox(float(x), float(y), float(width), float(height))
        center, radius = cv2.minEnclosingCircle(contour)
        aspect_score = _aspect_ratio_score(width / height)
        circularity = _circularity_score(contour)
        fill_score = _fill_score(area=area, radius=float(radius))
        area_score = _area_score(area=area, frame_area=frame_area)
        motion_score = _motion_density_score(motion_mask, x, y, width, height)
        confidence = combine_confidences(
            aspect_score,
            circularity,
            fill_score,
            area_score,
            motion_score,
        )

        if confidence < self.config.min_confidence:
            return None

        mask = np.zeros_like(motion_mask)
        cv2.drawContours(mask, [contour], contourIdx=-1, color=255, thickness=-1)

        return DetectionCandidate(
            frame_index=frame_index,
            timestamp_s=timestamp_s,
            bbox=bbox,
            center=Point2D(float(center[0]), float(center[1])),
            radius_px=float(radius),
            confidence=confidence,
            source=self.source,
            mask=mask,
            attributes={
                "area_px": area,
                "aspect_score": aspect_score,
                "circularity_score": circularity,
                "fill_score": fill_score,
                "area_score": area_score,
                "motion_score": motion_score,
            },
        )


def _preprocess_frame(frame: np.ndarray, blur_kernel_size: int) -> np.ndarray:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if blur_kernel_size > 1:
        kernel_size = blur_kernel_size if blur_kernel_size % 2 == 1 else blur_kernel_size + 1
        gray = cv2.GaussianBlur(gray, (kernel_size, kernel_size), 0)
    return gray


def _aspect_ratio_score(aspect_ratio: float) -> float:
    compact_ratio = min(aspect_ratio, 1.0 / aspect_ratio)
    return _clamp01(compact_ratio)


def _circularity_score(contour: np.ndarray) -> float:
    area = float(cv2.contourArea(contour))
    perimeter = float(cv2.arcLength(contour, closed=True))
    if perimeter <= 0:
        return 0.0
    return _clamp01(4.0 * np.pi * area / (perimeter * perimeter))


def _fill_score(*, area: float, radius: float) -> float:
    enclosing_area = float(np.pi * radius * radius)
    if enclosing_area <= 0:
        return 0.0
    return _clamp01(area / enclosing_area)


def _area_score(*, area: float, frame_area: float) -> float:
    if frame_area <= 0:
        return 0.0

    area_ratio = area / frame_area
    if area_ratio <= 0:
        return 0.0

    # Small moving balls are expected, but tiny specks should not dominate.
    preferred_ratio = 0.01
    return _clamp01(min(area_ratio / preferred_ratio, preferred_ratio / area_ratio))


def _motion_density_score(
    motion_mask: np.ndarray,
    x: int,
    y: int,
    width: int,
    height: int,
) -> float:
    roi = motion_mask[y : y + height, x : x + width]
    if roi.size == 0:
        return 0.0
    return _clamp01(float(np.count_nonzero(roi)) / float(roi.size))


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))

