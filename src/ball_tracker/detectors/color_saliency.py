"""Color-saliency detector for small compact ball-like objects."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ball_tracker.models import BoundingBox, DetectionCandidate, Point2D, combine_confidences
from ball_tracker.video_io import VideoFrame


@dataclass(frozen=True)
class ColorSaliencyDetectorConfig:
    """Configuration for high-saturation compact-object detection."""

    min_saturation: int = 80
    min_value: int = 40
    min_area_px: float = 20.0
    max_area_ratio: float = 0.004
    preferred_area_ratio: float = 0.0008
    min_confidence: float = 0.2
    morph_kernel_size: int = 3


class ColorSaliencyDetector:
    """Detect small compact saturated objects without requiring a fixed hue."""

    source = "color_saliency"

    def __init__(self, config: ColorSaliencyDetectorConfig | None = None) -> None:
        self.config = config or ColorSaliencyDetectorConfig()

    def detect(self, frame: VideoFrame) -> list[DetectionCandidate]:
        """Return high-saturation compact candidates for one frame."""

        mask = self._saliency_mask(frame.image)
        contours, _hierarchy = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        frame_area = float(frame.image.shape[0] * frame.image.shape[1])
        candidates = [
            self._candidate_from_contour(
                contour,
                mask=mask,
                frame=frame,
                frame_area=frame_area,
            )
            for contour in contours
        ]
        return sorted(
            (candidate for candidate in candidates if candidate is not None),
            key=lambda candidate: candidate.confidence,
            reverse=True,
        )

    def _saliency_mask(self, image: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        mask = (
            (hsv[:, :, 1] >= self.config.min_saturation)
            & (hsv[:, :, 2] >= self.config.min_value)
        ).astype(np.uint8) * 255

        kernel_size = self.config.morph_kernel_size
        if kernel_size > 1:
            kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        return mask

    def _candidate_from_contour(
        self,
        contour: np.ndarray,
        *,
        mask: np.ndarray,
        frame: VideoFrame,
        frame_area: float,
    ) -> DetectionCandidate | None:
        area = float(cv2.contourArea(contour))
        if area < self.config.min_area_px:
            return None
        if area > frame_area * self.config.max_area_ratio:
            return None

        x, y, width, height = cv2.boundingRect(contour)
        if width <= 0 or height <= 0:
            return None

        center, radius = cv2.minEnclosingCircle(contour)
        aspect_score = _aspect_ratio_score(width / height)
        circularity = _circularity_score(contour)
        fill_score = _fill_score(area=area, radius=float(radius))
        area_score = _area_score(
            area=area,
            frame_area=frame_area,
            preferred_ratio=self.config.preferred_area_ratio,
        )
        saliency_score = _saliency_density_score(mask, x, y, width, height)
        confidence = combine_confidences(
            aspect_score,
            circularity,
            fill_score,
            area_score,
            saliency_score,
        )
        if confidence < self.config.min_confidence:
            return None

        candidate_mask = np.zeros_like(mask)
        cv2.drawContours(candidate_mask, [contour], contourIdx=-1, color=255, thickness=-1)
        return DetectionCandidate(
            frame_index=frame.index,
            timestamp_s=frame.time_s,
            bbox=BoundingBox(float(x), float(y), float(width), float(height)),
            center=Point2D(float(center[0]), float(center[1])),
            radius_px=float(radius),
            confidence=confidence,
            source=self.source,
            mask=candidate_mask,
            attributes={
                "area_px": area,
                "aspect_score": aspect_score,
                "circularity_score": circularity,
                "fill_score": fill_score,
                "area_score": area_score,
                "appearance_score": saliency_score,
                "saliency_score": saliency_score,
            },
        )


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


def _area_score(*, area: float, frame_area: float, preferred_ratio: float) -> float:
    if frame_area <= 0:
        return 0.0

    area_ratio = area / frame_area
    if area_ratio <= 0:
        return 0.0
    return _clamp01(min(area_ratio / preferred_ratio, preferred_ratio / area_ratio))


def _saliency_density_score(
    mask: np.ndarray,
    x: int,
    y: int,
    width: int,
    height: int,
) -> float:
    roi = mask[y : y + height, x : x + width]
    if roi.size == 0:
        return 0.0
    return _clamp01(float(np.count_nonzero(roi)) / float(roi.size))


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))
