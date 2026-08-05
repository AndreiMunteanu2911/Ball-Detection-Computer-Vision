"""Generic circle/blob detector for ball-like candidates."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ball_tracker.models import BoundingBox, DetectionCandidate, Point2D, combine_confidences
from ball_tracker.video_io import VideoFrame


@dataclass(frozen=True)
class CircleBlobDetectorConfig:
    """Configuration for round compact object candidate extraction."""

    min_radius_px: int = 3
    max_radius_ratio: float = 0.08
    min_area_px: float = 20.0
    preferred_area_ratio: float = 0.0008
    canny_low_threshold: int = 40
    canny_high_threshold: int = 120
    blur_kernel_size: int = 5
    morph_kernel_size: int = 3
    min_confidence: float = 0.18


class CircleBlobDetector:
    """Detect small circular blobs without assuming a color or pattern."""

    source = "circle_blob"

    def __init__(self, config: CircleBlobDetectorConfig | None = None) -> None:
        self.config = config or CircleBlobDetectorConfig()

    def detect(self, frame: VideoFrame) -> list[DetectionCandidate]:
        """Return compact round candidates from edges and intensity blobs."""

        gray = _preprocess_frame(frame.image, self.config.blur_kernel_size)
        edge_mask = self._edge_mask(gray)
        frame_area = float(frame.image.shape[0] * frame.image.shape[1])
        max_radius_px = max(
            self.config.min_radius_px,
            int(round(min(frame.image.shape[:2]) * self.config.max_radius_ratio)),
        )
        candidates = self._contour_candidates(
            edge_mask=edge_mask,
            frame=frame,
            frame_area=frame_area,
            max_radius_px=max_radius_px,
        )
        return sorted(candidates, key=lambda candidate: candidate.confidence, reverse=True)

    def _edge_mask(self, gray: np.ndarray) -> np.ndarray:
        edges = cv2.Canny(
            gray,
            self.config.canny_low_threshold,
            self.config.canny_high_threshold,
        )
        kernel_size = self.config.morph_kernel_size
        if kernel_size > 1:
            kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
            edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
            edges = cv2.dilate(edges, kernel, iterations=1)
        return edges

    def _contour_candidates(
        self,
        *,
        edge_mask: np.ndarray,
        frame: VideoFrame,
        frame_area: float,
        max_radius_px: int,
    ) -> list[DetectionCandidate]:
        contours, _hierarchy = cv2.findContours(
            edge_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        candidates = [
            self._candidate_from_contour(
                contour,
                frame=frame,
                frame_area=frame_area,
                max_radius_px=max_radius_px,
                mask_shape=edge_mask.shape,
            )
            for contour in contours
        ]
        return [candidate for candidate in candidates if candidate is not None]

    def _candidate_from_contour(
        self,
        contour: np.ndarray,
        *,
        frame: VideoFrame,
        frame_area: float,
        max_radius_px: int,
        mask_shape: tuple[int, int],
    ) -> DetectionCandidate | None:
        area = float(cv2.contourArea(contour))
        if area < self.config.min_area_px:
            return None

        x, y, width, height = cv2.boundingRect(contour)
        if width <= 0 or height <= 0:
            return None

        center, radius = cv2.minEnclosingCircle(contour)
        if radius < self.config.min_radius_px or radius > max_radius_px:
            return None

        aspect_score = _aspect_ratio_score(width / height)
        circularity = _circularity_score(contour)
        fill_score = _fill_score(area=area, radius=float(radius))
        area_score = _area_score(
            area=area,
            frame_area=frame_area,
            preferred_ratio=self.config.preferred_area_ratio,
        )
        confidence = combine_confidences(
            aspect_score,
            circularity,
            fill_score,
            area_score,
        )
        if confidence < self.config.min_confidence:
            return None

        mask = np.zeros(mask_shape, dtype=np.uint8)
        cv2.drawContours(mask, [contour], contourIdx=-1, color=255, thickness=-1)
        return DetectionCandidate(
            frame_index=frame.index,
            timestamp_s=frame.time_s,
            bbox=BoundingBox(float(x), float(y), float(width), float(height)),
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
                "blob_score": confidence,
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


def _area_score(*, area: float, frame_area: float, preferred_ratio: float) -> float:
    if frame_area <= 0:
        return 0.0

    area_ratio = area / frame_area
    if area_ratio <= 0:
        return 0.0
    return _clamp01(min(area_ratio / preferred_ratio, preferred_ratio / area_ratio))


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))
