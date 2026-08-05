"""Shared data models for detection, tracking, depth, and exports."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from math import sqrt
from typing import Any

import numpy as np


class ModelError(ValueError):
    """Raised when model values are invalid."""


class TrackingStatus(str, Enum):
    """Lifecycle state for a tracked frame."""

    DETECTED = "detected"
    PREDICTED = "predicted"
    LOST = "lost"


class MetricMethod(str, Enum):
    """Source of metric 3D coordinates."""

    NONE = "none"
    AI_METRIC_DEPTH = "ai_metric_depth"


@dataclass(frozen=True)
class Point2D:
    """Pixel-space point."""

    x: float
    y: float


@dataclass(frozen=True)
class BoundingBox:
    """Axis-aligned pixel-space bounding box."""

    x: float
    y: float
    width: float
    height: float

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ModelError("Bounding box width and height must be positive.")

    @property
    def center(self) -> Point2D:
        """Return the center point of the box."""

        return Point2D(self.x + self.width / 2.0, self.y + self.height / 2.0)

    @property
    def radius_estimate(self) -> float:
        """Estimate object radius from the mean of box dimensions."""

        return (self.width + self.height) / 4.0

    @property
    def area(self) -> float:
        """Return box area in square pixels."""

        return self.width * self.height


@dataclass(frozen=True)
class DetectionCandidate:
    """A possible ball detection emitted by one detector."""

    frame_index: int
    timestamp_s: float
    bbox: BoundingBox
    confidence: float
    source: str
    center: Point2D | None = None
    radius_px: float | None = None
    mask: np.ndarray | None = field(default=None, repr=False, compare=False)
    attributes: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_probability(self.confidence, "confidence")
        if self.frame_index < 0:
            raise ModelError("frame_index must be non-negative.")
        if self.timestamp_s < 0:
            raise ModelError("timestamp_s must be non-negative.")
        if not self.source:
            raise ModelError("source must not be empty.")
        if self.radius_px is not None and self.radius_px <= 0:
            raise ModelError("radius_px must be positive when provided.")

    @property
    def resolved_center(self) -> Point2D:
        """Return the explicit center or derive it from the bounding box."""

        return self.center if self.center is not None else self.bbox.center

    @property
    def resolved_radius_px(self) -> float:
        """Return the explicit radius or derive it from the bounding box."""

        return self.radius_px if self.radius_px is not None else self.bbox.radius_estimate


@dataclass(frozen=True)
class MetricEstimate:
    """Camera-relative estimated metric coordinates."""

    x_m: float
    y_m: float
    z_m: float
    confidence: float
    method: MetricMethod = MetricMethod.AI_METRIC_DEPTH
    validation_status: str = "unvalidated"

    def __post_init__(self) -> None:
        _validate_probability(self.confidence, "confidence")

    @property
    def distance_m(self) -> float:
        """Euclidean distance from the camera origin."""

        return sqrt(self.x_m**2 + self.y_m**2 + self.z_m**2)


@dataclass(frozen=True)
class TrackedState:
    """A single frame of ball tracking state."""

    frame_index: int
    timestamp_s: float
    center: Point2D
    bbox: BoundingBox
    confidence: float
    status: TrackingStatus
    velocity_px_s: Point2D = field(default_factory=lambda: Point2D(0.0, 0.0))
    acceleration_px_s2: Point2D = field(default_factory=lambda: Point2D(0.0, 0.0))
    radius_px: float | None = None
    metric: MetricEstimate | None = None
    source: str = "tracker"
    camera_offset_px: Point2D = field(default_factory=lambda: Point2D(0.0, 0.0))
    stabilized_center_override: Point2D | None = None
    image_to_reference_transform: tuple[float, float, float, float, float, float] = (
        1.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
    )

    def __post_init__(self) -> None:
        _validate_probability(self.confidence, "confidence")
        if self.frame_index < 0:
            raise ModelError("frame_index must be non-negative.")
        if self.timestamp_s < 0:
            raise ModelError("timestamp_s must be non-negative.")
        if self.radius_px is not None and self.radius_px <= 0:
            raise ModelError("radius_px must be positive when provided.")

    @property
    def resolved_radius_px(self) -> float:
        """Return the explicit radius or derive it from the bounding box."""

        return self.radius_px if self.radius_px is not None else self.bbox.radius_estimate

    @property
    def stabilized_center(self) -> Point2D:
        """Return the center compensated for estimated camera motion."""

        if self.stabilized_center_override is not None:
            return self.stabilized_center_override
        return _transform_point(self.center, self.image_to_reference_transform)

    @property
    def reference_to_image_transform(self) -> tuple[float, float, float, float, float, float]:
        """Return the inverse transform that maps stabilized points into this frame."""

        matrix = np.array(
            [
                self.image_to_reference_transform[:3],
                self.image_to_reference_transform[3:],
                (0.0, 0.0, 1.0),
            ],
            dtype=np.float64,
        )
        inverse = np.linalg.inv(matrix)
        return (
            float(inverse[0, 0]),
            float(inverse[0, 1]),
            float(inverse[0, 2]),
            float(inverse[1, 0]),
            float(inverse[1, 1]),
            float(inverse[1, 2]),
        )

    @property
    def translation_stabilized_center(self) -> Point2D:
        """Return the legacy translation-only stabilized center."""

        return Point2D(
            self.center.x - self.camera_offset_px.x,
            self.center.y - self.camera_offset_px.y,
        )

    @property
    def speed_px_s(self) -> float:
        """Return image-space speed magnitude."""

        return sqrt(self.velocity_px_s.x**2 + self.velocity_px_s.y**2)

    @property
    def acceleration_magnitude_px_s2(self) -> float:
        """Return image-space acceleration magnitude."""

        return sqrt(self.acceleration_px_s2.x**2 + self.acceleration_px_s2.y**2)

    @classmethod
    def from_detection(
        cls,
        candidate: DetectionCandidate,
        *,
        velocity_px_s: Point2D | None = None,
    ) -> TrackedState:
        """Create a detected track state from a detection candidate."""

        return cls(
            frame_index=candidate.frame_index,
            timestamp_s=candidate.timestamp_s,
            center=candidate.resolved_center,
            bbox=candidate.bbox,
            confidence=candidate.confidence,
            status=TrackingStatus.DETECTED,
            velocity_px_s=velocity_px_s or Point2D(0.0, 0.0),
            radius_px=candidate.resolved_radius_px,
            source=candidate.source,
        )

    def to_export_row(self) -> dict[str, Any]:
        """Convert a tracked state to the challenge table schema."""

        metric = self.metric
        return {
            "frame": self.frame_index,
            "time_s": self.timestamp_s,
            "x_px": self.center.x,
            "y_px": self.center.y,
            "stabilized_x_px": self.stabilized_center.x,
            "stabilized_y_px": self.stabilized_center.y,
            "camera_offset_x_px": self.camera_offset_px.x,
            "camera_offset_y_px": self.camera_offset_px.y,
            "velocity_x_px_s": self.velocity_px_s.x,
            "velocity_y_px_s": self.velocity_px_s.y,
            "speed_px_s": self.speed_px_s,
            "acceleration_x_px_s2": self.acceleration_px_s2.x,
            "acceleration_y_px_s2": self.acceleration_px_s2.y,
            "acceleration_px_s2": self.acceleration_magnitude_px_s2,
            "radius_px": self.resolved_radius_px,
            "bbox_x": self.bbox.x,
            "bbox_y": self.bbox.y,
            "bbox_w": self.bbox.width,
            "bbox_h": self.bbox.height,
            "tracking_status": self.status.value,
            "tracking_confidence": self.confidence,
            "estimated_x_m": metric.x_m if metric else None,
            "estimated_y_m": metric.y_m if metric else None,
            "estimated_z_m": metric.z_m if metric else None,
            "estimated_distance_m": metric.distance_m if metric else None,
            "depth_confidence": metric.confidence if metric else None,
            "metric_method": metric.method.value if metric else MetricMethod.NONE.value,
            "validation_status": metric.validation_status if metric else None,
        }


def combine_confidences(*components: float, missing_value: float = 0.0) -> float:
    """Combine confidence components with a simple bounded arithmetic mean."""

    if not 0.0 <= missing_value <= 1.0:
        raise ModelError("missing_value must be between 0.0 and 1.0.")

    normalized = [
        missing_value if component is None else _validate_probability(component, "component")
        for component in components
    ]
    if not normalized:
        return missing_value

    return sum(normalized) / len(normalized)


def _validate_probability(value: float, field_name: str) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ModelError(f"{field_name} must be a number between 0.0 and 1.0.") from exc

    if not 0.0 <= parsed <= 1.0:
        raise ModelError(f"{field_name} must be between 0.0 and 1.0.")

    return parsed


def _transform_point(
    point: Point2D,
    transform: tuple[float, float, float, float, float, float],
) -> Point2D:
    a, b, c, d, e, f = transform
    return Point2D(
        x=a * point.x + b * point.y + c,
        y=d * point.x + e * point.y + f,
    )
