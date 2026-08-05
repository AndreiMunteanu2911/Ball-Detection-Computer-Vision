"""Segmentation refinement interfaces."""

from __future__ import annotations

from dataclasses import replace
from importlib.util import find_spec
from typing import Protocol

import cv2
import numpy as np

from ball_tracker.models import BoundingBox, DetectionCandidate, ModelError, Point2D


class SegmentationRefiner(Protocol):
    """Protocol for components that refine candidate geometry with a mask."""

    @property
    def available(self) -> bool:
        """Whether the refiner can perform real segmentation."""

    def refine(self, frame: np.ndarray, candidate: DetectionCandidate) -> DetectionCandidate:
        """Return a candidate with improved mask/geometry when possible."""


class OptionalDependencyUnavailable(RuntimeError):
    """Raised when a required optional segmentation dependency is unavailable."""


class NoOpSegmentationRefiner:
    """Safe fallback used when no segmentation model is available."""

    available = False

    def refine(self, frame: np.ndarray, candidate: DetectionCandidate) -> DetectionCandidate:
        """Return the input candidate unchanged."""

        return candidate


class OptionalModelSegmentationRefiner:
    """Dependency gate for future ML segmentation backends."""

    def __init__(self, dependency_module: str, *, required: bool = False) -> None:
        self.dependency_module = dependency_module
        self._available = find_spec(dependency_module) is not None
        if required and not self._available:
            raise OptionalDependencyUnavailable(
                f"Optional segmentation dependency is not installed: {dependency_module}"
            )

    @property
    def available(self) -> bool:
        """Whether the requested model dependency exists."""

        return self._available

    def refine(self, frame: np.ndarray, candidate: DetectionCandidate) -> DetectionCandidate:
        """Return the candidate unchanged until a concrete backend is configured."""

        return candidate


def refine_candidate_from_mask(
    candidate: DetectionCandidate,
    mask: np.ndarray,
) -> DetectionCandidate:
    """Recompute candidate bbox, center, and radius from a binary mask."""

    if mask.ndim != 2:
        raise ModelError("Segmentation mask must be a single-channel array.")

    binary_mask = np.where(mask > 0, 255, 0).astype(np.uint8)
    contours, _hierarchy = cv2.findContours(
        binary_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    if not contours:
        return replace(
            candidate,
            mask=binary_mask,
            attributes={**candidate.attributes, "segmentation_status": "empty_mask"},
        )

    contour = max(contours, key=cv2.contourArea)
    x, y, width, height = cv2.boundingRect(contour)
    if width <= 0 or height <= 0:
        return candidate

    center, radius = cv2.minEnclosingCircle(contour)
    return replace(
        candidate,
        bbox=BoundingBox(float(x), float(y), float(width), float(height)),
        center=Point2D(float(center[0]), float(center[1])),
        radius_px=float(radius),
        mask=binary_mask,
        attributes={
            **candidate.attributes,
            "segmentation_status": "refined",
            "segmentation_area_px": float(cv2.contourArea(contour)),
        },
    )

