"""Trajectory overlay rendering."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from ball_tracker.models import Point2D, TrackedState, TrackingStatus
from ball_tracker.rendering.detection_overlay import draw_detection_overlay


_PATH_COLORS = {
    TrackingStatus.DETECTED: (255, 255, 255),
    TrackingStatus.PREDICTED: (0, 200, 255),
    TrackingStatus.LOST: (0, 0, 255),
}


@dataclass
class TrajectoryOverlay:
    """Stateful renderer that retains historical trajectory points."""

    max_points: int = 240
    points: list[tuple[Point2D, TrackingStatus]] = field(default_factory=list)

    def draw(self, frame: np.ndarray, state: TrackedState | None) -> np.ndarray:
        """Draw historical trajectory and current detection state."""

        reference_to_image_transform = _identity_transform()
        if state is not None:
            reference_to_image_transform = state.reference_to_image_transform
            if state.status != TrackingStatus.LOST:
                self.points.append((state.stabilized_center, state.status))
            if len(self.points) > self.max_points:
                self.points = self.points[-self.max_points :]

        rendered = frame.copy()
        _draw_path(rendered, self.points, transform=reference_to_image_transform)
        return draw_detection_overlay(rendered, state)


def draw_trajectory_overlay(
    frame: np.ndarray,
    states: list[TrackedState],
    *,
    current_state: TrackedState | None = None,
) -> np.ndarray:
    """Draw a complete trajectory history onto one frame."""

    rendered = frame.copy()
    state_to_draw = (
        current_state if current_state is not None else (states[-1] if states else None)
    )
    reference_to_image_transform = (
        state_to_draw.reference_to_image_transform
        if state_to_draw is not None
        else _identity_transform()
    )
    points = [
        (state.stabilized_center, state.status)
        for state in states
        if state.status != TrackingStatus.LOST
    ]
    _draw_path(rendered, points, transform=reference_to_image_transform)
    return draw_detection_overlay(rendered, state_to_draw)


def _draw_path(
    frame: np.ndarray,
    points: list[tuple[Point2D, TrackingStatus]],
    *,
    transform: tuple[float, float, float, float, float, float],
) -> None:
    if len(points) < 2:
        return

    for index in range(1, len(points)):
        previous, _previous_status = points[index - 1]
        current, status = points[index]
        previous = _transform_point(previous, transform)
        current = _transform_point(current, transform)
        color = _PATH_COLORS[status]
        thickness = 2 if status == TrackingStatus.DETECTED else 1
        cv2.line(
            frame,
            (int(round(previous.x)), int(round(previous.y))),
            (int(round(current.x)), int(round(current.y))),
            color,
            thickness,
            cv2.LINE_AA,
        )


def _transform_point(
    point: Point2D,
    transform: tuple[float, float, float, float, float, float],
) -> Point2D:
    a, b, c, d, e, f = transform
    return Point2D(
        x=a * point.x + b * point.y + c,
        y=d * point.x + e * point.y + f,
    )


def _identity_transform() -> tuple[float, float, float, float, float, float]:
    return (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
