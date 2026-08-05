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

        display_offset = Point2D(0.0, 0.0)
        if state is not None:
            display_offset = state.camera_offset_px
            if state.status != TrackingStatus.LOST:
                self.points.append((state.stabilized_center, state.status))
            if len(self.points) > self.max_points:
                self.points = self.points[-self.max_points :]

        rendered = frame.copy()
        _draw_path(rendered, self.points, display_offset=display_offset)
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
    display_offset = (
        state_to_draw.camera_offset_px if state_to_draw is not None else Point2D(0.0, 0.0)
    )
    points = [
        (state.stabilized_center, state.status)
        for state in states
        if state.status != TrackingStatus.LOST
    ]
    _draw_path(rendered, points, display_offset=display_offset)
    return draw_detection_overlay(rendered, state_to_draw)


def _draw_path(
    frame: np.ndarray,
    points: list[tuple[Point2D, TrackingStatus]],
    *,
    display_offset: Point2D,
) -> None:
    if len(points) < 2:
        return

    for index in range(1, len(points)):
        previous, _previous_status = points[index - 1]
        current, status = points[index]
        previous = Point2D(
            previous.x + display_offset.x,
            previous.y + display_offset.y,
        )
        current = Point2D(
            current.x + display_offset.x,
            current.y + display_offset.y,
        )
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
