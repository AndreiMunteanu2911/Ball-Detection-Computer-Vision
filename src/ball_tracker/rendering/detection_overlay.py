"""Detection overlay rendering."""

from __future__ import annotations

import cv2
import numpy as np

from ball_tracker.models import DetectionCandidate, TrackedState, TrackingStatus


_STATUS_COLORS = {
    TrackingStatus.DETECTED: (0, 220, 0),
    TrackingStatus.PREDICTED: (0, 200, 255),
    TrackingStatus.LOST: (0, 0, 255),
}


def draw_detection_overlay(frame: np.ndarray, state: TrackedState | None) -> np.ndarray:
    """Draw current ball state on a frame and return a new frame."""

    rendered = frame.copy()
    if state is None:
        _draw_label(rendered, "no track", (12, 26), (180, 180, 180))
        return rendered

    color = _STATUS_COLORS[state.status]
    bbox = state.bbox
    x0 = int(round(bbox.x))
    y0 = int(round(bbox.y))
    x1 = int(round(bbox.x + bbox.width))
    y1 = int(round(bbox.y + bbox.height))
    center = (int(round(state.center.x)), int(round(state.center.y)))
    radius = max(2, int(round(state.resolved_radius_px)))

    line_style = cv2.LINE_AA
    thickness = 2 if state.status == TrackingStatus.DETECTED else 1
    cv2.rectangle(rendered, (x0, y0), (x1, y1), color, thickness, line_style)
    cv2.circle(rendered, center, radius, color, thickness, line_style)
    cv2.circle(rendered, center, 3, color, -1, line_style)

    if state.status == TrackingStatus.PREDICTED:
        cv2.line(rendered, (x0, y0), (x1, y1), color, 1, line_style)
        cv2.line(rendered, (x1, y0), (x0, y1), color, 1, line_style)
    elif state.status == TrackingStatus.LOST:
        cv2.line(rendered, (x0, y0), (x1, y1), color, 2, line_style)
        cv2.line(rendered, (x1, y0), (x0, y1), color, 2, line_style)

    label = f"{state.status.value} {state.confidence:.2f}"
    _draw_label(rendered, label, (max(0, x0), max(18, y0 - 8)), color)
    return rendered


def draw_candidate_debug_overlay(
    frame: np.ndarray,
    candidates: list[DetectionCandidate],
    *,
    max_candidates: int = 12,
) -> np.ndarray:
    """Draw detector candidates and scores before tracker association."""

    rendered = frame.copy()
    if not candidates:
        _draw_label(rendered, "no candidates", (12, 26), (180, 180, 180))
        return rendered

    for rank, candidate in enumerate(candidates[:max_candidates], start=1):
        bbox = candidate.bbox
        x0 = int(round(bbox.x))
        y0 = int(round(bbox.y))
        x1 = int(round(bbox.x + bbox.width))
        y1 = int(round(bbox.y + bbox.height))
        center = (
            int(round(candidate.resolved_center.x)),
            int(round(candidate.resolved_center.y)),
        )
        radius = max(2, int(round(candidate.resolved_radius_px)))
        color = _candidate_color(candidate.source)
        thickness = 2 if rank == 1 else 1
        cv2.rectangle(rendered, (x0, y0), (x1, y1), color, thickness, cv2.LINE_AA)
        cv2.circle(rendered, center, radius, color, thickness, cv2.LINE_AA)
        cv2.circle(rendered, center, 2, color, -1, cv2.LINE_AA)
        label = f"{rank} {candidate.source} {candidate.confidence:.2f}"
        _draw_label(rendered, label, (max(0, x0), max(18, y0 - 6)), color)

    return rendered


def _candidate_color(source: str) -> tuple[int, int, int]:
    colors = {
        "color_saliency": (0, 128, 255),
        "circle_blob": (255, 180, 0),
        "motion": (0, 220, 0),
    }
    return colors.get(source, (220, 220, 220))


def _draw_label(
    frame: np.ndarray,
    text: str,
    origin: tuple[int, int],
    color: tuple[int, int, int],
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.55
    thickness = 1
    (width, height), baseline = cv2.getTextSize(text, font, scale, thickness)
    x, y = origin
    y = max(height + baseline + 4, y)
    cv2.rectangle(
        frame,
        (x, y - height - baseline - 5),
        (x + width + 8, y + baseline + 3),
        (0, 0, 0),
        thickness=-1,
    )
    cv2.putText(frame, text, (x + 4, y), font, scale, color, thickness, cv2.LINE_AA)
