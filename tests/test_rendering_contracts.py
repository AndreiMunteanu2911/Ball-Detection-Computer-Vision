import numpy as np

from ball_tracker.models import (
    BoundingBox,
    DetectionCandidate,
    Point2D,
    TrackedState,
    TrackingStatus,
)
from ball_tracker.rendering import (
    TrajectoryOverlay,
    draw_candidate_debug_overlay,
    draw_detection_overlay,
    draw_trajectory_overlay,
)
from ball_tracker.rendering.trajectory_overlay import (
    TrajectoryPoint,
    _smooth_path_points,
)


def test_detection_overlay_preserves_frame_dimensions():
    frame = np.zeros((80, 100, 3), dtype=np.uint8)
    state = _state(TrackingStatus.DETECTED, center=Point2D(40, 30))

    rendered = draw_detection_overlay(frame, state)

    assert rendered.shape == frame.shape
    assert np.count_nonzero(rendered) > 0
    assert np.count_nonzero(frame) == 0


def test_trajectory_overlay_retains_previous_path_points():
    frame = np.zeros((80, 100, 3), dtype=np.uint8)
    overlay = TrajectoryOverlay()
    states = [
        _state(TrackingStatus.DETECTED, center=Point2D(10, 20), frame_index=0),
        _state(TrackingStatus.DETECTED, center=Point2D(30, 20), frame_index=1),
        _state(TrackingStatus.DETECTED, center=Point2D(50, 20), frame_index=2),
    ]

    for state in states:
        rendered = overlay.draw(frame, state)

    assert len(overlay.points) == 3
    assert _has_non_black_near(rendered, 20, 20)
    assert _has_non_black_near(rendered, 40, 20)


def test_lost_state_is_visually_distinguishable_from_detected_state():
    frame = np.zeros((80, 100, 3), dtype=np.uint8)
    detected = draw_detection_overlay(
        frame,
        _state(TrackingStatus.DETECTED, center=Point2D(40, 30)),
    )
    lost = draw_detection_overlay(
        frame,
        _state(TrackingStatus.LOST, center=Point2D(40, 30), confidence=0.0),
    )

    assert not np.array_equal(detected, lost)
    assert np.count_nonzero(lost[:, :, 2]) > np.count_nonzero(lost[:, :, 1])


def test_candidate_debug_overlay_draws_multiple_candidate_sources():
    frame = np.zeros((80, 100, 3), dtype=np.uint8)
    candidates = [
        _candidate(center=Point2D(25, 25), source="color_saliency", confidence=0.8),
        _candidate(center=Point2D(55, 35), source="motion", confidence=0.6),
    ]

    rendered = draw_candidate_debug_overlay(frame, candidates)

    assert rendered.shape == frame.shape
    assert np.count_nonzero(rendered) > 0
    assert np.count_nonzero(frame) == 0


def test_draw_trajectory_overlay_uses_complete_state_history():
    frame = np.zeros((80, 100, 3), dtype=np.uint8)
    states = [
        _state(TrackingStatus.DETECTED, center=Point2D(10, 40), frame_index=0),
        _state(TrackingStatus.PREDICTED, center=Point2D(30, 40), frame_index=1),
        _state(TrackingStatus.LOST, center=Point2D(50, 40), frame_index=2),
    ]

    rendered = draw_trajectory_overlay(frame, states)

    assert rendered.shape == frame.shape
    assert _has_non_black_near(rendered, 20, 40)
    assert _has_non_black_near(rendered, 50, 40)


def test_trajectory_overlay_breaks_path_across_lost_gap():
    frame = np.zeros((80, 120, 3), dtype=np.uint8)
    states = [
        _state(TrackingStatus.DETECTED, center=Point2D(10, 40), frame_index=0),
        _state(TrackingStatus.LOST, center=Point2D(50, 40), frame_index=1),
        _state(TrackingStatus.DETECTED, center=Point2D(90, 40), frame_index=2),
    ]

    rendered = draw_trajectory_overlay(frame, states)

    assert not _has_non_black_near(rendered, 50, 40)


def test_trajectory_smoothing_damps_single_frame_wiggle():
    points = [
        TrajectoryPoint(Point2D(10, 20), TrackingStatus.DETECTED, frame_index=0),
        TrajectoryPoint(Point2D(20, 40), TrackingStatus.DETECTED, frame_index=1),
        TrajectoryPoint(Point2D(30, 20), TrackingStatus.DETECTED, frame_index=2),
    ]

    smoothed = _smooth_path_points(points, alpha=0.5)

    assert smoothed[1].position.y < points[1].position.y
    assert smoothed[0] == points[0]
    assert smoothed[2] == points[2]


def _state(
    status: TrackingStatus,
    *,
    center: Point2D,
    frame_index: int = 1,
    confidence: float = 0.8,
) -> TrackedState:
    return TrackedState(
        frame_index=frame_index,
        timestamp_s=frame_index * 0.1,
        center=center,
        bbox=BoundingBox(center.x - 5, center.y - 5, 10, 10),
        radius_px=5,
        confidence=confidence,
        status=status,
    )


def _candidate(
    *,
    center: Point2D,
    source: str,
    confidence: float,
) -> DetectionCandidate:
    return DetectionCandidate(
        frame_index=1,
        timestamp_s=0.1,
        center=center,
        bbox=BoundingBox(center.x - 5, center.y - 5, 10, 10),
        radius_px=5,
        confidence=confidence,
        source=source,
    )


def _has_non_black_near(frame: np.ndarray, x: int, y: int, *, radius: int = 2) -> bool:
    patch = frame[y - radius : y + radius + 1, x - radius : x + radius + 1]
    return bool(np.count_nonzero(patch))
