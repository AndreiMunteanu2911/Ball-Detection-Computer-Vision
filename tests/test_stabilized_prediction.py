import pytest

from ball_tracker.models import BoundingBox, Point2D, TrackedState, TrackingStatus
from ball_tracker.tracking.stabilized_prediction import (
    StabilizedPredictionConfig,
    StabilizedPredictionProjector,
)


def test_predicted_state_uses_recent_stabilized_velocity_not_slow_raw_velocity():
    projector = StabilizedPredictionProjector(
        StabilizedPredictionConfig(velocity_smoothing=1.0)
    )

    projector.apply(_state(frame_index=0, timestamp_s=0.0, center=Point2D(100, 40)))
    projector.apply(_state(frame_index=1, timestamp_s=0.1, center=Point2D(160, 40)))
    predicted = projector.apply(
        _state(
            frame_index=2,
            timestamp_s=0.2,
            center=Point2D(170, 40),
            velocity=Point2D(100, 0),
            status=TrackingStatus.PREDICTED,
        )
    )

    assert predicted.stabilized_center.x == pytest.approx(220)
    assert predicted.velocity_px_s.x == pytest.approx(600)
    assert predicted.source == "stabilized_prediction"


def test_predicted_stabilized_center_stays_smooth_when_camera_transform_changes():
    projector = StabilizedPredictionProjector(
        StabilizedPredictionConfig(velocity_smoothing=1.0)
    )

    projector.apply(_state(frame_index=0, timestamp_s=0.0, center=Point2D(100, 40)))
    projector.apply(_state(frame_index=1, timestamp_s=0.1, center=Point2D(150, 40)))
    first_prediction = projector.apply(
        _state(
            frame_index=2,
            timestamp_s=0.2,
            center=Point2D(155, 40),
            status=TrackingStatus.PREDICTED,
            image_to_reference_transform=(1.0, 0.0, -20.0, 0.0, 1.0, 0.0),
        )
    )
    second_prediction = projector.apply(
        _state(
            frame_index=3,
            timestamp_s=0.3,
            center=Point2D(160, 40),
            status=TrackingStatus.PREDICTED,
            image_to_reference_transform=(1.0, 0.0, -80.0, 0.0, 1.0, 0.0),
        )
    )

    assert first_prediction.stabilized_center.x == pytest.approx(200)
    assert second_prediction.stabilized_center.x == pytest.approx(250)
    prediction_step_px = (
        second_prediction.stabilized_center.x - first_prediction.stabilized_center.x
    )
    assert prediction_step_px == pytest.approx(50)


def test_reacquired_detection_starts_new_velocity_window_after_prediction_gap():
    projector = StabilizedPredictionProjector(
        StabilizedPredictionConfig(velocity_smoothing=1.0)
    )

    projector.apply(_state(frame_index=0, timestamp_s=0.0, center=Point2D(100, 40)))
    projector.apply(_state(frame_index=1, timestamp_s=0.1, center=Point2D(150, 40)))
    projector.apply(
        _state(
            frame_index=2,
            timestamp_s=0.2,
            center=Point2D(200, 40),
            status=TrackingStatus.PREDICTED,
        )
    )
    projector.apply(_state(frame_index=30, timestamp_s=3.0, center=Point2D(500, 40)))
    predicted = projector.apply(
        _state(
            frame_index=31,
            timestamp_s=3.1,
            center=Point2D(505, 40),
            status=TrackingStatus.PREDICTED,
        )
    )

    assert predicted.source != "stabilized_prediction"


def _state(
    *,
    frame_index: int,
    timestamp_s: float,
    center: Point2D,
    status: TrackingStatus = TrackingStatus.DETECTED,
    velocity: Point2D | None = None,
    image_to_reference_transform: tuple[float, float, float, float, float, float] = (
        1.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
    ),
) -> TrackedState:
    return TrackedState(
        frame_index=frame_index,
        timestamp_s=timestamp_s,
        center=center,
        bbox=BoundingBox(center.x - 5, center.y - 5, 10, 10),
        radius_px=5,
        confidence=0.8,
        status=status,
        velocity_px_s=velocity or Point2D(0.0, 0.0),
        image_to_reference_transform=image_to_reference_transform,
    )
