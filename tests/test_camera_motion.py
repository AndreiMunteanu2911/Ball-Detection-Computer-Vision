import cv2
import numpy as np
import pytest

from ball_tracker.camera_motion import CameraMotionEstimator
from ball_tracker.models import BoundingBox, Point2D, TrackedState, TrackingStatus


def test_camera_motion_estimator_tracks_global_frame_translation():
    first = _textured_frame()
    second = _translate(first, dx=4, dy=-3)
    estimator = CameraMotionEstimator()

    first_offset = estimator.update(first)
    second_offset = estimator.update(second)

    assert first_offset.offset_px.x == 0.0
    assert first_offset.offset_px.y == 0.0
    assert second_offset.offset_px.x == pytest.approx(4, abs=1)
    assert second_offset.offset_px.y == pytest.approx(-3, abs=1)


def test_camera_motion_estimator_stabilizes_points_under_affine_camera_motion():
    first = _textured_frame()
    center = (first.shape[1] / 2.0, first.shape[0] / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle=4.0, scale=1.0)
    matrix[:, 2] += (3.0, -2.0)
    second = cv2.warpAffine(first, matrix, (first.shape[1], first.shape[0]))
    estimator = CameraMotionEstimator()

    estimator.update(first)
    estimate = estimator.update(second)
    stabilized_point = _transform_point(Point2D(80, 55), estimate.image_to_reference_transform)
    expected = _transform_point(Point2D(80, 55), tuple(cv2.invertAffineTransform(matrix).ravel()))

    assert stabilized_point.x == pytest.approx(expected.x, abs=2)
    assert stabilized_point.y == pytest.approx(expected.y, abs=2)


def test_tracked_state_exposes_camera_stabilized_center():
    state = TrackedState(
        frame_index=1,
        timestamp_s=0.1,
        center=Point2D(44, 22),
        bbox=BoundingBox(39, 17, 10, 10),
        radius_px=5,
        confidence=0.8,
        status=TrackingStatus.DETECTED,
        image_to_reference_transform=(1.0, 0.0, -4.0, 0.0, 1.0, 3.0),
    )

    assert state.stabilized_center.x == 40
    assert state.stabilized_center.y == 25


def _textured_frame() -> np.ndarray:
    frame = np.zeros((90, 120, 3), dtype=np.uint8)
    cv2.rectangle(frame, (10, 15), (30, 35), (180, 180, 180), thickness=-1)
    cv2.circle(frame, (80, 55), 12, (220, 220, 220), thickness=-1)
    cv2.line(frame, (15, 75), (105, 20), (120, 120, 120), thickness=2)
    return frame


def _translate(frame: np.ndarray, *, dx: float, dy: float) -> np.ndarray:
    matrix = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(frame, matrix, (frame.shape[1], frame.shape[0]))


def _transform_point(
    point: Point2D,
    transform: tuple[float, float, float, float, float, float],
) -> Point2D:
    a, b, c, d, e, f = transform
    return Point2D(
        x=a * point.x + b * point.y + c,
        y=d * point.x + e * point.y + f,
    )
