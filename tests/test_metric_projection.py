import numpy as np
import pytest

from ball_tracker.depth import (
    CameraIntrinsics,
    MetricDepthEstimator,
    MetricDepthEstimatorConfig,
    MetricDepthError,
    MetricDepthUnavailableError,
    create_metric_depth_estimator,
    estimate_intrinsics_from_horizontal_fov,
    project_pixel_to_camera,
)
from ball_tracker.models import Point2D


def test_center_pixel_projects_to_near_zero_x_and_y_with_known_intrinsics():
    intrinsics = CameraIntrinsics(
        fx=500.0,
        fy=500.0,
        cx=320.0,
        cy=240.0,
        width=640,
        height=480,
        source="test",
    )

    metric = project_pixel_to_camera(
        Point2D(320.0, 240.0),
        depth_m=4.2,
        intrinsics=intrinsics,
        confidence=0.7,
    )

    assert metric.x_m == pytest.approx(0.0)
    assert metric.y_m == pytest.approx(0.0)
    assert metric.z_m == pytest.approx(4.2)
    assert metric.distance_m == pytest.approx(4.2)


def test_pixel_right_of_center_projects_to_positive_x():
    intrinsics = CameraIntrinsics(
        fx=500.0,
        fy=500.0,
        cx=320.0,
        cy=240.0,
        width=640,
        height=480,
        source="test",
    )

    metric = project_pixel_to_camera(
        Point2D(420.0, 240.0),
        depth_m=5.0,
        intrinsics=intrinsics,
        confidence=0.8,
    )

    assert metric.x_m > 0.0
    assert metric.x_m == pytest.approx(1.0)
    assert metric.y_m == pytest.approx(0.0)


def test_estimated_intrinsics_from_fov_are_centered_and_positive():
    intrinsics = estimate_intrinsics_from_horizontal_fov(
        width=1280,
        height=720,
        horizontal_fov_deg=69.0,
    )

    assert intrinsics.fx > 0.0
    assert intrinsics.fy == pytest.approx(intrinsics.fx)
    assert intrinsics.cx == pytest.approx(639.5)
    assert intrinsics.cy == pytest.approx(359.5)
    assert intrinsics.source == "estimated_from_horizontal_fov"


def test_metric_depth_estimator_wraps_backend_and_resizes_to_frame():
    frame = np.zeros((8, 10, 3), dtype=np.uint8)
    backend = _FakeMetricDepthBackend(np.full((4, 5), 3.5, dtype=np.float32))
    estimator = MetricDepthEstimator(
        backend,
        MetricDepthEstimatorConfig(confidence=0.75, resize_to_frame=True),
    )

    result = estimator.estimate(frame)

    assert result.available is True
    assert result.depth_m is not None
    assert result.depth_m.shape == (8, 10)
    assert result.depth_m[4, 5] == pytest.approx(3.5)
    assert result.confidence == 0.75
    assert result.method == "fake_metric_depth"


def test_metric_depth_estimator_rejects_invalid_backend_shape():
    frame = np.zeros((8, 10, 3), dtype=np.uint8)
    backend = _FakeMetricDepthBackend(np.zeros((8, 10, 3), dtype=np.float32))
    estimator = MetricDepthEstimator(backend)

    with pytest.raises(MetricDepthError, match="single-channel"):
        estimator.estimate(frame)


def test_required_metric_depth_without_available_backend_reports_clear_setup_message():
    with pytest.raises(MetricDepthUnavailableError, match="Metric3D|Depth Anything|ZoeDepth|torch"):
        create_metric_depth_estimator(preferred_backend="metric3d", required=True)


def test_depth_anything_backend_requires_checkpoint_path_before_loading_model():
    with pytest.raises(MetricDepthUnavailableError, match="checkpoint_path"):
        create_metric_depth_estimator(preferred_backend="depth_anything_v2", required=True)


class _FakeMetricDepthBackend:
    method = "fake_metric_depth"

    def __init__(self, depth_map: np.ndarray) -> None:
        self.depth_map = depth_map

    def predict_depth_m(self, frame: np.ndarray) -> np.ndarray:
        return self.depth_map
