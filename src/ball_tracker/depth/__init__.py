"""Depth estimation components."""

from ball_tracker.depth.base import DepthEstimate, DepthEstimator, DepthMapResult
from ball_tracker.depth.intrinsics import (
    CameraIntrinsics,
    estimate_intrinsics_from_horizontal_fov,
    project_pixel_to_camera,
)
from ball_tracker.depth.metric_depth import (
    DepthAnythingV2MetricBackend,
    DepthAnythingV2MetricConfig,
    MetricDepthBackend,
    MetricDepthError,
    MetricDepthEstimator,
    MetricDepthEstimatorConfig,
    MetricDepthUnavailableError,
    create_metric_depth_estimator,
)
from ball_tracker.depth.none import NoDepthEstimator
from ball_tracker.depth.sampling import DepthSample, DepthSamplingConfig, sample_depth_for_state

__all__ = [
    "CameraIntrinsics",
    "DepthEstimate",
    "DepthEstimator",
    "DepthMapResult",
    "DepthSample",
    "DepthSamplingConfig",
    "DepthAnythingV2MetricBackend",
    "DepthAnythingV2MetricConfig",
    "MetricDepthBackend",
    "MetricDepthError",
    "MetricDepthEstimator",
    "MetricDepthEstimatorConfig",
    "MetricDepthUnavailableError",
    "NoDepthEstimator",
    "create_metric_depth_estimator",
    "estimate_intrinsics_from_horizontal_fov",
    "project_pixel_to_camera",
    "sample_depth_for_state",
]
