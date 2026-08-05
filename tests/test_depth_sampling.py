import numpy as np
import pytest

from ball_tracker.depth import DepthMapResult, DepthSamplingConfig, NoDepthEstimator
from ball_tracker.depth.sampling import sample_depth_for_state
from ball_tracker.models import (
    BoundingBox,
    DetectionCandidate,
    Point2D,
    TrackedState,
    TrackingStatus,
)


def test_mask_depth_sampling_returns_median_valid_mask_depth():
    depth_map = np.full((20, 20), 10.0, dtype=float)
    depth_map[8:12, 8:12] = np.array(
        [
            [2.0, 2.2, 0.0, np.nan],
            [2.1, 2.3, 99.0, 2.2],
            [2.0, 2.2, 2.4, 2.1],
            [np.inf, 2.3, 2.2, 2.0],
        ]
    )
    mask = np.zeros((20, 20), dtype=np.uint8)
    mask[8:12, 8:12] = 255
    candidate = _candidate(mask=mask)
    state = _state()

    estimate = sample_depth_for_state(
        DepthMapResult(depth_m=depth_map, confidence=0.8, method="fake_metric_depth"),
        state,
        candidate=candidate,
        config=DepthSamplingConfig(max_depth_m=20.0),
    )

    assert estimate.available is True
    assert estimate.depth_m == pytest.approx(2.2, abs=0.2)
    assert estimate.method == "fake_metric_depth"
    assert estimate.status == "sampled_from_mask"
    assert estimate.confidence > 0.0


def test_invalid_depth_values_are_ignored_when_sampling_patch():
    depth_map = np.full((15, 15), np.nan, dtype=float)
    depth_map[6:9, 6:9] = [
        [0.0, 3.0, np.inf],
        [3.2, 3.1, 200.0],
        [3.0, 3.2, 3.1],
    ]
    state = _state(center=Point2D(7, 7))

    estimate = sample_depth_for_state(
        DepthMapResult(depth_m=depth_map, confidence=0.9, method="fake_metric_depth"),
        state,
        config=DepthSamplingConfig(patch_radius_px=1, max_depth_m=20.0),
    )

    assert estimate.available is True
    assert estimate.depth_m == pytest.approx(3.1, abs=0.15)
    assert estimate.sample_count >= 3


def test_no_depth_mode_produces_empty_metric_depth_instead_of_fabricating_value():
    estimator = NoDepthEstimator()
    frame = np.zeros((10, 10, 3), dtype=np.uint8)
    depth_result = estimator.estimate(frame)
    estimate = sample_depth_for_state(depth_result, _state())

    assert depth_result.available is False
    assert estimate.available is False
    assert estimate.depth_m is None
    assert estimate.confidence == 0.0
    assert estimate.method == "none"
    assert estimate.status == "disabled"


def test_insufficient_valid_depth_reports_empty_estimate():
    depth_map = np.full((10, 10), np.nan, dtype=float)

    estimate = sample_depth_for_state(
        DepthMapResult(depth_m=depth_map, confidence=0.7, method="fake_metric_depth"),
        _state(center=Point2D(5, 5)),
        config=DepthSamplingConfig(patch_radius_px=1, min_valid_samples=3),
    )

    assert estimate.available is False
    assert estimate.depth_m is None
    assert estimate.status == "insufficient_valid_depth"


def test_invalid_depth_map_shape_reports_empty_estimate():
    depth_map = np.zeros((10, 10, 3), dtype=float)

    estimate = sample_depth_for_state(
        DepthMapResult(depth_m=depth_map, confidence=0.7, method="fake_metric_depth"),
        _state(),
    )

    assert estimate.available is False
    assert estimate.status == "invalid_depth_map_shape"


def _state(center: Point2D | None = None) -> TrackedState:
    center = center or Point2D(10, 10)
    return TrackedState(
        frame_index=1,
        timestamp_s=0.1,
        center=center,
        bbox=BoundingBox(center.x - 4, center.y - 4, 8, 8),
        confidence=0.8,
        status=TrackingStatus.DETECTED,
        radius_px=4,
    )


def _candidate(mask: np.ndarray | None = None) -> DetectionCandidate:
    return DetectionCandidate(
        frame_index=1,
        timestamp_s=0.1,
        bbox=BoundingBox(6, 6, 8, 8),
        center=Point2D(10, 10),
        radius_px=4,
        confidence=0.8,
        source="test",
        mask=mask,
    )

