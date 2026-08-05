import pytest

from ball_tracker.context import (
    PlausibilityConfig,
    SceneContextValidator,
    SceneContextValidatorConfig,
)
from ball_tracker.models import (
    BoundingBox,
    MetricEstimate,
    Point2D,
    TrackedState,
    TrackingStatus,
)


def test_depth_series_with_impossible_jump_decreases_confidence():
    validator = SceneContextValidator(
        config=SceneContextValidatorConfig(
            plausibility=PlausibilityConfig(max_depth_change_m_s=5.0)
        )
    )

    first = validator.validate(_state(0, 0.0, Point2D(10, 10)), _metric(z_m=2.0))
    second = validator.validate(_state(1, 0.1, Point2D(11, 10)), _metric(z_m=20.0))

    assert first.metric is not None
    assert second.metric is not None
    assert second.metric.confidence < first.metric.confidence
    assert "implausible_temporal_jump" in second.metric.validation_status


def test_stable_depth_around_smooth_trajectory_keeps_confidence_high():
    validator = SceneContextValidator(
        config=SceneContextValidatorConfig(
            plausibility=PlausibilityConfig(max_depth_change_m_s=20.0)
        )
    )

    first = validator.validate(_state(0, 0.0, Point2D(10, 10)), _metric(z_m=4.0))
    second = validator.validate(_state(1, 0.1, Point2D(15, 10)), _metric(z_m=4.5))

    assert first.metric is not None
    assert second.metric is not None
    assert second.metric.confidence == pytest.approx(0.8)
    assert "temporally_consistent" in second.metric.validation_status


def test_scene_validation_unavailable_still_returns_metric_output_with_status():
    validator = SceneContextValidator()

    result = validator.validate(_state(0, 0.0, Point2D(10, 10)), _metric(z_m=3.0))

    assert result.metric is not None
    assert result.metric.z_m == 3.0
    assert result.scene_validation_status == "scene_validation_unavailable"
    assert "scene_unavailable" in result.metric.validation_status


def test_scene_context_provider_adjusts_confidence_without_changing_coordinates():
    validator = SceneContextValidator(provider=_Provider(multiplier=0.5))
    metric = _metric(x_m=1.0, y_m=2.0, z_m=3.0, confidence=0.8)

    result = validator.validate(_state(0, 0.0, Point2D(10, 10)), metric)

    assert result.metric is not None
    assert result.metric.x_m == 1.0
    assert result.metric.y_m == 2.0
    assert result.metric.z_m == 3.0
    assert result.metric.confidence == pytest.approx(0.4)
    assert result.scene_validation_status == "scene_validation_available"


def test_missing_metric_is_reported_without_fabricating_output():
    validator = SceneContextValidator()

    result = validator.validate(_state(0, 0.0, Point2D(10, 10)), None)

    assert result.metric is None
    assert result.status == "metric_unavailable"
    assert result.confidence_multiplier == 0.0


def _state(frame_index: int, timestamp_s: float, center: Point2D) -> TrackedState:
    return TrackedState(
        frame_index=frame_index,
        timestamp_s=timestamp_s,
        center=center,
        bbox=BoundingBox(center.x - 5, center.y - 5, 10, 10),
        confidence=0.9,
        status=TrackingStatus.DETECTED,
        radius_px=5,
    )


def _metric(
    *,
    x_m: float = 0.0,
    y_m: float = 0.0,
    z_m: float,
    confidence: float = 0.8,
) -> MetricEstimate:
    return MetricEstimate(
        x_m=x_m,
        y_m=y_m,
        z_m=z_m,
        confidence=confidence,
        validation_status="unvalidated",
    )


class _Provider:
    available = True

    def __init__(self, multiplier: float) -> None:
        self.multiplier = multiplier

    def validation_multiplier(self, state: TrackedState, metric: MetricEstimate) -> float:
        return self.multiplier

