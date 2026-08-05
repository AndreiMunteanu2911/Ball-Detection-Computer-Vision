import pytest

from ball_tracker.models import (
    BoundingBox,
    DetectionCandidate,
    MetricEstimate,
    MetricMethod,
    ModelError,
    Point2D,
    TrackedState,
    TrackingStatus,
    combine_confidences,
)


def test_detection_candidate_converts_to_detected_tracked_state():
    candidate = DetectionCandidate(
        frame_index=7,
        timestamp_s=0.25,
        bbox=BoundingBox(x=10, y=20, width=30, height=40),
        center=Point2D(x=25, y=41),
        radius_px=12,
        confidence=0.82,
        source="motion",
    )

    state = TrackedState.from_detection(candidate)

    assert state.frame_index == 7
    assert state.timestamp_s == pytest.approx(0.25)
    assert state.center == Point2D(x=25, y=41)
    assert state.bbox == candidate.bbox
    assert state.radius_px == 12
    assert state.confidence == pytest.approx(0.82)
    assert state.status == TrackingStatus.DETECTED
    assert state.source == "motion"


def test_export_row_keeps_metric_fields_empty_when_no_metric_estimate_exists():
    state = TrackedState(
        frame_index=1,
        timestamp_s=0.1,
        center=Point2D(x=100, y=200),
        bbox=BoundingBox(x=90, y=190, width=20, height=20),
        confidence=0.7,
        status=TrackingStatus.PREDICTED,
    )

    row = state.to_export_row()

    assert row["x_px"] == 100
    assert row["y_px"] == 200
    assert row["tracking_status"] == "predicted"
    assert row["estimated_x_m"] is None
    assert row["estimated_y_m"] is None
    assert row["estimated_z_m"] is None
    assert row["estimated_distance_m"] is None
    assert row["depth_confidence"] is None
    assert row["metric_method"] == "none"


def test_export_row_includes_estimated_metric_coordinates_when_available():
    metric = MetricEstimate(
        x_m=3.0,
        y_m=4.0,
        z_m=12.0,
        confidence=0.6,
        method=MetricMethod.AI_METRIC_DEPTH,
        validation_status="temporally_consistent",
    )
    state = TrackedState(
        frame_index=2,
        timestamp_s=0.2,
        center=Point2D(x=120, y=220),
        bbox=BoundingBox(x=110, y=210, width=20, height=20),
        confidence=0.8,
        status=TrackingStatus.DETECTED,
        metric=metric,
    )

    row = state.to_export_row()

    assert row["estimated_x_m"] == 3.0
    assert row["estimated_y_m"] == 4.0
    assert row["estimated_z_m"] == 12.0
    assert row["estimated_distance_m"] == pytest.approx(13.0)
    assert row["depth_confidence"] == 0.6
    assert row["metric_method"] == "ai_metric_depth"
    assert row["validation_status"] == "temporally_consistent"


def test_multiple_confidence_components_combine_inside_probability_range():
    confidence = combine_confidences(0.2, 0.6, 1.0)

    assert confidence == pytest.approx(0.6)
    assert 0.0 <= confidence <= 1.0


def test_invalid_confidence_is_rejected():
    with pytest.raises(ModelError, match="confidence"):
        DetectionCandidate(
            frame_index=0,
            timestamp_s=0.0,
            bbox=BoundingBox(x=0, y=0, width=10, height=10),
            confidence=1.5,
            source="motion",
        )


def test_bbox_derives_center_and_radius_when_candidate_omits_them():
    candidate = DetectionCandidate(
        frame_index=0,
        timestamp_s=0.0,
        bbox=BoundingBox(x=10, y=20, width=40, height=20),
        confidence=0.5,
        source="motion",
    )

    state = TrackedState.from_detection(candidate)

    assert state.center == Point2D(x=30, y=30)
    assert state.radius_px == pytest.approx(15)

