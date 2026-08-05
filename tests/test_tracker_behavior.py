from statistics import pstdev

import pytest

from ball_tracker.models import BoundingBox, DetectionCandidate, Point2D, TrackingStatus
from ball_tracker.tracking.association import CandidateAssociationConfig, select_best_candidate
from ball_tracker.tracking.tracker import BallTracker, BallTrackerConfig


def test_tracker_smooths_noisy_detections_for_smooth_motion():
    tracker = BallTracker()
    raw_y_values = [50, 53, 49, 52, 50, 51]
    states = []

    for index, y_value in enumerate(raw_y_values):
        state = tracker.update(
            frame_index=index,
            timestamp_s=index * 0.1,
            candidates=[
                _candidate(
                    frame_index=index,
                    timestamp_s=index * 0.1,
                    center=Point2D(x=20 + index * 5, y=y_value),
                    confidence=0.85,
                )
            ],
        )
        assert state is not None
        states.append(state)

    tracked_y_values = [state.center.y for state in states]

    assert pstdev(tracked_y_values) < pstdev(raw_y_values)
    assert all(state.status == TrackingStatus.DETECTED for state in states)


def test_short_occlusion_emits_predicted_states_without_dropping_track():
    tracker = BallTracker(BallTrackerConfig(max_missing_frames=3))

    first = tracker.update(
        frame_index=0,
        timestamp_s=0.0,
        candidates=[_candidate(frame_index=0, timestamp_s=0.0, center=Point2D(10, 10))],
    )
    second = tracker.update(
        frame_index=1,
        timestamp_s=0.1,
        candidates=[_candidate(frame_index=1, timestamp_s=0.1, center=Point2D(20, 10))],
    )
    predicted = tracker.update(frame_index=2, timestamp_s=0.2, candidates=[])

    assert first is not None
    assert second is not None
    assert predicted is not None
    assert predicted.status == TrackingStatus.PREDICTED
    assert predicted.center.x > second.center.x
    assert 0.0 < predicted.confidence < second.confidence


def test_long_occlusion_continues_low_confidence_motion_prediction():
    tracker = BallTracker(BallTrackerConfig(max_missing_frames=1, max_prediction_frames=4))

    tracker.update(
        frame_index=0,
        timestamp_s=0.0,
        candidates=[_candidate(frame_index=0, timestamp_s=0.0, center=Point2D(10, 10))],
    )
    predicted = tracker.update(frame_index=1, timestamp_s=0.1, candidates=[])
    continued_prediction = tracker.update(frame_index=2, timestamp_s=0.2, candidates=[])

    assert predicted is not None
    assert predicted.status == TrackingStatus.PREDICTED
    assert continued_prediction is not None
    assert continued_prediction.status == TrackingStatus.PREDICTED
    assert continued_prediction.confidence > 0.0


def test_tracker_marks_lost_after_prediction_horizon_is_exhausted():
    tracker = BallTracker(BallTrackerConfig(max_missing_frames=1, max_prediction_frames=2))

    tracker.update(
        frame_index=0,
        timestamp_s=0.0,
        candidates=[_candidate(frame_index=0, timestamp_s=0.0, center=Point2D(10, 10))],
    )
    tracker.update(frame_index=1, timestamp_s=0.1, candidates=[])
    tracker.update(frame_index=2, timestamp_s=0.2, candidates=[])
    lost = tracker.update(frame_index=3, timestamp_s=0.3, candidates=[])

    assert lost is not None
    assert lost.status == TrackingStatus.LOST
    assert lost.confidence == 0.0


def test_tracker_reinitializes_after_long_occlusion_when_confident_candidate_returns():
    tracker = BallTracker(BallTrackerConfig(max_missing_frames=1, reinitialize_confidence=0.6))

    tracker.update(
        frame_index=0,
        timestamp_s=0.0,
        candidates=[_candidate(frame_index=0, timestamp_s=0.0, center=Point2D(10, 10))],
    )
    tracker.update(frame_index=1, timestamp_s=0.1, candidates=[])
    lost = tracker.update(frame_index=2, timestamp_s=0.2, candidates=[])
    recovered = tracker.update(
        frame_index=3,
        timestamp_s=0.3,
        candidates=[
            _candidate(
                frame_index=3,
                timestamp_s=0.3,
                center=Point2D(200, 80),
                confidence=0.9,
            )
        ],
    )

    assert lost is not None
    assert lost.status == TrackingStatus.PREDICTED
    assert recovered is not None
    assert recovered.status == TrackingStatus.DETECTED
    assert recovered.center.x == 200
    assert recovered.center.y == 80


def test_tracker_does_not_accept_appearance_mismatched_background_as_detection():
    tracker = BallTracker(BallTrackerConfig(max_missing_frames=2))

    tracker.update(
        frame_index=0,
        timestamp_s=0.0,
        candidates=[
            _candidate(
                frame_index=0,
                timestamp_s=0.0,
                center=Point2D(10, 10),
                attributes={"appearance_hsv_histogram": (1.0, 0.0)},
            )
        ],
    )
    state = tracker.update(
        frame_index=1,
        timestamp_s=0.1,
        candidates=[
            _candidate(
                frame_index=1,
                timestamp_s=0.1,
                center=Point2D(12, 10),
                confidence=0.95,
                attributes={"appearance_hsv_histogram": (0.0, 1.0)},
            )
        ],
    )

    assert state is not None
    assert state.status == TrackingStatus.PREDICTED


def test_tracker_does_not_replace_established_ball_with_tiny_nearby_candidate():
    tracker = BallTracker(BallTrackerConfig(max_missing_frames=2))

    tracker.update(
        frame_index=0,
        timestamp_s=0.0,
        candidates=[
            _candidate(
                frame_index=0,
                timestamp_s=0.0,
                center=Point2D(100, 100),
                radius_px=16,
                attributes={"appearance_hsv_histogram": (1.0, 0.0)},
            )
        ],
    )
    state = tracker.update(
        frame_index=1,
        timestamp_s=0.1,
        candidates=[
            _candidate(
                frame_index=1,
                timestamp_s=0.1,
                center=Point2D(98, 101),
                radius_px=4,
                confidence=0.9,
                attributes={"appearance_hsv_histogram": (0.0, 1.0)},
            )
        ],
    )

    assert state is not None
    assert state.status == TrackingStatus.PREDICTED


def test_tracker_does_not_correct_established_track_with_low_confidence_candidate():
    tracker = BallTracker(BallTrackerConfig(max_missing_frames=2))

    tracker.update(
        frame_index=0,
        timestamp_s=0.0,
        candidates=[
            _candidate(
                frame_index=0,
                timestamp_s=0.0,
                center=Point2D(100, 100),
                confidence=0.85,
                radius_px=16,
                attributes={"appearance_hsv_histogram": (1.0, 0.0)},
            )
        ],
    )
    state = tracker.update(
        frame_index=1,
        timestamp_s=0.1,
        candidates=[
            _candidate(
                frame_index=1,
                timestamp_s=0.1,
                center=Point2D(102, 101),
                confidence=0.30,
                radius_px=16,
                attributes={"appearance_hsv_histogram": (1.0, 0.0)},
            )
        ],
    )

    assert state is not None
    assert state.status == TrackingStatus.PREDICTED


def test_tracker_reinitializes_to_returning_ball_after_offscreen_gap():
    tracker = BallTracker(BallTrackerConfig(max_missing_frames=1, reinitialize_confidence=0.6))

    tracker.update(
        frame_index=0,
        timestamp_s=0.0,
        candidates=[
            _candidate(
                frame_index=0,
                timestamp_s=0.0,
                center=Point2D(10, 10),
                attributes={"appearance_hsv_histogram": (1.0, 0.0)},
            )
        ],
    )
    tracker.update(frame_index=1, timestamp_s=0.1, candidates=[])
    tracker.update(frame_index=2, timestamp_s=0.2, candidates=[])
    recovered = tracker.update(
        frame_index=3,
        timestamp_s=0.3,
        candidates=[
            _candidate(
                frame_index=3,
                timestamp_s=0.3,
                center=Point2D(200, 80),
                confidence=0.85,
                attributes={"appearance_hsv_histogram": (1.0, 0.0)},
            ),
            _candidate(
                frame_index=3,
                timestamp_s=0.3,
                center=Point2D(120, 70),
                confidence=0.95,
                attributes={"appearance_hsv_histogram": (0.0, 1.0)},
            ),
        ],
    )

    assert recovered is not None
    assert recovered.status == TrackingStatus.DETECTED
    assert recovered.center.x == 200


def test_default_tracker_predicts_past_mediocre_background_candidate():
    tracker = BallTracker(BallTrackerConfig(max_missing_frames=1))

    tracker.update(
        frame_index=0,
        timestamp_s=0.0,
        candidates=[
            _candidate(
                frame_index=0,
                timestamp_s=0.0,
                center=Point2D(10, 10),
                confidence=0.85,
                radius_px=16,
                attributes={"appearance_hsv_histogram": (1.0, 0.0)},
            )
        ],
    )
    tracker.update(frame_index=1, timestamp_s=0.1, candidates=[])
    tracker.update(frame_index=2, timestamp_s=0.2, candidates=[])
    state = tracker.update(
        frame_index=3,
        timestamp_s=0.3,
        candidates=[
            _candidate(
                frame_index=3,
                timestamp_s=0.3,
                center=Point2D(120, 70),
                confidence=0.60,
                attributes={"appearance_hsv_histogram": (0.0, 1.0)},
            )
        ],
    )

    assert state is not None
    assert state.status == TrackingStatus.PREDICTED


def test_association_prefers_near_prediction_over_far_high_confidence_candidate():
    near = _candidate(center=Point2D(105, 100), confidence=0.6)
    far = _candidate(center=Point2D(180, 100), confidence=0.95)

    selected = select_best_candidate(
        [far, near],
        predicted_center=Point2D(100, 100),
        predicted_radius_px=near.resolved_radius_px,
        config=CandidateAssociationConfig(max_distance_px=50),
    )

    assert selected is near


def test_association_uses_appearance_when_position_and_confidence_are_ambiguous():
    matching = _candidate(
        center=Point2D(105, 100),
        confidence=0.7,
        attributes={"appearance_consistency_score": 1.0},
    )
    mismatching = _candidate(
        center=Point2D(104, 100),
        confidence=0.7,
        attributes={"appearance_consistency_score": 0.0},
    )

    selected = select_best_candidate(
        [mismatching, matching],
        predicted_center=Point2D(100, 100),
        predicted_radius_px=matching.resolved_radius_px,
        config=CandidateAssociationConfig(max_distance_px=50),
    )

    assert selected is matching


def test_tracker_returns_none_until_first_detection_exists():
    tracker = BallTracker()

    state = tracker.update(frame_index=0, timestamp_s=0.0, candidates=[])

    assert state is None


def _candidate(
    *,
    frame_index: int = 1,
    timestamp_s: float = 0.1,
    center: Point2D,
    confidence: float = 0.8,
    radius_px: float = 5,
    attributes: dict | None = None,
) -> DetectionCandidate:
    base_attributes = {
        "aspect_score": 1.0,
        "circularity_score": 0.9,
        "fill_score": 0.85,
        "motion_score": 0.9,
    }
    base_attributes.update(attributes or {})
    return DetectionCandidate(
        frame_index=frame_index,
        timestamp_s=timestamp_s,
        bbox=BoundingBox(
            x=center.x - radius_px,
            y=center.y - radius_px,
            width=radius_px * 2,
            height=radius_px * 2,
        ),
        center=center,
        radius_px=radius_px,
        confidence=confidence,
        source="test",
        attributes=base_attributes,
    )
