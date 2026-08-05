import cv2
import numpy as np
import pytest

from ball_tracker.detectors.appearance import (
    add_temporal_consistency_scores,
    appearance_similarity_score,
    describe_candidate_appearance,
    enrich_candidate_with_appearance,
    rank_candidates,
)
from ball_tracker.detectors.segmentation import (
    NoOpSegmentationRefiner,
    OptionalDependencyUnavailable,
    OptionalModelSegmentationRefiner,
    refine_candidate_from_mask,
)
from ball_tracker.models import BoundingBox, DetectionCandidate


def test_candidate_agreeing_with_motion_and_compactness_ranks_higher():
    compact_motion_candidate = _candidate(
        confidence=0.55,
        x=20,
        y=20,
        width=16,
        height=16,
        attributes={
            "aspect_score": 1.0,
            "circularity_score": 0.9,
            "fill_score": 0.85,
            "motion_score": 0.9,
            "appearance_score": 0.7,
        },
    )
    weak_shape_candidate = _candidate(
        confidence=0.6,
        x=50,
        y=20,
        width=50,
        height=12,
        attributes={
            "aspect_score": 0.24,
            "circularity_score": 0.25,
            "fill_score": 0.3,
            "motion_score": 0.9,
            "appearance_score": 0.7,
        },
    )

    ranked = rank_candidates([weak_shape_candidate, compact_motion_candidate])

    assert ranked[0].bbox == compact_motion_candidate.bbox
    assert ranked[0].attributes["fused_confidence"] > ranked[1].attributes["fused_confidence"]


def test_optional_model_dependency_can_be_unavailable_without_blocking_pipeline():
    refiner = OptionalModelSegmentationRefiner(
        "definitely_missing_ball_tracker_dependency",
        required=False,
    )
    candidate = _candidate(confidence=0.5)
    frame = np.zeros((40, 40, 3), dtype=np.uint8)

    refined = refiner.refine(frame, candidate)

    assert refiner.available is False
    assert refined is candidate
    assert NoOpSegmentationRefiner().refine(frame, candidate) is candidate


def test_required_optional_model_dependency_reports_clear_setup_error():
    with pytest.raises(OptionalDependencyUnavailable, match="not installed"):
        OptionalModelSegmentationRefiner(
            "definitely_missing_ball_tracker_dependency",
            required=True,
        )


def test_mask_refinement_recomputes_candidate_geometry_from_mask():
    mask = np.zeros((80, 100), dtype=np.uint8)
    cv2.circle(mask, (45, 35), 10, 255, thickness=-1)
    candidate = _candidate(confidence=0.5, x=0, y=0, width=5, height=5)

    refined = refine_candidate_from_mask(candidate, mask)

    assert refined.mask is not None
    assert refined.center is not None
    assert refined.center.x == pytest.approx(45, abs=1)
    assert refined.center.y == pytest.approx(35, abs=1)
    assert refined.radius_px == pytest.approx(10, abs=1)
    assert refined.bbox.x == pytest.approx(35, abs=1)
    assert refined.bbox.y == pytest.approx(25, abs=1)
    assert refined.attributes["segmentation_status"] == "refined"


def test_appearance_descriptor_is_soft_metadata_not_a_required_color_rule():
    frame = np.zeros((50, 50, 3), dtype=np.uint8)
    frame[10:25, 10:25] = (40, 120, 220)
    candidate = _candidate(confidence=0.5, x=10, y=10, width=15, height=15)

    descriptor = describe_candidate_appearance(frame, candidate)
    enriched = enrich_candidate_with_appearance(frame, candidate)

    assert descriptor.pixel_count == 225
    assert descriptor.mean_bgr[2] > descriptor.mean_bgr[0]
    assert "appearance_mean_bgr" in enriched.attributes
    assert enriched.confidence == candidate.confidence


def test_appearance_similarity_uses_histogram_consistency_not_fixed_color():
    frame = np.zeros((60, 90, 3), dtype=np.uint8)
    frame[15:30, 10:25] = (180, 70, 20)
    frame[15:30, 55:70] = (20, 180, 70)
    reference = enrich_candidate_with_appearance(
        frame,
        _candidate(confidence=0.6, x=10, y=15, width=15, height=15),
    )
    same_object = enrich_candidate_with_appearance(
        frame,
        _candidate(confidence=0.6, x=10, y=15, width=15, height=15),
    )
    different_object = enrich_candidate_with_appearance(
        frame,
        _candidate(confidence=0.6, x=55, y=15, width=15, height=15),
    )

    reference_histogram = reference.attributes["appearance_hsv_histogram"]

    assert appearance_similarity_score(same_object, reference_histogram) > 0.95
    assert appearance_similarity_score(different_object, reference_histogram) < 0.2


def test_temporal_consistency_scores_radius_and_appearance_without_rejecting_candidates():
    frame = np.zeros((80, 100, 3), dtype=np.uint8)
    frame[20:36, 20:36] = (0, 0, 255)
    reference = enrich_candidate_with_appearance(
        frame,
        _candidate(confidence=0.7, x=20, y=20, width=16, height=16),
    )
    candidate = enrich_candidate_with_appearance(
        frame,
        _candidate(confidence=0.7, x=21, y=20, width=18, height=18),
    )

    scored = add_temporal_consistency_scores(
        [candidate],
        reference_histogram=reference.attributes["appearance_hsv_histogram"],
        reference_radius_px=reference.resolved_radius_px,
    )

    assert len(scored) == 1
    assert scored[0].attributes["appearance_consistency_score"] > 0.9
    assert scored[0].attributes["radius_stability_score"] > 0.8


def _candidate(
    *,
    confidence: float,
    x: float = 0,
    y: float = 0,
    width: float = 10,
    height: float = 10,
    attributes: dict | None = None,
) -> DetectionCandidate:
    return DetectionCandidate(
        frame_index=1,
        timestamp_s=0.1,
        bbox=BoundingBox(x=x, y=y, width=width, height=height),
        confidence=confidence,
        source="test",
        attributes=attributes or {},
    )
