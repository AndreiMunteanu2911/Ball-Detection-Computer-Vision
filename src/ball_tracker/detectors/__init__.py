"""Detection components."""

from ball_tracker.detectors.appearance import (
    AppearanceDescriptor,
    CandidateFusionConfig,
    add_temporal_consistency_scores,
    appearance_similarity_score,
    describe_candidate_appearance,
    enrich_candidate_with_appearance,
    rank_candidates,
    radius_stability_score,
)
from ball_tracker.detectors.base import BallDetector
from ball_tracker.detectors.circle_blob import CircleBlobDetector, CircleBlobDetectorConfig
from ball_tracker.detectors.color_saliency import (
    ColorSaliencyDetector,
    ColorSaliencyDetectorConfig,
)
from ball_tracker.detectors.motion import MotionDetector, MotionDetectorConfig
from ball_tracker.detectors.segmentation import (
    NoOpSegmentationRefiner,
    OptionalDependencyUnavailable,
    OptionalModelSegmentationRefiner,
    SegmentationRefiner,
    refine_candidate_from_mask,
)

__all__ = [
    "AppearanceDescriptor",
    "BallDetector",
    "CandidateFusionConfig",
    "CircleBlobDetector",
    "CircleBlobDetectorConfig",
    "ColorSaliencyDetector",
    "ColorSaliencyDetectorConfig",
    "MotionDetector",
    "MotionDetectorConfig",
    "NoOpSegmentationRefiner",
    "OptionalDependencyUnavailable",
    "OptionalModelSegmentationRefiner",
    "SegmentationRefiner",
    "add_temporal_consistency_scores",
    "appearance_similarity_score",
    "describe_candidate_appearance",
    "enrich_candidate_with_appearance",
    "rank_candidates",
    "radius_stability_score",
    "refine_candidate_from_mask",
]
