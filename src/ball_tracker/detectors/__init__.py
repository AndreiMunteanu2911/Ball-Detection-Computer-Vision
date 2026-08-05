"""Detection components."""

from ball_tracker.detectors.appearance import (
    AppearanceDescriptor,
    CandidateFusionConfig,
    describe_candidate_appearance,
    enrich_candidate_with_appearance,
    rank_candidates,
)
from ball_tracker.detectors.base import BallDetector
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
    "ColorSaliencyDetector",
    "ColorSaliencyDetectorConfig",
    "MotionDetector",
    "MotionDetectorConfig",
    "NoOpSegmentationRefiner",
    "OptionalDependencyUnavailable",
    "OptionalModelSegmentationRefiner",
    "SegmentationRefiner",
    "describe_candidate_appearance",
    "enrich_candidate_with_appearance",
    "rank_candidates",
    "refine_candidate_from_mask",
]
