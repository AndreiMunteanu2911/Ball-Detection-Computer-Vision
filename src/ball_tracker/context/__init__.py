"""Automatic scene and metric plausibility validation."""

from ball_tracker.context.plausibility import (
    PlausibilityConfig,
    PlausibilitySignal,
    evaluate_temporal_plausibility,
)
from ball_tracker.context.validator import (
    ContextValidationResult,
    SceneContextValidator,
    SceneContextValidatorConfig,
)

__all__ = [
    "ContextValidationResult",
    "PlausibilityConfig",
    "PlausibilitySignal",
    "SceneContextValidator",
    "SceneContextValidatorConfig",
    "evaluate_temporal_plausibility",
]

