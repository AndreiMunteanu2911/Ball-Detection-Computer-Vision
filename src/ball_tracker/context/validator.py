"""Scene-context validator for estimated metric outputs."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Protocol

from ball_tracker.context.plausibility import (
    PlausibilityConfig,
    evaluate_temporal_plausibility,
)
from ball_tracker.models import MetricEstimate, TrackedState


class SceneContextProvider(Protocol):
    """Optional provider for scene-level evidence from object/scene detectors."""

    @property
    def available(self) -> bool:
        """Whether scene context can be evaluated."""

    def validation_multiplier(self, state: TrackedState, metric: MetricEstimate) -> float:
        """Return a confidence multiplier in `[0.0, 1.0]`."""


@dataclass(frozen=True)
class SceneContextValidatorConfig:
    """Configuration for confidence adjustment."""

    plausibility: PlausibilityConfig = PlausibilityConfig()
    unavailable_scene_multiplier: float = 1.0


@dataclass(frozen=True)
class ContextValidationResult:
    """Validated metric output and explanation."""

    metric: MetricEstimate | None
    status: str
    confidence_multiplier: float
    reason: str
    scene_validation_status: str


class SceneContextValidator:
    """Adjust metric confidence using temporal and optional scene-context signals."""

    def __init__(
        self,
        *,
        provider: SceneContextProvider | None = None,
        config: SceneContextValidatorConfig | None = None,
    ) -> None:
        self.provider = provider
        self.config = config or SceneContextValidatorConfig()
        self._previous_state: TrackedState | None = None

    def validate(
        self,
        state: TrackedState,
        metric: MetricEstimate | None,
    ) -> ContextValidationResult:
        """Validate one metric estimate without changing its coordinates."""

        temporal = evaluate_temporal_plausibility(
            previous_state=self._previous_state,
            current_state=state,
            metric=metric,
            config=self.config.plausibility,
        )
        scene_multiplier, scene_status = self._scene_multiplier(state, metric)
        multiplier = temporal.confidence_multiplier * scene_multiplier

        if metric is None:
            validated_metric = None
        else:
            validated_metric = replace(
                metric,
                confidence=max(0.0, min(1.0, metric.confidence * multiplier)),
                validation_status=_combined_status(temporal.status, scene_status),
            )

        result = ContextValidationResult(
            metric=validated_metric,
            status=validated_metric.validation_status if validated_metric else temporal.status,
            confidence_multiplier=multiplier,
            reason=temporal.reason,
            scene_validation_status=scene_status,
        )
        self._previous_state = (
            replace(state, metric=validated_metric) if validated_metric is not None else state
        )
        return result

    def reset(self) -> None:
        """Forget temporal validation history."""

        self._previous_state = None

    def _scene_multiplier(
        self,
        state: TrackedState,
        metric: MetricEstimate | None,
    ) -> tuple[float, str]:
        if metric is None:
            return 0.0, "scene_validation_skipped"
        if self.provider is None or not self.provider.available:
            return self.config.unavailable_scene_multiplier, "scene_validation_unavailable"

        multiplier = self.provider.validation_multiplier(state, metric)
        multiplier = max(0.0, min(1.0, float(multiplier)))
        return multiplier, "scene_validation_available"


def _combined_status(temporal_status: str, scene_status: str) -> str:
    if scene_status == "scene_validation_available":
        return f"{temporal_status}_with_scene_context"
    if scene_status == "scene_validation_unavailable":
        return f"{temporal_status}_scene_unavailable"
    return temporal_status

