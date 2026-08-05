"""Metric trajectory plausibility checks."""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt

from ball_tracker.models import MetricEstimate, Point2D, TrackedState


@dataclass(frozen=True)
class PlausibilityConfig:
    """Thresholds used to score metric estimate consistency over time."""

    max_depth_change_m_s: float = 18.0
    max_image_speed_px_s: float = 2500.0
    low_confidence_multiplier: float = 0.35
    medium_confidence_multiplier: float = 0.7


@dataclass(frozen=True)
class PlausibilitySignal:
    """Temporal plausibility score and explanation."""

    status: str
    confidence_multiplier: float
    reason: str


def evaluate_temporal_plausibility(
    *,
    previous_state: TrackedState | None,
    current_state: TrackedState,
    metric: MetricEstimate | None,
    config: PlausibilityConfig | None = None,
) -> PlausibilitySignal:
    """Score whether a metric estimate is temporally plausible."""

    plausibility_config = config or PlausibilityConfig()
    if metric is None:
        return PlausibilitySignal(
            status="metric_unavailable",
            confidence_multiplier=0.0,
            reason="No metric estimate is available for this frame.",
        )

    if previous_state is None:
        return PlausibilitySignal(
            status="temporally_unvalidated",
            confidence_multiplier=1.0,
            reason="First metric frame has no previous state for comparison.",
        )

    dt_s = current_state.timestamp_s - previous_state.timestamp_s
    if dt_s <= 0:
        return PlausibilitySignal(
            status="invalid_timing",
            confidence_multiplier=plausibility_config.low_confidence_multiplier,
            reason="Frame timestamp did not increase.",
        )

    image_speed = _image_speed_px_s(previous_state.center, current_state.center, dt_s)
    image_signal = _score_image_speed(image_speed, plausibility_config)
    depth_signal = _score_depth_change(previous_state.metric, metric, dt_s, plausibility_config)

    multiplier = min(image_signal.confidence_multiplier, depth_signal.confidence_multiplier)
    if multiplier <= plausibility_config.low_confidence_multiplier:
        status = "implausible_temporal_jump"
    elif multiplier < 1.0:
        status = "low_temporal_confidence"
    else:
        status = "temporally_consistent"

    return PlausibilitySignal(
        status=status,
        confidence_multiplier=multiplier,
        reason=f"{image_signal.reason} {depth_signal.reason}",
    )


def _score_image_speed(
    image_speed_px_s: float,
    config: PlausibilityConfig,
) -> PlausibilitySignal:
    if image_speed_px_s <= config.max_image_speed_px_s:
        return PlausibilitySignal(
            status="image_motion_consistent",
            confidence_multiplier=1.0,
            reason="Image-space motion is within configured bounds.",
        )

    return PlausibilitySignal(
        status="image_motion_jump",
        confidence_multiplier=config.medium_confidence_multiplier,
        reason=(
            f"Image-space speed {image_speed_px_s:.2f}px/s exceeds "
            f"{config.max_image_speed_px_s:.2f}px/s."
        ),
    )


def _score_depth_change(
    previous_metric: MetricEstimate | None,
    current_metric: MetricEstimate,
    dt_s: float,
    config: PlausibilityConfig,
) -> PlausibilitySignal:
    if previous_metric is None:
        return PlausibilitySignal(
            status="depth_unvalidated",
            confidence_multiplier=1.0,
            reason="Previous state has no metric depth for comparison.",
        )

    depth_change_m_s = abs(current_metric.z_m - previous_metric.z_m) / dt_s
    if depth_change_m_s <= config.max_depth_change_m_s:
        return PlausibilitySignal(
            status="depth_consistent",
            confidence_multiplier=1.0,
            reason="Depth change is within configured bounds.",
        )

    return PlausibilitySignal(
        status="depth_jump",
        confidence_multiplier=config.low_confidence_multiplier,
        reason=(
            f"Depth change {depth_change_m_s:.2f}m/s exceeds "
            f"{config.max_depth_change_m_s:.2f}m/s."
        ),
    )


def _image_speed_px_s(previous: Point2D, current: Point2D, dt_s: float) -> float:
    dx = current.x - previous.x
    dy = current.y - previous.y
    return sqrt(dx * dx + dy * dy) / dt_s

