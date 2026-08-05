"""Camera-stabilized prediction for frames without a detection."""

from __future__ import annotations

from dataclasses import dataclass, replace

from ball_tracker.models import BoundingBox, Point2D, TrackedState, TrackingStatus


@dataclass(frozen=True)
class StabilizedPredictionConfig:
    """Controls off-screen prediction in reference-frame coordinates."""

    velocity_smoothing: float = 0.65
    min_dt_s: float = 1e-6


class StabilizedPredictionProjector:
    """Project missing-frame predictions using camera-compensated motion."""

    def __init__(
        self,
        config: StabilizedPredictionConfig | None = None,
    ) -> None:
        self.config = config or StabilizedPredictionConfig()
        self._last_detected_state: TrackedState | None = None
        self._last_velocity_px_s: Point2D | None = None
        self._last_status: TrackingStatus | None = None

    def reset(self) -> None:
        """Forget trajectory history before processing a new video."""

        self._last_detected_state = None
        self._last_velocity_px_s = None
        self._last_status = None

    def apply(self, state: TrackedState) -> TrackedState:
        """Return a state whose predicted trajectory is stabilized."""

        if state.status == TrackingStatus.DETECTED:
            if self._last_status == TrackingStatus.DETECTED:
                self._remember_detected_state(state)
            else:
                self._last_detected_state = state
                self._last_velocity_px_s = None
            self._last_status = TrackingStatus.DETECTED
            return state

        if state.status != TrackingStatus.PREDICTED:
            self._last_detected_state = None
            self._last_velocity_px_s = None
            self._last_status = state.status
            return state

        if self._last_detected_state is None or self._last_velocity_px_s is None:
            self._last_status = TrackingStatus.PREDICTED
            return state

        dt_s = max(
            0.0,
            state.timestamp_s - self._last_detected_state.timestamp_s,
        )
        predicted_stabilized_center = Point2D(
            x=self._last_detected_state.stabilized_center.x
            + self._last_velocity_px_s.x * dt_s,
            y=self._last_detected_state.stabilized_center.y
            + self._last_velocity_px_s.y * dt_s,
        )
        image_center = _transform_point(
            predicted_stabilized_center,
            state.reference_to_image_transform,
        )
        self._last_status = TrackingStatus.PREDICTED
        return replace(
            state,
            center=image_center,
            bbox=_bbox_around(image_center, state.resolved_radius_px),
            stabilized_center_override=predicted_stabilized_center,
            velocity_px_s=self._last_velocity_px_s,
            acceleration_px_s2=Point2D(0.0, 0.0),
            source="stabilized_prediction",
        )

    def _remember_detected_state(self, state: TrackedState) -> None:
        if self._last_detected_state is None:
            self._last_detected_state = state
            return

        dt_s = state.timestamp_s - self._last_detected_state.timestamp_s
        if dt_s < self.config.min_dt_s:
            self._last_detected_state = state
            return

        current_velocity = Point2D(
            x=(state.stabilized_center.x - self._last_detected_state.stabilized_center.x)
            / dt_s,
            y=(state.stabilized_center.y - self._last_detected_state.stabilized_center.y)
            / dt_s,
        )
        if self._last_velocity_px_s is None:
            smoothed_velocity = current_velocity
        else:
            alpha = self.config.velocity_smoothing
            smoothed_velocity = Point2D(
                x=alpha * current_velocity.x
                + (1.0 - alpha) * self._last_velocity_px_s.x,
                y=alpha * current_velocity.y
                + (1.0 - alpha) * self._last_velocity_px_s.y,
            )

        self._last_velocity_px_s = smoothed_velocity
        self._last_detected_state = state


def _bbox_around(center: Point2D, radius_px: float) -> BoundingBox:
    diameter = max(1.0, radius_px * 2.0)
    return BoundingBox(
        x=center.x - diameter / 2.0,
        y=center.y - diameter / 2.0,
        width=diameter,
        height=diameter,
    )


def _transform_point(
    point: Point2D,
    transform: tuple[float, float, float, float, float, float],
) -> Point2D:
    a, b, c, d, e, f = transform
    return Point2D(
        x=a * point.x + b * point.y + c,
        y=d * point.x + e * point.y + f,
    )
