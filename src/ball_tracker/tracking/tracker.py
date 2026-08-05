"""High-level ball tracker."""

from __future__ import annotations

from dataclasses import dataclass

from ball_tracker.models import (
    BoundingBox,
    DetectionCandidate,
    Point2D,
    TrackedState,
    TrackingStatus,
)
from ball_tracker.detectors.appearance import add_temporal_consistency_scores
from ball_tracker.tracking.association import CandidateAssociationConfig, select_best_candidate
from ball_tracker.tracking.kalman import ConstantVelocityKalmanFilter, KalmanState


@dataclass(frozen=True)
class BallTrackerConfig:
    """Controls temporal tracking behavior."""

    max_missing_frames: int = 8
    predicted_confidence_decay: float = 0.75
    reinitialize_confidence: float = 0.75
    min_reinitialize_appearance_score: float = 0.20
    association: CandidateAssociationConfig = CandidateAssociationConfig()


class BallTracker:
    """Track one ball across frames using detections and Kalman prediction."""

    def __init__(
        self,
        config: BallTrackerConfig | None = None,
        kalman_filter: ConstantVelocityKalmanFilter | None = None,
    ) -> None:
        self.config = config or BallTrackerConfig()
        self.kalman = kalman_filter or ConstantVelocityKalmanFilter()
        self._last_timestamp_s: float | None = None
        self._last_radius_px: float | None = None
        self._last_bbox: BoundingBox | None = None
        self._last_appearance_histogram: tuple[float, ...] | None = None
        self._last_confidence: float = 0.0
        self._missing_frames = 0

    def update(
        self,
        *,
        frame_index: int,
        timestamp_s: float,
        candidates: list[DetectionCandidate],
    ) -> TrackedState | None:
        """Update the track and return the state for this frame."""

        if not self.kalman.initialized:
            return self._initialize_from_candidates(candidates)

        dt_s = self._dt(timestamp_s)
        predicted = self.kalman.predict(dt_s)
        candidates = add_temporal_consistency_scores(
            candidates,
            reference_histogram=self._last_appearance_histogram,
            reference_radius_px=self._last_radius_px,
        )
        selected = select_best_candidate(
            candidates,
            predicted_center=predicted.position,
            predicted_radius_px=self._last_radius_px,
            config=self.config.association,
        )

        if selected is not None:
            corrected = self.kalman.correct(selected.resolved_center)
            self._missing_frames = 0
            self._last_timestamp_s = timestamp_s
            self._last_radius_px = selected.resolved_radius_px
            self._last_bbox = selected.bbox
            self._remember_appearance(selected)
            self._last_confidence = selected.confidence
            return _state_from_kalman(
                frame_index=frame_index,
                timestamp_s=timestamp_s,
                kalman_state=corrected,
                bbox=selected.bbox,
                radius_px=selected.resolved_radius_px,
                confidence=selected.confidence,
                status=TrackingStatus.DETECTED,
                source=selected.source,
            )

        self._missing_frames += 1
        self._last_timestamp_s = timestamp_s
        if self._missing_frames > self.config.max_missing_frames:
            reinitialized = self._reinitialize_if_confident(candidates)
            if reinitialized is not None:
                return reinitialized

        if self._missing_frames <= self.config.max_missing_frames:
            confidence = self._predicted_confidence()
            self._last_confidence = confidence
            predicted_bbox = _bbox_around(
                predicted.position,
                radius_px=self._last_radius_px or 1.0,
                fallback_bbox=self._last_bbox,
            )
            self._last_bbox = predicted_bbox
            return _state_from_kalman(
                frame_index=frame_index,
                timestamp_s=timestamp_s,
                kalman_state=predicted,
                bbox=predicted_bbox,
                radius_px=self._last_radius_px,
                confidence=confidence,
                status=TrackingStatus.PREDICTED,
                source="kalman",
            )

        lost_bbox = _bbox_around(
            predicted.position,
            radius_px=self._last_radius_px or 1.0,
            fallback_bbox=self._last_bbox,
        )
        self._last_bbox = lost_bbox
        self._last_confidence = 0.0
        return _state_from_kalman(
            frame_index=frame_index,
            timestamp_s=timestamp_s,
            kalman_state=predicted,
            bbox=lost_bbox,
            radius_px=self._last_radius_px,
            confidence=0.0,
            status=TrackingStatus.LOST,
            source="kalman",
        )

    def _reinitialize_if_confident(
        self,
        candidates: list[DetectionCandidate],
    ) -> TrackedState | None:
        if not candidates:
            return None

        selected = max(candidates, key=self._reinitialize_score)
        if selected.confidence < self.config.reinitialize_confidence:
            return None
        appearance_score = selected.attributes.get("appearance_consistency_score")
        if (
            self._last_appearance_histogram is not None
            and appearance_score is not None
            and appearance_score < self.config.min_reinitialize_appearance_score
        ):
            return None

        self.kalman.reset()
        return self._initialize_from_candidates([selected])

    def reset(self) -> None:
        """Reset tracker state."""

        self.__init__(config=self.config)

    def _initialize_from_candidates(
        self,
        candidates: list[DetectionCandidate],
    ) -> TrackedState | None:
        if not candidates:
            return None

        selected = max(candidates, key=lambda candidate: candidate.confidence)
        initialized = self.kalman.initialize(selected.resolved_center)
        self._last_timestamp_s = selected.timestamp_s
        self._last_radius_px = selected.resolved_radius_px
        self._last_bbox = selected.bbox
        self._remember_appearance(selected)
        self._last_confidence = selected.confidence
        self._missing_frames = 0

        return _state_from_kalman(
            frame_index=selected.frame_index,
            timestamp_s=selected.timestamp_s,
            kalman_state=initialized,
            bbox=selected.bbox,
            radius_px=selected.resolved_radius_px,
            confidence=selected.confidence,
            status=TrackingStatus.DETECTED,
            source=selected.source,
        )

    def _dt(self, timestamp_s: float) -> float:
        if self._last_timestamp_s is None:
            return 1.0
        return max(timestamp_s - self._last_timestamp_s, 1e-6)

    def _predicted_confidence(self) -> float:
        confidence = self._last_confidence * self.config.predicted_confidence_decay
        return max(0.0, min(1.0, confidence))

    def _remember_appearance(self, selected: DetectionCandidate) -> None:
        histogram = selected.attributes.get("appearance_hsv_histogram")
        if histogram:
            self._last_appearance_histogram = tuple(float(value) for value in histogram)

    def _reinitialize_score(self, candidate: DetectionCandidate) -> float:
        appearance_score = candidate.attributes.get("appearance_consistency_score")
        radius_score = candidate.attributes.get("radius_stability_score")
        score = candidate.confidence * 0.60
        total_weight = 0.60
        if appearance_score is not None:
            score += float(appearance_score) * 0.30
            total_weight += 0.30
        if radius_score is not None:
            score += float(radius_score) * 0.10
            total_weight += 0.10
        return score / total_weight


def _state_from_kalman(
    *,
    frame_index: int,
    timestamp_s: float,
    kalman_state: KalmanState,
    bbox: BoundingBox,
    radius_px: float | None,
    confidence: float,
    status: TrackingStatus,
    source: str,
) -> TrackedState:
    return TrackedState(
        frame_index=frame_index,
        timestamp_s=timestamp_s,
        center=kalman_state.position,
        bbox=bbox,
        velocity_px_s=kalman_state.velocity,
        radius_px=radius_px,
        confidence=confidence,
        status=status,
        source=source,
    )


def _bbox_around(
    center: Point2D,
    *,
    radius_px: float,
    fallback_bbox: BoundingBox | None,
) -> BoundingBox:
    if fallback_bbox is not None:
        width = fallback_bbox.width
        height = fallback_bbox.height
    else:
        width = radius_px * 2.0
        height = radius_px * 2.0

    return BoundingBox(
        x=center.x - width / 2.0,
        y=center.y - height / 2.0,
        width=width,
        height=height,
    )
