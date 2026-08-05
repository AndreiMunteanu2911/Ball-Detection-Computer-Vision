"""Candidate association for temporal tracking."""

from __future__ import annotations

from dataclasses import dataclass
from math import hypot

from ball_tracker.models import DetectionCandidate, Point2D


@dataclass(frozen=True)
class CandidateAssociationConfig:
    """Controls how detections are matched to tracker predictions."""

    max_distance_px: float = 80.0
    distance_weight: float = 0.45
    confidence_weight: float = 0.25
    size_weight: float = 0.15
    appearance_weight: float = 0.15
    min_score: float = 0.42
    min_candidate_confidence_when_known: float = 0.45
    min_appearance_score_when_known: float = 0.15
    min_radius_stability_when_known: float = 0.35


def select_best_candidate(
    candidates: list[DetectionCandidate],
    *,
    predicted_center: Point2D,
    predicted_radius_px: float | None = None,
    config: CandidateAssociationConfig | None = None,
) -> DetectionCandidate | None:
    """Select the candidate most consistent with the tracker prediction."""

    association_config = config or CandidateAssociationConfig()
    scored = [
        (
            _association_score(
                candidate,
                predicted_center=predicted_center,
                predicted_radius_px=predicted_radius_px,
                config=association_config,
            ),
            candidate,
        )
        for candidate in candidates
    ]
    valid = [
        (score, candidate)
        for score, candidate in scored
        if score >= association_config.min_score
    ]
    if not valid:
        return None

    return max(valid, key=lambda item: item[0])[1]


def _association_score(
    candidate: DetectionCandidate,
    *,
    predicted_center: Point2D,
    predicted_radius_px: float | None,
    config: CandidateAssociationConfig,
) -> float:
    if candidate.confidence < config.min_candidate_confidence_when_known:
        return 0.0

    distance = hypot(
        candidate.resolved_center.x - predicted_center.x,
        candidate.resolved_center.y - predicted_center.y,
    )
    if distance > config.max_distance_px:
        return 0.0

    distance_score = 1.0 - distance / config.max_distance_px
    size_score = candidate.attributes.get("radius_stability_score")
    if size_score is None:
        size_score = _size_consistency_score(candidate, predicted_radius_px)
    elif size_score < config.min_radius_stability_when_known:
        return 0.0
    appearance_score = candidate.attributes.get("appearance_consistency_score")
    if (
        appearance_score is not None
        and appearance_score < config.min_appearance_score_when_known
    ):
        return 0.0

    score = (
        distance_score * config.distance_weight
        + candidate.confidence * config.confidence_weight
        + float(size_score) * config.size_weight
    )
    total_weight = config.distance_weight + config.confidence_weight + config.size_weight
    if appearance_score is not None:
        score += float(appearance_score) * config.appearance_weight
        total_weight += config.appearance_weight

    return score / total_weight if total_weight else 0.0


def _size_consistency_score(
    candidate: DetectionCandidate,
    predicted_radius_px: float | None,
) -> float:
    if predicted_radius_px is None or predicted_radius_px <= 0:
        return 0.5

    ratio = candidate.resolved_radius_px / predicted_radius_px
    compact_ratio = min(ratio, 1.0 / ratio)
    return max(0.0, min(1.0, compact_ratio))
