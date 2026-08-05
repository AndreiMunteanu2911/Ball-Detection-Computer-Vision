"""Appearance descriptors and candidate fusion helpers."""

from __future__ import annotations

from dataclasses import dataclass, replace

import cv2
import numpy as np

from ball_tracker.models import DetectionCandidate, combine_confidences


@dataclass(frozen=True)
class AppearanceDescriptor:
    """Simple color and texture summary for a candidate region."""

    mean_bgr: tuple[float, float, float]
    mean_hsv: tuple[float, float, float]
    hsv_histogram: tuple[float, ...]
    brightness_std: float
    pixel_count: int


@dataclass(frozen=True)
class CandidateFusionConfig:
    """Weights used to rank candidates across detector signals."""

    base_confidence_weight: float = 0.35
    compactness_weight: float = 0.25
    motion_weight: float = 0.20
    appearance_weight: float = 0.20


def describe_candidate_appearance(
    frame: np.ndarray,
    candidate: DetectionCandidate,
) -> AppearanceDescriptor:
    """Describe candidate appearance without assuming a required color."""

    pixels = _candidate_pixels(frame, candidate)
    if pixels.size == 0:
        return AppearanceDescriptor(
            mean_bgr=(0.0, 0.0, 0.0),
            mean_hsv=(0.0, 0.0, 0.0),
            hsv_histogram=(),
            brightness_std=0.0,
            pixel_count=0,
        )

    hsv_pixels = cv2.cvtColor(pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
    mean_bgr = tuple(float(value) for value in pixels.mean(axis=0))
    mean_hsv = tuple(float(value) for value in hsv_pixels.mean(axis=0))
    histogram = _hsv_histogram(hsv_pixels)
    brightness_std = float(hsv_pixels[:, 2].std())

    return AppearanceDescriptor(
        mean_bgr=mean_bgr,
        mean_hsv=mean_hsv,
        hsv_histogram=histogram,
        brightness_std=brightness_std,
        pixel_count=int(pixels.shape[0]),
    )


def enrich_candidate_with_appearance(
    frame: np.ndarray,
    candidate: DetectionCandidate,
) -> DetectionCandidate:
    """Attach appearance metadata to a candidate as a soft future signal."""

    descriptor = describe_candidate_appearance(frame, candidate)
    attributes = {
        **candidate.attributes,
        "appearance_mean_bgr": descriptor.mean_bgr,
        "appearance_mean_hsv": descriptor.mean_hsv,
        "appearance_hsv_histogram": descriptor.hsv_histogram,
        "appearance_brightness_std": descriptor.brightness_std,
        "appearance_pixel_count": descriptor.pixel_count,
    }
    return replace(candidate, attributes=attributes)


def appearance_similarity_score(
    candidate: DetectionCandidate,
    reference_histogram: tuple[float, ...] | None,
) -> float | None:
    """Score whether a candidate looks like the tracked object over time."""

    candidate_histogram = candidate.attributes.get("appearance_hsv_histogram")
    if not candidate_histogram or not reference_histogram:
        return None
    if len(candidate_histogram) != len(reference_histogram):
        return None

    candidate_values = np.asarray(candidate_histogram, dtype=float)
    reference_values = np.asarray(reference_histogram, dtype=float)
    if candidate_values.sum() <= 0 or reference_values.sum() <= 0:
        return None

    intersection = float(np.minimum(candidate_values, reference_values).sum())
    return max(0.0, min(1.0, intersection))


def radius_stability_score(
    candidate: DetectionCandidate,
    reference_radius_px: float | None,
) -> float | None:
    """Score whether a candidate radius is stable relative to the track."""

    if reference_radius_px is None or reference_radius_px <= 0:
        return None

    ratio = candidate.resolved_radius_px / reference_radius_px
    compact_ratio = min(ratio, 1.0 / ratio)
    return max(0.0, min(1.0, float(compact_ratio)))


def add_temporal_consistency_scores(
    candidates: list[DetectionCandidate],
    *,
    reference_histogram: tuple[float, ...] | None,
    reference_radius_px: float | None,
) -> list[DetectionCandidate]:
    """Attach appearance and radius consistency scores to candidates."""

    scored: list[DetectionCandidate] = []
    for candidate in candidates:
        appearance_score = appearance_similarity_score(candidate, reference_histogram)
        radius_score = radius_stability_score(candidate, reference_radius_px)
        attributes = dict(candidate.attributes)
        if appearance_score is not None:
            attributes["appearance_consistency_score"] = appearance_score
        if radius_score is not None:
            attributes["radius_stability_score"] = radius_score
        scored.append(replace(candidate, attributes=attributes))
    return scored


def rank_candidates(
    candidates: list[DetectionCandidate],
    *,
    config: CandidateFusionConfig | None = None,
) -> list[DetectionCandidate]:
    """Rank candidates using base, shape, motion, and optional appearance signals."""

    fusion_config = config or CandidateFusionConfig()
    ranked = [_with_fused_confidence(candidate, fusion_config) for candidate in candidates]
    return sorted(ranked, key=lambda candidate: candidate.confidence, reverse=True)


def _candidate_pixels(frame: np.ndarray, candidate: DetectionCandidate) -> np.ndarray:
    x0 = max(0, int(round(candidate.bbox.x)))
    y0 = max(0, int(round(candidate.bbox.y)))
    x1 = min(frame.shape[1], int(round(candidate.bbox.x + candidate.bbox.width)))
    y1 = min(frame.shape[0], int(round(candidate.bbox.y + candidate.bbox.height)))

    if x1 <= x0 or y1 <= y0:
        return np.empty((0, 3), dtype=frame.dtype)

    crop = frame[y0:y1, x0:x1]
    if candidate.mask is None:
        return crop.reshape(-1, 3)

    mask_crop = candidate.mask[y0:y1, x0:x1]
    if mask_crop.shape[:2] != crop.shape[:2]:
        return crop.reshape(-1, 3)

    return crop[mask_crop > 0]


def _hsv_histogram(hsv_pixels: np.ndarray) -> tuple[float, ...]:
    salient_mask = (hsv_pixels[:, 1] >= 40) & (hsv_pixels[:, 2] >= 30)
    if int(np.count_nonzero(salient_mask)) >= max(8, int(0.1 * len(hsv_pixels))):
        hsv_pixels = hsv_pixels[salient_mask]

    histogram, _edges = np.histogramdd(
        hsv_pixels[:, :2].astype(float),
        bins=(12, 6),
        range=((0, 180), (0, 256)),
    )
    total = float(histogram.sum())
    if total <= 0:
        return ()
    normalized = (histogram / total).reshape(-1)
    return tuple(float(value) for value in normalized)


def _with_fused_confidence(
    candidate: DetectionCandidate,
    config: CandidateFusionConfig,
) -> DetectionCandidate:
    compactness_score = combine_confidences(
        candidate.attributes.get("aspect_score"),
        candidate.attributes.get("circularity_score"),
        candidate.attributes.get("fill_score"),
    )
    appearance_score = candidate.attributes.get("appearance_score")
    if appearance_score is None:
        appearance_score = candidate.attributes.get("appearance_consistency_score")
    motion_score = candidate.attributes.get("motion_score")

    fused_confidence = (
        candidate.confidence * config.base_confidence_weight
        + compactness_score * config.compactness_weight
        + float(motion_score or 0.0) * config.motion_weight
        + float(appearance_score or 0.0) * config.appearance_weight
    )
    total_weight = (
        config.base_confidence_weight
        + config.compactness_weight
        + (config.motion_weight if motion_score is not None else 0.0)
        + (config.appearance_weight if appearance_score is not None else 0.0)
    )
    fused_confidence = fused_confidence / total_weight if total_weight else candidate.confidence
    fused_confidence = max(0.0, min(1.0, fused_confidence))

    return replace(
        candidate,
        confidence=fused_confidence,
        attributes={
            **candidate.attributes,
            "fused_confidence": fused_confidence,
            "compactness_fusion_score": compactness_score,
            "motion_fusion_score": motion_score,
        },
    )
