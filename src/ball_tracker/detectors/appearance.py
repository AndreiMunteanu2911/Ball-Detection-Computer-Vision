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
            brightness_std=0.0,
            pixel_count=0,
        )

    hsv_pixels = cv2.cvtColor(pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
    mean_bgr = tuple(float(value) for value in pixels.mean(axis=0))
    mean_hsv = tuple(float(value) for value in hsv_pixels.mean(axis=0))
    brightness_std = float(hsv_pixels[:, 2].std())

    return AppearanceDescriptor(
        mean_bgr=mean_bgr,
        mean_hsv=mean_hsv,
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
        "appearance_brightness_std": descriptor.brightness_std,
        "appearance_pixel_count": descriptor.pixel_count,
    }
    return replace(candidate, attributes=attributes)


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
