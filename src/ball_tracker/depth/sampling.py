"""Depth sampling around tracked ball states."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ball_tracker.depth.base import DepthEstimate, DepthMapResult
from ball_tracker.models import DetectionCandidate, TrackedState


@dataclass(frozen=True)
class DepthSample:
    """Internal valid depth sample collection."""

    values_m: np.ndarray
    source: str

    @property
    def count(self) -> int:
        """Number of valid sample values."""

        return int(self.values_m.size)


@dataclass(frozen=True)
class DepthSamplingConfig:
    """Controls robust depth sampling around a tracked ball."""

    patch_radius_px: int = 4
    min_valid_samples: int = 3
    min_depth_m: float = 0.05
    max_depth_m: float = 100.0
    outlier_percentile_low: float = 10.0
    outlier_percentile_high: float = 90.0


def sample_depth_for_state(
    depth_result: DepthMapResult,
    state: TrackedState,
    *,
    candidate: DetectionCandidate | None = None,
    config: DepthSamplingConfig | None = None,
) -> DepthEstimate:
    """Sample robust scalar depth for a tracked ball state."""

    sampling_config = config or DepthSamplingConfig()
    if depth_result.depth_m is None:
        return DepthEstimate(
            depth_m=None,
            confidence=0.0,
            method=depth_result.method,
            status=depth_result.status,
        )

    depth_map = np.asarray(depth_result.depth_m, dtype=np.float64)
    if depth_map.ndim != 2:
        return DepthEstimate(
            depth_m=None,
            confidence=0.0,
            method=depth_result.method,
            status="invalid_depth_map_shape",
        )

    sample = _sample_from_mask(depth_map, candidate, sampling_config)
    if sample.count < sampling_config.min_valid_samples:
        sample = _sample_from_patch(depth_map, state, sampling_config)

    if sample.count < sampling_config.min_valid_samples:
        return DepthEstimate(
            depth_m=None,
            confidence=0.0,
            method=depth_result.method,
            status="insufficient_valid_depth",
            sample_count=sample.count,
        )

    filtered_values = _reject_outliers(sample.values_m, sampling_config)
    if filtered_values.size < sampling_config.min_valid_samples:
        filtered_values = sample.values_m

    depth_m = float(np.median(filtered_values))
    local_consistency = _local_consistency_score(filtered_values)
    confidence = depth_result.confidence * local_consistency

    return DepthEstimate(
        depth_m=depth_m,
        confidence=max(0.0, min(1.0, confidence)),
        method=depth_result.method,
        status=f"sampled_from_{sample.source}",
        sample_count=int(filtered_values.size),
    )


def _sample_from_mask(
    depth_map: np.ndarray,
    candidate: DetectionCandidate | None,
    config: DepthSamplingConfig,
) -> DepthSample:
    if candidate is None or candidate.mask is None:
        return DepthSample(values_m=np.array([], dtype=np.float64), source="mask")
    if candidate.mask.shape[:2] != depth_map.shape[:2]:
        return DepthSample(values_m=np.array([], dtype=np.float64), source="mask")

    values = depth_map[candidate.mask > 0]
    return DepthSample(values_m=_valid_depth_values(values, config), source="mask")


def _sample_from_patch(
    depth_map: np.ndarray,
    state: TrackedState,
    config: DepthSamplingConfig,
) -> DepthSample:
    radius = max(1, int(config.patch_radius_px))
    center_x = int(round(state.center.x))
    center_y = int(round(state.center.y))
    y0 = max(0, center_y - radius)
    y1 = min(depth_map.shape[0], center_y + radius + 1)
    x0 = max(0, center_x - radius)
    x1 = min(depth_map.shape[1], center_x + radius + 1)

    if x1 <= x0 or y1 <= y0:
        return DepthSample(values_m=np.array([], dtype=np.float64), source="patch")

    return DepthSample(
        values_m=_valid_depth_values(depth_map[y0:y1, x0:x1], config),
        source="patch",
    )


def _valid_depth_values(values: np.ndarray, config: DepthSamplingConfig) -> np.ndarray:
    flattened = np.asarray(values, dtype=np.float64).reshape(-1)
    valid = flattened[np.isfinite(flattened)]
    return valid[(valid >= config.min_depth_m) & (valid <= config.max_depth_m)]


def _reject_outliers(values: np.ndarray, config: DepthSamplingConfig) -> np.ndarray:
    if values.size == 0:
        return values

    low = np.percentile(values, config.outlier_percentile_low)
    high = np.percentile(values, config.outlier_percentile_high)
    return values[(values >= low) & (values <= high)]


def _local_consistency_score(values: np.ndarray) -> float:
    if values.size <= 1:
        return 0.5

    median = float(np.median(values))
    if median <= 0:
        return 0.0

    relative_spread = float(np.median(np.abs(values - median))) / median
    return max(0.0, min(1.0, 1.0 - relative_spread))

