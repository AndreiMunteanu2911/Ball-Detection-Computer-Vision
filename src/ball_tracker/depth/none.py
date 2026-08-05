"""No-depth implementation for low-resource and deterministic runs."""

from __future__ import annotations

import numpy as np

from ball_tracker.depth.base import DepthMapResult


class NoDepthEstimator:
    """Depth estimator that intentionally produces no metric depth."""

    method = "none"

    def estimate(self, frame: np.ndarray) -> DepthMapResult:
        """Return an unavailable result while preserving pipeline continuity."""

        return DepthMapResult(
            depth_m=None,
            confidence=0.0,
            method=self.method,
            status="disabled",
        )

