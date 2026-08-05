"""Depth estimator contracts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class DepthMapResult:
    """Depth map produced for one RGB frame."""

    depth_m: np.ndarray | None
    confidence: float
    method: str
    status: str = "ok"

    @property
    def available(self) -> bool:
        """Whether a usable depth map is present."""

        return self.depth_m is not None


@dataclass(frozen=True)
class DepthEstimate:
    """Sampled depth value for one tracked object."""

    depth_m: float | None
    confidence: float
    method: str
    status: str
    sample_count: int = 0

    @property
    def available(self) -> bool:
        """Whether a valid scalar depth estimate exists."""

        return self.depth_m is not None


class DepthEstimator(Protocol):
    """Protocol implemented by depth backends."""

    @property
    def method(self) -> str:
        """Short method identifier written to output metadata."""

    def estimate(self, frame: np.ndarray) -> DepthMapResult:
        """Estimate a depth map for a BGR frame."""

