"""Camera intrinsics and pixel-to-camera projection."""

from __future__ import annotations

from dataclasses import dataclass
from math import radians, tan

from ball_tracker.models import MetricEstimate, MetricMethod, Point2D


@dataclass(frozen=True)
class CameraIntrinsics:
    """Pinhole camera intrinsics in pixel units."""

    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    source: str = "estimated_from_fov"

    def __post_init__(self) -> None:
        if self.fx <= 0 or self.fy <= 0:
            raise ValueError("Camera focal lengths must be positive.")
        if self.width <= 0 or self.height <= 0:
            raise ValueError("Camera dimensions must be positive.")


def estimate_intrinsics_from_horizontal_fov(
    *,
    width: int,
    height: int,
    horizontal_fov_deg: float,
) -> CameraIntrinsics:
    """Estimate pinhole intrinsics from image size and horizontal FOV."""

    if not 1.0 < horizontal_fov_deg < 179.0:
        raise ValueError("horizontal_fov_deg must be between 1 and 179 degrees.")

    fx = width / (2.0 * tan(radians(horizontal_fov_deg) / 2.0))
    fy = fx
    return CameraIntrinsics(
        fx=fx,
        fy=fy,
        cx=(width - 1) / 2.0,
        cy=(height - 1) / 2.0,
        width=width,
        height=height,
        source="estimated_from_horizontal_fov",
    )


def project_pixel_to_camera(
    point: Point2D,
    *,
    depth_m: float,
    intrinsics: CameraIntrinsics,
    confidence: float,
    validation_status: str = "unvalidated",
) -> MetricEstimate:
    """Project an image pixel and scalar depth into camera-relative XYZ meters."""

    if depth_m <= 0:
        raise ValueError("depth_m must be positive.")

    z_m = float(depth_m)
    x_m = (point.x - intrinsics.cx) * z_m / intrinsics.fx
    y_m = (point.y - intrinsics.cy) * z_m / intrinsics.fy
    return MetricEstimate(
        x_m=x_m,
        y_m=y_m,
        z_m=z_m,
        confidence=confidence,
        method=MetricMethod.AI_METRIC_DEPTH,
        validation_status=validation_status,
    )

