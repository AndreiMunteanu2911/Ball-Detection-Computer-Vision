"""Synthetic video builders for end-to-end smoke tests."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ball_tracker.models import BoundingBox, Point2D
from ball_tracker.video_io import create_video_writer


def write_moving_ball_video(
    path: str | Path,
    *,
    frame_count: int = 8,
    fps: float = 10.0,
    frame_size: tuple[int, int] = (96, 72),
    radius_px: int = 5,
) -> list[Point2D]:
    """Write a small deterministic video and return expected ball centers."""

    output_path = Path(path)
    writer = create_video_writer(output_path, fps=fps, frame_size=frame_size, fourcc="MJPG")
    width, height = frame_size
    centers: list[Point2D] = []

    for index in range(frame_count):
        x = min(width - radius_px - 2, 14 + index * 8)
        y = height // 2 + ((index % 3) - 1)
        centers.append(Point2D(float(x), float(y)))

        frame = np.zeros((height, width, 3), dtype=np.uint8)
        cv2.circle(frame, (x, y), radius_px, (255, 255, 255), thickness=-1)
        writer.write(frame)

    writer.release()
    return centers


def bbox_around(center: Point2D, radius_px: float) -> BoundingBox:
    """Create a square bbox around a synthetic ball center."""

    diameter = radius_px * 2.0
    return BoundingBox(
        x=center.x - radius_px,
        y=center.y - radius_px,
        width=diameter,
        height=diameter,
    )
