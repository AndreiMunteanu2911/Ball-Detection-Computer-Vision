"""CSV export for challenge tracking data."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable

from ball_tracker.models import TrackedState


TRACKING_COLUMNS = [
    "frame",
    "time_s",
    "x_px",
    "y_px",
    "stabilized_x_px",
    "stabilized_y_px",
    "camera_offset_x_px",
    "camera_offset_y_px",
    "velocity_x_px_s",
    "velocity_y_px_s",
    "speed_px_s",
    "acceleration_x_px_s2",
    "acceleration_y_px_s2",
    "acceleration_px_s2",
    "radius_px",
    "bbox_x",
    "bbox_y",
    "bbox_w",
    "bbox_h",
    "tracking_status",
    "tracking_confidence",
    "estimated_x_m",
    "estimated_y_m",
    "estimated_z_m",
    "estimated_distance_m",
    "depth_confidence",
    "metric_method",
    "validation_status",
]


def export_tracking_csv(path: str | Path, states: Iterable[TrackedState]) -> None:
    """Write tracked states to a CSV file with the challenge schema."""

    rows = [_ordered_row(state.to_export_row()) for state in states]
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=TRACKING_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def _ordered_row(row: dict) -> dict:
    return {column: row.get(column) for column in TRACKING_COLUMNS}
