"""Path helpers for output artifacts."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ball_tracker.config import AppConfig


@dataclass(frozen=True)
class OutputPaths:
    """Resolved paths for generated challenge artifacts."""

    output_dir: Path
    detection_video: Path
    candidate_debug_video: Path
    trajectory_video: Path
    top_view_video: Path
    csv: Path
    xlsx: Path
    metadata: Path


def resolve_output_paths(config: AppConfig) -> OutputPaths:
    """Resolve configured output names under the configured output directory."""

    output_dir = config.output_dir
    return OutputPaths(
        output_dir=output_dir,
        detection_video=output_dir / config.output.detection_video_name,
        candidate_debug_video=output_dir / "debug_candidates.mp4",
        trajectory_video=output_dir / config.output.trajectory_video_name,
        top_view_video=output_dir / config.output.top_view_video_name,
        csv=output_dir / config.output.csv_name,
        xlsx=output_dir / config.output.xlsx_name,
        metadata=output_dir / config.output.metadata_name,
    )


def ensure_output_dir(path: Path) -> None:
    """Create an output directory when the pipeline is ready to write artifacts."""

    path.mkdir(parents=True, exist_ok=True)
