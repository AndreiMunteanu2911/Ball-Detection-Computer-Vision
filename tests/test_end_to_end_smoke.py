import csv
import json
from pathlib import Path

import numpy as np

from ball_tracker.cli import main
from ball_tracker.config import DepthMode, load_config
from ball_tracker.depth import DepthMapResult
from ball_tracker.models import DetectionCandidate
from ball_tracker.pipeline import run_pipeline
from tests.fixtures.synthetic_video import bbox_around, write_moving_ball_video


def test_smoke_pipeline_with_test_doubles_creates_challenge_artifacts(tmp_path):
    video_path = tmp_path / "synthetic_input.avi"
    output_dir = tmp_path / "outputs"
    centers = write_moving_ball_video(video_path)
    config = load_config(
        input_path=video_path,
        output_dir=output_dir,
        output={
            "detection_video_name": "detection_overlay.avi",
            "trajectory_video_name": "trajectory_overlay.avi",
            "top_view_video_name": "top_view_estimated.avi",
        },
    )

    result = run_pipeline(
        config,
        detectors=[_KnownPathDetector(centers)],
        depth_estimator=_ConstantDepthEstimator(depth_m=3.5),
    )

    assert result.detection_video_written is True
    assert result.candidate_debug_video_written is True
    assert result.trajectory_video_written is True
    assert result.top_view_video_written is True
    assert result.tracking_csv_written is True
    assert result.tracking_xlsx_written is True
    assert result.output_paths.metadata.exists()
    assert result.processed_frames == len(centers)

    rows = _read_csv(result.output_paths.csv)
    assert len(rows) == len(centers)
    assert any(row["estimated_z_m"] for row in rows)

    metadata = json.loads(result.output_paths.metadata.read_text(encoding="utf-8"))
    assert metadata["outputs"]["detection_video"].endswith("detection_overlay.avi")
    assert metadata["outputs"]["tracking_csv"].endswith("tracking_data.csv")
    assert metadata["top_view_mode"] == "estimated_metric"


def test_cli_smoke_path_creates_detection_csv_and_manifest_metadata(tmp_path):
    video_path = tmp_path / "synthetic_input.avi"
    output_dir = tmp_path / "outputs"
    write_moving_ball_video(video_path)

    exit_code = main(
        [
            "--input",
            str(video_path),
            "--output-dir",
            str(output_dir),
            "--depth-mode",
            "none",
        ]
    )

    assert exit_code == 0
    assert (output_dir / "detection_overlay.mp4").exists()
    assert (output_dir / "debug_candidates.mp4").exists()
    assert (output_dir / "tracking_data.csv").exists()
    assert (output_dir / "run_metadata.json").exists()


def test_smoke_pipeline_without_depth_model_still_completes_2d_tracking(tmp_path):
    video_path = tmp_path / "synthetic_input.avi"
    output_dir = tmp_path / "outputs"
    centers = write_moving_ball_video(video_path)
    config = load_config(
        input_path=video_path,
        output_dir=output_dir,
        depth={"mode": DepthMode.NONE},
        output={
            "detection_video_name": "detection_overlay.avi",
            "trajectory_video_name": "trajectory_overlay.avi",
            "top_view_video_name": "top_view_estimated.avi",
        },
    )

    result = run_pipeline(config, detectors=[_KnownPathDetector(centers)])

    assert result.processed_frames == len(centers)
    assert result.tracked_states
    assert all(state.metric is None for state in result.tracked_states)

    rows = _read_csv(result.output_paths.csv)
    assert rows
    assert {row["metric_method"] for row in rows} == {"none"}
    assert all(row["estimated_distance_m"] == "" for row in rows)

    metadata = json.loads(result.output_paths.metadata.read_text(encoding="utf-8"))
    assert metadata["depth_mode"] == "none"
    assert metadata["top_view_mode"] == "relative_image_space"


def test_output_manifest_documents_every_default_deliverable():
    manifest = _manifest_text()

    expected = {
        "detection_overlay.mp4": "detection",
        "debug_candidates.mp4": "diagnostic",
        "trajectory_overlay.mp4": "trajectory",
        "top_view_estimated.mp4": "top-view",
        "tracking_data.csv": "tabular",
        "tracking_data.xlsx": "spreadsheet",
        "run_metadata.json": "metadata",
    }
    for path, description_term in expected.items():
        assert path in manifest
        assert description_term in manifest.lower()


class _KnownPathDetector:
    def __init__(self, centers):
        self.centers = centers

    def detect(self, frame):
        center = self.centers[frame.index]
        radius_px = 5.0
        return [
            DetectionCandidate(
                frame_index=frame.index,
                timestamp_s=frame.time_s,
                bbox=bbox_around(center, radius_px),
                center=center,
                radius_px=radius_px,
                confidence=0.95,
                source="synthetic_known_path",
            )
        ]


class _ConstantDepthEstimator:
    method = "fake_metric_depth"

    def __init__(self, depth_m: float) -> None:
        self.depth_m = depth_m

    def estimate(self, frame: np.ndarray) -> DepthMapResult:
        return DepthMapResult(
            depth_m=np.full(frame.shape[:2], self.depth_m, dtype=float),
            confidence=0.9,
            method=self.method,
        )


def _read_csv(path):
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _manifest_text() -> str:
    manifest_path = Path(__file__).resolve().parents[1] / "docs" / "output_manifest.md"
    return manifest_path.read_text(encoding="utf-8")
