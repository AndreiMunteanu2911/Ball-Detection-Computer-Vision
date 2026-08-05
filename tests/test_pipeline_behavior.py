import csv

import cv2
import numpy as np

from ball_tracker.config import DepthMode, load_config
from ball_tracker.depth import DepthMapResult
from ball_tracker.models import BoundingBox, DetectionCandidate, Point2D
from ball_tracker.pipeline import PipelineProgress, run_pipeline
from ball_tracker.video_io import create_video_writer


def test_pipeline_with_depth_disabled_writes_tracking_rows_and_detection_video(tmp_path):
    video_path = tmp_path / "input.avi"
    output_dir = tmp_path / "outputs"
    _write_synthetic_video(video_path)
    config = load_config(
        input_path=video_path,
        output_dir=output_dir,
        depth={"mode": DepthMode.NONE},
    )

    result = run_pipeline(config)

    assert result.processed_frames == 5
    assert result.tracked_states
    assert result.detection_video_written is True
    assert result.candidate_debug_video_written is True
    assert result.trajectory_video_written is True
    assert result.top_view_video_written is True
    assert result.tracking_csv_written is True
    assert result.tracking_xlsx_written is True
    rows = _read_csv(result.output_paths.csv)
    assert rows
    assert rows[0]["metric_method"] == "none"
    assert rows[0]["estimated_z_m"] == ""


def test_pipeline_with_fake_depth_estimator_writes_metric_coordinates(tmp_path):
    video_path = tmp_path / "input.avi"
    output_dir = tmp_path / "outputs"
    _write_synthetic_video(video_path)
    config = load_config(input_path=video_path, output_dir=output_dir)

    result = run_pipeline(config, depth_estimator=_FakeDepthEstimator(depth_m=4.0))

    rows = _read_csv(result.output_paths.csv)
    metric_rows = [row for row in rows if row["estimated_z_m"]]
    assert metric_rows
    assert float(metric_rows[0]["estimated_z_m"]) == 4.0
    assert metric_rows[0]["metric_method"] == "ai_metric_depth"


def test_pipeline_records_predicted_or_lost_states_when_detector_misses_frames(tmp_path):
    video_path = tmp_path / "input.avi"
    output_dir = tmp_path / "outputs"
    _write_synthetic_video(video_path, frame_count=4)
    config = load_config(
        input_path=video_path,
        output_dir=output_dir,
        depth={"mode": DepthMode.NONE},
    )
    detector = _IntermittentDetector()

    result = run_pipeline(config, detectors=[detector])

    statuses = [state.status.value for state in result.tracked_states]
    assert "detected" in statuses
    assert "predicted" in statuses or "lost" in statuses


def test_pipeline_reports_user_visible_progress(tmp_path):
    video_path = tmp_path / "input.avi"
    output_dir = tmp_path / "outputs"
    _write_synthetic_video(video_path, frame_count=3)
    config = load_config(
        input_path=video_path,
        output_dir=output_dir,
        depth={"mode": DepthMode.NONE},
    )
    progress_events: list[PipelineProgress] = []

    result = run_pipeline(config, progress_callback=progress_events.append)

    stages = [event.stage for event in progress_events]
    assert result.processed_frames == 3
    assert "opening_video" in stages
    assert stages.count("processing_frames") == 3
    assert "writing_exports" in stages
    assert stages[-1] == "complete"


class _FakeDepthEstimator:
    method = "fake_metric_depth"

    def __init__(self, depth_m: float) -> None:
        self.depth_m = depth_m

    def estimate(self, frame: np.ndarray) -> DepthMapResult:
        return DepthMapResult(
            depth_m=np.full(frame.shape[:2], self.depth_m, dtype=float),
            confidence=1.0,
            method=self.method,
        )


class _IntermittentDetector:
    def detect(self, frame):
        if frame.index in {0, 1}:
            return [
                DetectionCandidate(
                    frame_index=frame.index,
                    timestamp_s=frame.time_s,
                    bbox=BoundingBox(10 + frame.index * 10, 10, 10, 10),
                    center=Point2D(15 + frame.index * 10, 15),
                    radius_px=5,
                    confidence=0.9,
                    source="test",
                )
            ]
        return []


def _write_synthetic_video(
    path,
    *,
    frame_count: int = 5,
    fps: float = 10.0,
    frame_size: tuple[int, int] = (80, 60),
) -> None:
    writer = create_video_writer(path, fps=fps, frame_size=frame_size, fourcc="MJPG")
    width, height = frame_size
    for index in range(frame_count):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        cv2.circle(frame, (15 + index * 10, 30), 5, (255, 255, 255), thickness=-1)
        writer.write(frame)
    writer.release()


def _read_csv(path):
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))
