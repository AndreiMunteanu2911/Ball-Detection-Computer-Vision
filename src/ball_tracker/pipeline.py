"""Pipeline orchestration."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Protocol

from ball_tracker.config import AppConfig, DepthMode
from ball_tracker.context import SceneContextValidator
from ball_tracker.depth import (
    DepthEstimator,
    NoDepthEstimator,
    create_metric_depth_estimator,
    estimate_intrinsics_from_horizontal_fov,
    project_pixel_to_camera,
    sample_depth_for_state,
)
from ball_tracker.depth.metric_depth import MetricDepthError, MetricDepthUnavailableError
from ball_tracker.detectors import MotionDetector, rank_candidates
from ball_tracker.models import DetectionCandidate, TrackedState
from ball_tracker.paths import OutputPaths, ensure_output_dir, resolve_output_paths
from ball_tracker.rendering import TrajectoryOverlay, draw_detection_overlay
from ball_tracker.tracking import BallTracker
from ball_tracker.video_io import VideoFrame, VideoMetadata, VideoReader, create_video_writer


class Detector(Protocol):
    """Minimal detector contract consumed by the pipeline."""

    def detect(self, frame: VideoFrame) -> list[DetectionCandidate]:
        """Return candidates for one frame."""


@dataclass(frozen=True)
class PipelineResult:
    """Summary of one pipeline run."""

    input_path: Path
    output_paths: OutputPaths
    metadata: VideoMetadata
    tracked_states: list[TrackedState]
    processed_frames: int
    detection_video_written: bool
    trajectory_video_written: bool
    tracking_csv_written: bool
    depth_failures: int = 0


class BallTrackingPipeline:
    """Wire video IO, detection, tracking, depth, and validation."""

    def __init__(
        self,
        config: AppConfig,
        *,
        detectors: list[Detector] | None = None,
        tracker: BallTracker | None = None,
        depth_estimator: DepthEstimator | None = None,
        validator: SceneContextValidator | None = None,
    ) -> None:
        self.config = config
        self.detectors = detectors if detectors is not None else [MotionDetector()]
        self.tracker = tracker or BallTracker()
        self.depth_estimator = depth_estimator or _depth_estimator_from_config(config)
        self.validator = validator or SceneContextValidator()

    def run(self) -> PipelineResult:
        """Execute the pipeline on the configured input video."""

        output_paths = resolve_output_paths(self.config)
        ensure_output_dir(output_paths.output_dir)
        states: list[TrackedState] = []
        rows: list[dict] = []
        depth_failures = 0

        with VideoReader(self.config.input_path) as reader:
            metadata = reader.metadata
            intrinsics = estimate_intrinsics_from_horizontal_fov(
                width=metadata.width,
                height=metadata.height,
                horizontal_fov_deg=self.config.depth.estimated_horizontal_fov_deg,
            )
            writer = create_video_writer(
                output_paths.detection_video,
                fps=metadata.fps,
                frame_size=metadata.frame_size,
            )
            trajectory_writer = create_video_writer(
                output_paths.trajectory_video,
                fps=metadata.fps,
                frame_size=metadata.frame_size,
            )
            trajectory_overlay = TrajectoryOverlay()

            try:
                processed_frames = 0
                for frame in reader.frames():
                    processed_frames += 1
                    candidates = self._detect(frame)
                    state = self.tracker.update(
                        frame_index=frame.index,
                        timestamp_s=frame.time_s,
                        candidates=candidates,
                    )
                    if state is not None:
                        state, failed_depth = self._attach_metric_estimate(
                            frame=frame,
                            state=state,
                            candidates=candidates,
                            intrinsics=intrinsics,
                        )
                        depth_failures += int(failed_depth)
                        states.append(state)
                        rows.append(state.to_export_row())

                    writer.write(draw_detection_overlay(frame.image, state))
                    trajectory_writer.write(trajectory_overlay.draw(frame.image, state))
            finally:
                writer.release()
                trajectory_writer.release()

        _write_tracking_csv(output_paths.csv, rows)
        _write_run_metadata(
            output_paths.metadata,
            result={
                "input_path": str(self.config.input_path),
                "processed_frames": processed_frames,
                "tracked_frames": len(states),
                "depth_mode": self.config.depth.mode.value,
                "depth_method": self.depth_estimator.method,
                "depth_failures": depth_failures,
                "outputs": {
                    "detection_video": str(output_paths.detection_video),
                    "trajectory_video": str(output_paths.trajectory_video),
                    "tracking_csv": str(output_paths.csv),
                },
            },
        )

        return PipelineResult(
            input_path=self.config.input_path,
            output_paths=output_paths,
            metadata=metadata,
            tracked_states=states,
            processed_frames=processed_frames,
            detection_video_written=output_paths.detection_video.exists(),
            trajectory_video_written=output_paths.trajectory_video.exists(),
            tracking_csv_written=output_paths.csv.exists(),
            depth_failures=depth_failures,
        )

    def _detect(self, frame: VideoFrame) -> list[DetectionCandidate]:
        candidates: list[DetectionCandidate] = []
        for detector in self.detectors:
            candidates.extend(detector.detect(frame))
        return rank_candidates(candidates)

    def _attach_metric_estimate(
        self,
        *,
        frame: VideoFrame,
        state: TrackedState,
        candidates: list[DetectionCandidate],
        intrinsics,
    ) -> tuple[TrackedState, bool]:
        if self.config.depth.mode == DepthMode.NONE:
            return state, False
        if frame.index % self.config.depth.frame_stride != 0:
            return state, False

        try:
            depth_result = self.depth_estimator.estimate(frame.image)
        except MetricDepthError:
            if self.config.depth.strict:
                raise
            return state, True

        depth_sample = sample_depth_for_state(
            depth_result,
            state,
            candidate=_candidate_for_state(candidates, state),
        )
        if not depth_sample.available or depth_sample.depth_m is None:
            validation = self.validator.validate(state, None)
            return replace(state, metric=validation.metric), False

        metric = project_pixel_to_camera(
            state.center,
            depth_m=depth_sample.depth_m,
            intrinsics=intrinsics,
            confidence=depth_sample.confidence,
            validation_status=depth_sample.status,
        )
        validation = self.validator.validate(state, metric)
        return replace(state, metric=validation.metric), False


def run_pipeline(
    config: AppConfig,
    *,
    detectors: list[Detector] | None = None,
    tracker: BallTracker | None = None,
    depth_estimator: DepthEstimator | None = None,
    validator: SceneContextValidator | None = None,
) -> PipelineResult:
    """Convenience wrapper for one pipeline run."""

    return BallTrackingPipeline(
        config,
        detectors=detectors,
        tracker=tracker,
        depth_estimator=depth_estimator,
        validator=validator,
    ).run()


def _depth_estimator_from_config(config: AppConfig) -> DepthEstimator:
    if config.depth.mode == DepthMode.NONE:
        return NoDepthEstimator()

    try:
        estimator = create_metric_depth_estimator(required=False)
    except MetricDepthUnavailableError:
        estimator = None

    if estimator is None:
        if config.depth.strict:
            raise MetricDepthUnavailableError(
                "Metric depth is configured as strict, but no backend is available."
            )
        return NoDepthEstimator()

    return estimator


def _candidate_for_state(
    candidates: list[DetectionCandidate],
    state: TrackedState,
) -> DetectionCandidate | None:
    if not candidates:
        return None

    return min(
        candidates,
        key=lambda candidate: (
            abs(candidate.resolved_center.x - state.center.x)
            + abs(candidate.resolved_center.y - state.center.y)
        ),
    )


def _write_tracking_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else list(_empty_tracking_row().keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_run_metadata(path: Path, result: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")


def _empty_tracking_row() -> dict:
    return {
        "frame": None,
        "time_s": None,
        "x_px": None,
        "y_px": None,
        "radius_px": None,
        "bbox_x": None,
        "bbox_y": None,
        "bbox_w": None,
        "bbox_h": None,
        "tracking_status": None,
        "tracking_confidence": None,
        "estimated_x_m": None,
        "estimated_y_m": None,
        "estimated_z_m": None,
        "estimated_distance_m": None,
        "depth_confidence": None,
        "metric_method": None,
        "validation_status": None,
    }
