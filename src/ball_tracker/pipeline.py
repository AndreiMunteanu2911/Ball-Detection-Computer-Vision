"""Pipeline orchestration."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Protocol

from ball_tracker.camera_motion import CameraMotionEstimator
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
from ball_tracker.detectors import (
    CircleBlobDetector,
    ColorSaliencyDetector,
    MotionDetector,
    enrich_candidate_with_appearance,
    rank_candidates,
)
from ball_tracker.export import export_tracking_csv, export_tracking_xlsx
from ball_tracker.models import DetectionCandidate, TrackedState
from ball_tracker.paths import OutputPaths, ensure_output_dir, resolve_output_paths
from ball_tracker.rendering import (
    TrajectoryOverlay,
    draw_candidate_debug_overlay,
    draw_detection_overlay,
    generate_top_view_video,
)
from ball_tracker.tracking import BallTracker, StabilizedPredictionProjector
from ball_tracker.video_io import VideoFrame, VideoMetadata, VideoReader, create_video_writer


class Detector(Protocol):
    """Minimal detector contract consumed by the pipeline."""

    def detect(self, frame: VideoFrame) -> list[DetectionCandidate]:
        """Return candidates for one frame."""


@dataclass(frozen=True)
class PipelineProgress:
    """Progress update emitted by a pipeline run."""

    stage: str
    message: str
    current: int | None = None
    total: int | None = None


ProgressCallback = Callable[[PipelineProgress], None]


@dataclass(frozen=True)
class PipelineResult:
    """Summary of one pipeline run."""

    input_path: Path
    output_paths: OutputPaths
    metadata: VideoMetadata
    tracked_states: list[TrackedState]
    processed_frames: int
    detection_video_written: bool
    candidate_debug_video_written: bool
    trajectory_video_written: bool
    top_view_video_written: bool
    tracking_csv_written: bool
    tracking_xlsx_written: bool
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
        progress_callback: ProgressCallback | None = None,
        camera_motion_estimator: CameraMotionEstimator | None = None,
    ) -> None:
        self.config = config
        self.detectors = detectors if detectors is not None else [
            ColorSaliencyDetector(),
            CircleBlobDetector(),
            MotionDetector(),
        ]
        self.tracker = tracker or BallTracker()
        self.depth_estimator = depth_estimator or _depth_estimator_from_config(config)
        self.validator = validator or SceneContextValidator()
        self.progress_callback = progress_callback
        self.camera_motion_estimator = camera_motion_estimator or CameraMotionEstimator()
        self.stabilized_prediction_projector = StabilizedPredictionProjector()

    def run(self) -> PipelineResult:
        """Execute the pipeline on the configured input video."""

        self._emit_progress("initializing", "Preparing output paths")
        output_paths = resolve_output_paths(self.config)
        ensure_output_dir(output_paths.output_dir)
        states: list[TrackedState] = []
        depth_failures = 0
        self.stabilized_prediction_projector.reset()

        self._emit_progress("opening_video", "Opening input video")
        with VideoReader(self.config.input_path) as reader:
            metadata = reader.metadata
            total_frames = metadata.frame_count if metadata.frame_count > 0 else None
            self._emit_progress(
                "opening_video",
                f"Opened video: {metadata.width}x{metadata.height} at {metadata.fps:.2f} FPS",
                current=0,
                total=total_frames,
            )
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
            debug_writer = create_video_writer(
                output_paths.candidate_debug_video,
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
                    camera_motion = self.camera_motion_estimator.update(frame.image)
                    self._emit_progress(
                        "processing_frames",
                        f"Processing frame {processed_frames}",
                        current=processed_frames,
                        total=total_frames,
                    )
                    candidates = self._detect(frame)
                    state = self.tracker.update(
                        frame_index=frame.index,
                        timestamp_s=frame.time_s,
                        candidates=candidates,
                    )
                    if state is not None:
                        state = replace(
                            state,
                            camera_offset_px=camera_motion.offset_px,
                            image_to_reference_transform=(
                                camera_motion.image_to_reference_transform
                            ),
                        )
                        state = self.stabilized_prediction_projector.apply(state)
                        state, failed_depth = self._attach_metric_estimate(
                            frame=frame,
                            state=state,
                            candidates=candidates,
                            intrinsics=intrinsics,
                        )
                        depth_failures += int(failed_depth)
                        states.append(state)

                    debug_writer.write(draw_candidate_debug_overlay(frame.image, candidates))
                    writer.write(draw_detection_overlay(frame.image, state))
                    trajectory_writer.write(trajectory_overlay.draw(frame.image, state))
            finally:
                writer.release()
                debug_writer.release()
                trajectory_writer.release()

        self._emit_progress("writing_exports", "Writing CSV and XLSX tracking data")
        export_tracking_csv(output_paths.csv, states)
        export_tracking_xlsx(output_paths.xlsx, states)
        self._emit_progress("writing_top_view", "Rendering top-view trajectory")
        top_view_result = generate_top_view_video(
            output_paths.top_view_video,
            states,
            fps=metadata.fps,
        )
        self._emit_progress("writing_metadata", "Writing run metadata")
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
                    "candidate_debug_video": str(output_paths.candidate_debug_video),
                    "trajectory_video": str(output_paths.trajectory_video),
                    "top_view_video": str(output_paths.top_view_video),
                    "tracking_csv": str(output_paths.csv),
                    "tracking_xlsx": str(output_paths.xlsx),
                },
                "top_view_mode": top_view_result.mode,
            },
        )
        self._emit_progress(
            "complete",
            f"Complete: processed {processed_frames} frames",
            current=processed_frames,
            total=total_frames,
        )

        return PipelineResult(
            input_path=self.config.input_path,
            output_paths=output_paths,
            metadata=metadata,
            tracked_states=states,
            processed_frames=processed_frames,
            detection_video_written=output_paths.detection_video.exists(),
            candidate_debug_video_written=output_paths.candidate_debug_video.exists(),
            trajectory_video_written=output_paths.trajectory_video.exists(),
            top_view_video_written=output_paths.top_view_video.exists(),
            tracking_csv_written=output_paths.csv.exists(),
            tracking_xlsx_written=output_paths.xlsx.exists(),
            depth_failures=depth_failures,
        )

    def _emit_progress(
        self,
        stage: str,
        message: str,
        *,
        current: int | None = None,
        total: int | None = None,
    ) -> None:
        if self.progress_callback is None:
            return
        self.progress_callback(
            PipelineProgress(
                stage=stage,
                message=message,
                current=current,
                total=total,
            )
        )

    def _detect(self, frame: VideoFrame) -> list[DetectionCandidate]:
        candidates: list[DetectionCandidate] = []
        for detector in self.detectors:
            candidates.extend(detector.detect(frame))
        candidates = [
            enrich_candidate_with_appearance(frame.image, candidate) for candidate in candidates
        ]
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
            state.stabilized_center,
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
    progress_callback: ProgressCallback | None = None,
    camera_motion_estimator: CameraMotionEstimator | None = None,
) -> PipelineResult:
    """Convenience wrapper for one pipeline run."""

    return BallTrackingPipeline(
        config,
        detectors=detectors,
        tracker=tracker,
        depth_estimator=depth_estimator,
        validator=validator,
        progress_callback=progress_callback,
        camera_motion_estimator=camera_motion_estimator,
    ).run()


def _depth_estimator_from_config(config: AppConfig) -> DepthEstimator:
    if config.depth.mode == DepthMode.NONE:
        return NoDepthEstimator()

    try:
        estimator = create_metric_depth_estimator(
            preferred_backend=config.depth.backend,
            checkpoint_path=config.depth.checkpoint_path,
            encoder=config.depth.encoder,
            dataset=config.depth.dataset,
            max_depth_m=config.depth.max_depth_m,
            device=config.depth.device,
            required=False,
        )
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


def _write_run_metadata(path: Path, result: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
