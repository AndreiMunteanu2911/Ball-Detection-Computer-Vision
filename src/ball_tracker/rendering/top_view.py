"""Top-view map rendering."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ball_tracker.models import TrackedState, TrackingStatus
from ball_tracker.video_io import create_video_writer


@dataclass(frozen=True)
class TopViewRenderConfig:
    """Controls top-view map appearance."""

    frame_size: tuple[int, int] = (720, 720)
    margin_px: int = 70
    low_confidence_threshold: float = 0.35


@dataclass(frozen=True)
class TopViewRenderResult:
    """Result metadata for a top-view render."""

    mode: str
    frame_count: int
    path: Path | None = None


@dataclass(frozen=True)
class TopViewRenderContext:
    """Precomputed full-video bounds used to keep top-view scale fixed."""

    metric_max_abs_x: float | None = None
    metric_max_z: float | None = None
    relative_min_x: float | None = None
    relative_min_y: float | None = None
    relative_x_range: float | None = None
    relative_y_range: float | None = None


def render_top_view_frame(
    states: list[TrackedState],
    *,
    config: TopViewRenderConfig | None = None,
    context: TopViewRenderContext | None = None,
) -> tuple[np.ndarray, str]:
    """Render a top-view frame for the supplied trajectory history."""

    render_config = config or TopViewRenderConfig()
    width, height = render_config.frame_size
    canvas = np.full((height, width, 3), 245, dtype=np.uint8)
    metric_points = _metric_points(states)

    if metric_points:
        mode = "estimated_metric"
        _draw_metric_map(canvas, metric_points, render_config, context=context)
        _draw_label(canvas, "estimated top-view map (meters)", (18, 34))
    else:
        mode = "relative_image_space"
        relative_points = _relative_points(states, context=context)
        _draw_relative_map(canvas, relative_points, render_config)
        _draw_label(canvas, "relative image-space map", (18, 34))

    _draw_label(canvas, f"mode: {mode}", (18, height - 20))
    return canvas, mode


def generate_top_view_video(
    path: str | Path,
    states: list[TrackedState],
    *,
    fps: float,
    config: TopViewRenderConfig | None = None,
) -> TopViewRenderResult:
    """Write a top-view trajectory video from tracked states."""

    output_path = Path(path)
    render_config = config or TopViewRenderConfig()
    writer = create_video_writer(
        output_path,
        fps=fps,
        frame_size=render_config.frame_size,
    )
    mode = "relative_image_space"
    context = _top_view_context(states)
    try:
        if not states:
            frame, mode = render_top_view_frame([], config=render_config)
            writer.write(frame)
            return TopViewRenderResult(mode=mode, frame_count=1, path=output_path)

        for index in range(len(states)):
            frame, mode = render_top_view_frame(
                states[: index + 1],
                config=render_config,
                context=context,
            )
            writer.write(frame)
    finally:
        writer.release()

    return TopViewRenderResult(mode=mode, frame_count=max(1, len(states)), path=output_path)


def _draw_metric_map(
    canvas: np.ndarray,
    points: list[tuple[float, float, float]],
    config: TopViewRenderConfig,
    *,
    context: TopViewRenderContext | None,
) -> None:
    width = canvas.shape[1]
    height = canvas.shape[0]
    origin = (width // 2, height - config.margin_px)
    cv2.circle(canvas, origin, 8, (30, 30, 30), -1, cv2.LINE_AA)
    _draw_label(canvas, "camera", (origin[0] + 12, origin[1] - 8))

    max_abs_x = context.metric_max_abs_x if context is not None else None
    max_z = context.metric_max_z if context is not None else None
    if max_abs_x is None or max_z is None:
        xs = [x for x, _z, _confidence in points] + [0.0]
        zs = [z for _x, z, _confidence in points] + [0.0]
        max_abs_x = max(1.0, max(abs(value) for value in xs))
        max_z = max(1.0, max(zs))
    usable_width = width - 2 * config.margin_px
    usable_height = height - 2 * config.margin_px
    scale = min(usable_width / (2.0 * max_abs_x), usable_height / max_z)

    pixel_points = [
        (
            int(round(origin[0] + x_m * scale)),
            int(round(origin[1] - z_m * scale)),
            confidence,
        )
        for x_m, z_m, confidence in points
    ]
    _draw_path(canvas, pixel_points, config)


def _draw_relative_map(
    canvas: np.ndarray,
    points: list[tuple[float, float, float]],
    config: TopViewRenderConfig,
) -> None:
    if not points:
        _draw_label(canvas, "no trajectory data", (18, 68))
        return

    width = canvas.shape[1]
    height = canvas.shape[0]
    pixel_points = [
        (
            int(round(config.margin_px + x_norm * (width - 2 * config.margin_px))),
            int(round(config.margin_px + y_norm * (height - 2 * config.margin_px))),
            confidence,
        )
        for x_norm, y_norm, confidence in points
    ]
    _draw_path(canvas, pixel_points, config)


def _draw_path(
    canvas: np.ndarray,
    pixel_points: list[tuple[int, int, float]],
    config: TopViewRenderConfig,
) -> None:
    if not pixel_points:
        return

    for index in range(1, len(pixel_points)):
        previous = pixel_points[index - 1]
        current = pixel_points[index]
        color = _confidence_color(current[2], config)
        thickness = 2 if current[2] >= config.low_confidence_threshold else 1
        cv2.line(canvas, previous[:2], current[:2], color, thickness, cv2.LINE_AA)

    for x_px, y_px, confidence in pixel_points:
        color = _confidence_color(confidence, config)
        cv2.circle(canvas, (x_px, y_px), 4, color, -1, cv2.LINE_AA)


def _confidence_color(
    confidence: float,
    config: TopViewRenderConfig,
) -> tuple[int, int, int]:
    if confidence < config.low_confidence_threshold:
        return (0, 0, 220)
    return (40, 130, 40)


def _metric_points(states: list[TrackedState]) -> list[tuple[float, float, float]]:
    return [
        (state.metric.x_m, state.metric.z_m, state.metric.confidence)
        for state in states
        if state.metric is not None and state.status != TrackingStatus.LOST
    ]


def _relative_points(
    states: list[TrackedState],
    *,
    context: TopViewRenderContext | None,
) -> list[tuple[float, float, float]]:
    if not states:
        return []

    drawable_states = [state for state in states if state.status != TrackingStatus.LOST]
    if not drawable_states:
        return []

    if (
        context is not None
        and context.relative_min_x is not None
        and context.relative_min_y is not None
        and context.relative_x_range is not None
        and context.relative_y_range is not None
    ):
        min_x = context.relative_min_x
        min_y = context.relative_min_y
        x_range = context.relative_x_range
        y_range = context.relative_y_range
    else:
        x_values = [state.stabilized_center.x for state in drawable_states]
        y_values = [state.stabilized_center.y for state in drawable_states]
        min_x = min(x_values)
        min_y = min(y_values)
        x_range = max(1.0, max(x_values) - min_x)
        y_range = max(1.0, max(y_values) - min_y)
    return [
        (
            max(0.0, min(1.0, (state.stabilized_center.x - min_x) / x_range)),
            max(0.0, min(1.0, (state.stabilized_center.y - min_y) / y_range)),
            state.confidence,
        )
        for state in drawable_states
    ]


def _top_view_context(states: list[TrackedState]) -> TopViewRenderContext:
    metric_points = _metric_points(states)
    drawable_states = [state for state in states if state.status != TrackingStatus.LOST]

    metric_max_abs_x = None
    metric_max_z = None
    if metric_points:
        xs = [x for x, _z, _confidence in metric_points] + [0.0]
        zs = [z for _x, z, _confidence in metric_points] + [0.0]
        metric_max_abs_x = max(1.0, max(abs(value) for value in xs))
        metric_max_z = max(1.0, max(zs))

    if not drawable_states:
        return TopViewRenderContext(
            metric_max_abs_x=metric_max_abs_x,
            metric_max_z=metric_max_z,
        )

    x_values = [state.stabilized_center.x for state in drawable_states]
    y_values = [state.stabilized_center.y for state in drawable_states]
    min_x = min(x_values)
    min_y = min(y_values)
    return TopViewRenderContext(
        metric_max_abs_x=metric_max_abs_x,
        metric_max_z=metric_max_z,
        relative_min_x=min_x,
        relative_min_y=min_y,
        relative_x_range=max(1.0, max(x_values) - min_x),
        relative_y_range=max(1.0, max(y_values) - min_y),
    )


def _draw_label(canvas: np.ndarray, text: str, origin: tuple[int, int]) -> None:
    cv2.putText(
        canvas,
        text,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (40, 40, 40),
        1,
        cv2.LINE_AA,
    )
