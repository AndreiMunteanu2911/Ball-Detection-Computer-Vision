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
    smoothing_alpha: float = 0.35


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


@dataclass(frozen=True)
class TopViewPoint:
    """One drawable top-view path point."""

    x: float
    y: float
    confidence: float
    frame_index: int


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
        _draw_metric_map(
            canvas,
            _smooth_top_view_points(metric_points, alpha=render_config.smoothing_alpha),
            render_config,
            context=context,
        )
        _draw_label(canvas, "estimated top-view map (meters)", (18, 34))
    else:
        mode = "relative_image_space"
        relative_points = _relative_path_points(
            states,
            context=context,
            alpha=render_config.smoothing_alpha,
        )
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
    points: list[TopViewPoint],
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
        xs = [point.x for point in points] + [0.0]
        zs = [point.y for point in points] + [0.0]
        max_abs_x = max(1.0, max(abs(value) for value in xs))
        max_z = max(1.0, max(zs))
    usable_width = width - 2 * config.margin_px
    usable_height = height - 2 * config.margin_px
    scale = min(usable_width / (2.0 * max_abs_x), usable_height / max_z)

    pixel_points = [
        TopViewPoint(
            x=int(round(origin[0] + point.x * scale)),
            y=int(round(origin[1] - point.y * scale)),
            confidence=point.confidence,
            frame_index=point.frame_index,
        )
        for point in points
    ]
    _draw_path(canvas, pixel_points, config)


def _draw_relative_map(
    canvas: np.ndarray,
    points: list[TopViewPoint],
    config: TopViewRenderConfig,
) -> None:
    if not points:
        _draw_label(canvas, "no trajectory data", (18, 68))
        return

    width = canvas.shape[1]
    height = canvas.shape[0]
    pixel_points = [
        TopViewPoint(
            x=int(round(config.margin_px + point.x * (width - 2 * config.margin_px))),
            y=int(round(config.margin_px + point.y * (height - 2 * config.margin_px))),
            confidence=point.confidence,
            frame_index=point.frame_index,
        )
        for point in points
    ]
    _draw_path(canvas, pixel_points, config)


def _draw_path(
    canvas: np.ndarray,
    pixel_points: list[TopViewPoint],
    config: TopViewRenderConfig,
) -> None:
    if not pixel_points:
        return

    for index in range(1, len(pixel_points)):
        previous = pixel_points[index - 1]
        current = pixel_points[index]
        if current.frame_index != previous.frame_index + 1:
            continue

        color = _confidence_color(current.confidence, config)
        thickness = 2 if current.confidence >= config.low_confidence_threshold else 1
        cv2.line(
            canvas,
            (int(round(previous.x)), int(round(previous.y))),
            (int(round(current.x)), int(round(current.y))),
            color,
            thickness,
            cv2.LINE_AA,
        )

    for point in pixel_points:
        color = _confidence_color(point.confidence, config)
        center = (int(round(point.x)), int(round(point.y)))
        cv2.circle(canvas, center, 4, color, -1, cv2.LINE_AA)


def _confidence_color(
    confidence: float,
    config: TopViewRenderConfig,
) -> tuple[int, int, int]:
    if confidence < config.low_confidence_threshold:
        return (0, 0, 220)
    return (40, 130, 40)


def _metric_points(states: list[TrackedState]) -> list[TopViewPoint]:
    return [
        TopViewPoint(
            x=state.metric.x_m,
            y=state.metric.z_m,
            confidence=state.metric.confidence,
            frame_index=state.frame_index,
        )
        for state in states
        if state.metric is not None and state.status != TrackingStatus.LOST
    ]


def _relative_points(
    states: list[TrackedState],
    *,
    context: TopViewRenderContext | None,
) -> list[tuple[float, float, float]]:
    return [
        (point.x, point.y, point.confidence)
        for point in _relative_path_points(states, context=context, alpha=0.35)
    ]


def _relative_path_points(
    states: list[TrackedState],
    *,
    context: TopViewRenderContext | None,
    alpha: float,
) -> list[TopViewPoint]:
    if not states:
        return []

    source_points = _relative_source_points(states, alpha=alpha)
    if not source_points:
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
        x_values = [point.x for point in source_points]
        y_values = [point.y for point in source_points]
        min_x = min(x_values)
        min_y = min(y_values)
        x_range = max(1.0, max(x_values) - min_x)
        y_range = max(1.0, max(y_values) - min_y)
    return [
        TopViewPoint(
            x=max(0.0, min(1.0, (point.x - min_x) / x_range)),
            y=max(0.0, min(1.0, (point.y - min_y) / y_range)),
            confidence=point.confidence,
            frame_index=point.frame_index,
        )
        for point in source_points
    ]


def _top_view_context(states: list[TrackedState]) -> TopViewRenderContext:
    metric_points = _smooth_top_view_points(_metric_points(states), alpha=0.35)
    relative_points = _relative_source_points(states, alpha=0.35)

    metric_max_abs_x = None
    metric_max_z = None
    if metric_points:
        xs = [point.x for point in metric_points] + [0.0]
        zs = [point.y for point in metric_points] + [0.0]
        metric_max_abs_x = max(1.0, max(abs(value) for value in xs))
        metric_max_z = max(1.0, max(zs))

    if not relative_points:
        return TopViewRenderContext(
            metric_max_abs_x=metric_max_abs_x,
            metric_max_z=metric_max_z,
        )

    x_values = [point.x for point in relative_points]
    y_values = [point.y for point in relative_points]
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


def _relative_source_points(states: list[TrackedState], *, alpha: float) -> list[TopViewPoint]:
    points = [
        TopViewPoint(
            x=state.stabilized_center.x,
            y=state.stabilized_center.y,
            confidence=state.confidence,
            frame_index=state.frame_index,
        )
        for state in states
        if state.status != TrackingStatus.LOST
    ]
    return _smooth_top_view_points(points, alpha=alpha)


def _smooth_top_view_points(
    points: list[TopViewPoint],
    *,
    alpha: float,
) -> list[TopViewPoint]:
    if len(points) < 3:
        return points

    neighbor_weight = (1.0 - alpha) / 2.0
    smoothed = []
    for index, point in enumerate(points):
        if index == 0 or index == len(points) - 1:
            smoothed.append(point)
            continue

        previous = points[index - 1]
        current = point
        next_point = points[index + 1]
        if (
            current.frame_index != previous.frame_index + 1
            or next_point.frame_index != current.frame_index + 1
        ):
            smoothed.append(point)
            continue

        smoothed.append(
            TopViewPoint(
                x=neighbor_weight * previous.x
                + alpha * current.x
                + neighbor_weight * next_point.x,
                y=neighbor_weight * previous.y
                + alpha * current.y
                + neighbor_weight * next_point.y,
                confidence=current.confidence,
                frame_index=current.frame_index,
            )
        )
    return smoothed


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
