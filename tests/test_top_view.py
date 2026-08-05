import numpy as np

from ball_tracker.models import (
    BoundingBox,
    MetricEstimate,
    Point2D,
    TrackedState,
    TrackingStatus,
)
from ball_tracker.rendering.top_view import (
    TopViewPoint,
    _relative_points,
    _smooth_top_view_points,
    _top_view_context,
    TopViewRenderConfig,
    generate_top_view_video,
    render_top_view_frame,
)
from ball_tracker.video_io import read_video_metadata


def test_metric_top_view_draws_camera_origin_and_ball_path():
    states = [
        _state(Point2D(10, 10), metric=_metric(x_m=0.0, z_m=1.0), frame_index=0),
        _state(Point2D(20, 10), metric=_metric(x_m=0.5, z_m=2.0), frame_index=1),
        _state(Point2D(30, 10), metric=_metric(x_m=1.0, z_m=3.0), frame_index=2),
    ]

    frame, mode = render_top_view_frame(
        states,
        config=TopViewRenderConfig(frame_size=(320, 320)),
    )

    assert mode == "estimated_metric"
    assert frame.shape == (320, 320, 3)
    assert np.count_nonzero(frame != 245) > 0


def test_low_confidence_metric_segments_are_visually_distinguishable():
    high_confidence_states = [
        _state(Point2D(10, 10), metric=_metric(x_m=0.0, z_m=1.0, confidence=0.9)),
        _state(Point2D(20, 10), metric=_metric(x_m=1.0, z_m=2.0, confidence=0.9)),
    ]
    low_confidence_states = [
        _state(Point2D(10, 10), metric=_metric(x_m=0.0, z_m=1.0, confidence=0.9)),
        _state(Point2D(20, 10), metric=_metric(x_m=1.0, z_m=2.0, confidence=0.1)),
    ]

    high_frame, _mode = render_top_view_frame(
        high_confidence_states,
        config=TopViewRenderConfig(frame_size=(320, 320)),
    )
    low_frame, _mode = render_top_view_frame(
        low_confidence_states,
        config=TopViewRenderConfig(frame_size=(320, 320)),
    )

    assert not np.array_equal(high_frame, low_frame)
    assert np.count_nonzero(low_frame[:, :, 2] > low_frame[:, :, 1]) > 0


def test_no_metric_data_renders_relative_map_with_clear_mode():
    states = [
        _state(Point2D(10, 20), metric=None, frame_index=0),
        _state(Point2D(30, 40), metric=None, frame_index=1),
    ]

    frame, mode = render_top_view_frame(
        states,
        config=TopViewRenderConfig(frame_size=(320, 320)),
    )

    assert mode == "relative_image_space"
    assert frame.shape == (320, 320, 3)
    assert np.count_nonzero(frame != 245) > 0


def test_relative_top_view_uses_full_trajectory_bounds_from_the_start():
    states = [
        _state(Point2D(10, 20), metric=None, frame_index=0),
        _state(Point2D(11, 20), metric=None, frame_index=1),
        _state(Point2D(110, 20), metric=None, frame_index=2),
    ]

    dynamic_early_points = _relative_points(states[:2], context=None)
    fixed_early_points = _relative_points(states[:2], context=_top_view_context(states))

    assert dynamic_early_points[1][0] == 1.0
    assert fixed_early_points[1][0] < 0.05


def test_top_view_breaks_path_across_lost_gap():
    states = [
        _state(Point2D(10, 120), metric=None, frame_index=0),
        _state(
            Point2D(110, 120),
            metric=None,
            frame_index=1,
            status=TrackingStatus.LOST,
        ),
        _state(Point2D(210, 120), metric=None, frame_index=2),
    ]

    frame, mode = render_top_view_frame(
        states,
        config=TopViewRenderConfig(frame_size=(320, 320), margin_px=70),
    )

    assert mode == "relative_image_space"
    assert _is_background_near(frame, 160, 70)


def test_top_view_smoothing_damps_single_frame_wiggle():
    points = [
        TopViewPoint(10, 20, 0.8, frame_index=0),
        TopViewPoint(20, 40, 0.8, frame_index=1),
        TopViewPoint(30, 20, 0.8, frame_index=2),
    ]

    smoothed = _smooth_top_view_points(points, alpha=0.5)

    assert smoothed[1].y < points[1].y
    assert smoothed[0] == points[0]
    assert smoothed[2] == points[2]


def test_top_view_video_is_written_for_metric_trajectory(tmp_path):
    output_path = tmp_path / "top_view.avi"
    states = [
        _state(Point2D(10, 10), metric=_metric(x_m=0.0, z_m=1.0), frame_index=0),
        _state(Point2D(20, 10), metric=_metric(x_m=0.5, z_m=2.0), frame_index=1),
    ]

    result = generate_top_view_video(
        output_path,
        states,
        fps=10,
        config=TopViewRenderConfig(frame_size=(320, 320)),
    )

    metadata = read_video_metadata(output_path)
    assert result.mode == "estimated_metric"
    assert result.frame_count == 2
    assert metadata.frame_count >= 1
    assert metadata.frame_size == (320, 320)


def _state(
    center: Point2D,
    *,
    metric: MetricEstimate | None,
    frame_index: int = 0,
    status: TrackingStatus = TrackingStatus.DETECTED,
) -> TrackedState:
    return TrackedState(
        frame_index=frame_index,
        timestamp_s=frame_index * 0.1,
        center=center,
        bbox=BoundingBox(center.x - 5, center.y - 5, 10, 10),
        radius_px=5,
        confidence=0.8,
        status=status,
        metric=metric,
    )


def _metric(
    *,
    x_m: float,
    z_m: float,
    confidence: float = 0.8,
) -> MetricEstimate:
    return MetricEstimate(
        x_m=x_m,
        y_m=0.0,
        z_m=z_m,
        confidence=confidence,
        validation_status="temporally_consistent",
    )


def _is_background_near(
    frame: np.ndarray,
    x: int,
    y: int,
    *,
    radius: int = 2,
) -> bool:
    patch = frame[y - radius : y + radius + 1, x - radius : x + radius + 1]
    return bool(np.all(patch == 245))
