import cv2
import numpy as np
import pytest

from ball_tracker.video_io import (
    VideoError,
    VideoReader,
    create_video_writer,
    read_video_metadata,
)


def test_video_metadata_reports_expected_size_frame_count_and_fps(tmp_path):
    video_path = tmp_path / "synthetic.avi"
    _write_synthetic_video(video_path, frame_count=5, fps=10.0, frame_size=(64, 48))

    metadata = read_video_metadata(video_path)

    assert metadata.frame_count == 5
    assert metadata.frame_size == (64, 48)
    assert metadata.fps == pytest.approx(10.0, rel=0.01)
    assert metadata.duration_s == pytest.approx(0.5, rel=0.01)


def test_frame_iteration_preserves_order_and_monotonic_timestamps(tmp_path):
    video_path = tmp_path / "synthetic.avi"
    _write_synthetic_video(video_path, frame_count=4, fps=20.0, frame_size=(32, 24))

    with VideoReader(video_path) as reader:
        frames = list(reader.frames())

    assert [frame.index for frame in frames] == [0, 1, 2, 3]
    assert [frame.image.shape[:2] for frame in frames] == [(24, 32)] * 4
    assert [frame.time_s for frame in frames] == sorted(frame.time_s for frame in frames)
    assert frames[1].time_s == pytest.approx(0.05)


def test_missing_video_path_reports_readable_error(tmp_path):
    missing_path = tmp_path / "missing.avi"

    with pytest.raises(VideoError, match="does not exist"):
        VideoReader(missing_path)


def test_video_writer_creates_parent_directory_and_accepts_frames(tmp_path):
    output_path = tmp_path / "nested" / "out.avi"
    frame = np.zeros((24, 32, 3), dtype=np.uint8)

    writer = create_video_writer(
        output_path,
        fps=12.0,
        frame_size=(32, 24),
        fourcc="MJPG",
    )
    writer.write(frame)
    writer.release()

    metadata = read_video_metadata(output_path)
    assert metadata.frame_count >= 1
    assert metadata.frame_size == (32, 24)


def _write_synthetic_video(
    path,
    *,
    frame_count: int,
    fps: float,
    frame_size: tuple[int, int],
) -> None:
    writer = create_video_writer(path, fps=fps, frame_size=frame_size, fourcc="MJPG")
    width, height = frame_size

    for index in range(frame_count):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        center = (8 + index * 2, height // 2)
        cv2.circle(frame, center, 4, (0, 0, 255), thickness=-1)
        writer.write(frame)

    writer.release()

