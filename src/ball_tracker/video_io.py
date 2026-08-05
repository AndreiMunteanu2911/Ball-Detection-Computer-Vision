"""Video input and output helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np


class VideoError(RuntimeError):
    """Raised when video files cannot be read or written."""


@dataclass(frozen=True)
class VideoMetadata:
    """Basic properties of a video stream."""

    path: Path
    frame_count: int
    fps: float
    width: int
    height: int

    @property
    def duration_s(self) -> float:
        """Video duration in seconds."""

        return self.frame_count / self.fps

    @property
    def frame_size(self) -> tuple[int, int]:
        """Frame size as `(width, height)`, matching OpenCV writer order."""

        return (self.width, self.height)


@dataclass(frozen=True)
class VideoFrame:
    """A decoded frame with stable timing information."""

    index: int
    time_s: float
    image: np.ndarray


class VideoReader:
    """Read video frames while preserving index and timestamp metadata."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._capture: cv2.VideoCapture | None = None
        self.metadata = self._open()

    def __enter__(self) -> VideoReader:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __iter__(self) -> Iterator[VideoFrame]:
        return self.frames()

    def frames(self) -> Iterator[VideoFrame]:
        """Yield decoded frames with monotonically increasing timestamps."""

        capture = self._require_capture()
        frame_index = 0

        while True:
            ok, frame = capture.read()
            if not ok:
                break

            yield VideoFrame(
                index=frame_index,
                time_s=frame_index / self.metadata.fps,
                image=frame,
            )
            frame_index += 1

    def close(self) -> None:
        """Release the underlying OpenCV capture."""

        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def _open(self) -> VideoMetadata:
        if not self.path.exists():
            raise VideoError(f"Video file does not exist: {self.path}")

        capture = cv2.VideoCapture(str(self.path))
        if not capture.isOpened():
            capture.release()
            raise VideoError(f"Could not open video file: {self.path}")

        self._capture = capture
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        frame_count = int(round(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
        width = int(round(capture.get(cv2.CAP_PROP_FRAME_WIDTH)))
        height = int(round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))

        if fps <= 0:
            self.close()
            raise VideoError(f"Video reports invalid FPS: {self.path}")
        if frame_count < 0 or width <= 0 or height <= 0:
            self.close()
            raise VideoError(f"Video reports invalid metadata: {self.path}")

        return VideoMetadata(
            path=self.path,
            frame_count=frame_count,
            fps=fps,
            width=width,
            height=height,
        )

    def _require_capture(self) -> cv2.VideoCapture:
        if self._capture is None:
            raise VideoError("VideoReader is closed.")
        return self._capture


def read_video_metadata(path: str | Path) -> VideoMetadata:
    """Read video metadata without exposing the capture object."""

    with VideoReader(path) as reader:
        return reader.metadata


def create_video_writer(
    path: str | Path,
    *,
    fps: float,
    frame_size: tuple[int, int],
    fourcc: str = "mp4v",
) -> cv2.VideoWriter:
    """Create an OpenCV video writer for generated challenge videos."""

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    width, height = frame_size

    if fps <= 0:
        raise VideoError("Output video FPS must be positive.")
    if width <= 0 or height <= 0:
        raise VideoError("Output video frame size must be positive.")
    if len(fourcc) != 4:
        raise VideoError("Output video fourcc must contain exactly four characters.")

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*fourcc),
        fps,
        (int(width), int(height)),
    )
    if not writer.isOpened():
        writer.release()
        raise VideoError(f"Could not create output video: {output_path}")

    return writer

