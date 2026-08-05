import cv2
import numpy as np
import pytest

from ball_tracker.detectors.motion import MotionDetector, MotionDetectorConfig
from ball_tracker.video_io import VideoFrame


def test_moving_circular_object_is_returned_as_high_confidence_candidate():
    previous_frame = _blank_frame()
    current_frame = _blank_frame()
    cv2.circle(current_frame, (50, 40), 8, (255, 255, 255), thickness=-1)

    detector = MotionDetector(MotionDetectorConfig(min_confidence=0.1))
    candidates = detector.detect_between(
        previous_frame,
        current_frame,
        frame_index=1,
        timestamp_s=0.1,
    )

    assert candidates
    best = candidates[0]
    assert best.confidence >= 0.5
    assert best.center is not None
    assert best.center.x == pytest.approx(50, abs=2)
    assert best.center.y == pytest.approx(40, abs=2)
    assert best.source == "motion"
    assert best.attributes["circularity_score"] > 0.7


def test_large_moving_rectangle_scores_lower_than_compact_circle():
    previous_frame = _blank_frame(width=180, height=100)
    current_frame = _blank_frame(width=180, height=100)
    cv2.circle(current_frame, (35, 50), 8, (255, 255, 255), thickness=-1)
    cv2.rectangle(current_frame, (90, 25), (160, 55), (255, 255, 255), thickness=-1)

    detector = MotionDetector(
        MotionDetectorConfig(
            min_confidence=0.01,
            min_area_px=20,
            max_area_ratio=0.5,
        )
    )
    candidates = detector.detect_between(
        previous_frame,
        current_frame,
        frame_index=1,
        timestamp_s=0.1,
    )

    circle = min(candidates, key=lambda candidate: abs(candidate.resolved_center.x - 35))
    rectangle = min(candidates, key=lambda candidate: abs(candidate.resolved_center.x - 125))

    assert circle.confidence > rectangle.confidence
    assert circle.attributes["aspect_score"] > rectangle.attributes["aspect_score"]
    assert circle.attributes["circularity_score"] > rectangle.attributes["circularity_score"]


def test_no_moving_object_emits_no_high_confidence_candidate():
    previous_frame = _blank_frame()
    current_frame = _blank_frame()

    detector = MotionDetector()
    candidates = detector.detect_between(
        previous_frame,
        current_frame,
        frame_index=1,
        timestamp_s=0.1,
    )

    assert candidates == []


def test_stateful_detector_uses_first_frame_as_background_context():
    first_frame = VideoFrame(index=0, time_s=0.0, image=_blank_frame())
    second_image = _blank_frame()
    cv2.circle(second_image, (40, 30), 7, (255, 255, 255), thickness=-1)
    second_frame = VideoFrame(index=1, time_s=0.1, image=second_image)

    detector = MotionDetector(MotionDetectorConfig(min_confidence=0.1))

    assert detector.detect(first_frame) == []
    candidates = detector.detect(second_frame)

    assert candidates
    assert candidates[0].frame_index == 1
    assert candidates[0].timestamp_s == 0.1


def _blank_frame(width: int = 100, height: int = 80) -> np.ndarray:
    return np.zeros((height, width, 3), dtype=np.uint8)
