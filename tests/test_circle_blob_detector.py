import cv2
import numpy as np
import pytest

from ball_tracker.detectors.circle_blob import CircleBlobDetector, CircleBlobDetectorConfig
from ball_tracker.video_io import VideoFrame


def test_round_low_saturation_ball_can_be_detected_without_color_assumption():
    image = np.zeros((90, 120, 3), dtype=np.uint8)
    image[:] = (45, 45, 45)
    cv2.circle(image, (45, 50), 9, (220, 220, 220), thickness=-1)

    candidates = CircleBlobDetector(
        CircleBlobDetectorConfig(min_confidence=0.1, min_area_px=15, max_radius_ratio=0.2)
    ).detect(_frame(image))

    assert candidates
    best = candidates[0]
    assert best.source == "circle_blob"
    assert best.center is not None
    assert best.center.x == pytest.approx(45, abs=3)
    assert best.center.y == pytest.approx(50, abs=3)
    assert best.attributes["circularity_score"] > 0.6


def test_tall_shape_is_not_ranked_as_a_strong_round_blob():
    image = np.zeros((90, 140, 3), dtype=np.uint8)
    image[:] = (45, 45, 45)
    cv2.circle(image, (35, 45), 8, (220, 220, 220), thickness=-1)
    cv2.rectangle(image, (90, 20), (105, 75), (220, 220, 220), thickness=-1)

    candidates = CircleBlobDetector(
        CircleBlobDetectorConfig(min_confidence=0.05, min_area_px=15, max_radius_ratio=0.5)
    ).detect(_frame(image))

    circle = min(candidates, key=lambda candidate: abs(candidate.resolved_center.x - 35))
    rectangle = min(candidates, key=lambda candidate: abs(candidate.resolved_center.x - 97))

    assert circle.confidence > rectangle.confidence
    assert circle.attributes["aspect_score"] > rectangle.attributes["aspect_score"]


def _frame(image: np.ndarray) -> VideoFrame:
    return VideoFrame(index=1, time_s=0.1, image=image)
