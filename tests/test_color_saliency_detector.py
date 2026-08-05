import cv2
import numpy as np

from ball_tracker.detectors import ColorSaliencyDetector
from ball_tracker.video_io import VideoFrame


def test_color_saliency_prefers_small_compact_ball_over_large_saturated_region():
    frame = np.zeros((160, 240, 3), dtype=np.uint8)
    cv2.rectangle(frame, (110, 10), (150, 90), (0, 0, 220), thickness=-1)
    cv2.circle(frame, (70, 120), 9, (0, 0, 220), thickness=-1)

    candidates = ColorSaliencyDetector().detect(_frame(frame))

    assert candidates
    best = candidates[0]
    assert best.source == "color_saliency"
    assert abs(best.center.x - 70) <= 3
    assert abs(best.center.y - 120) <= 3


def test_color_saliency_does_not_require_red_hue():
    frame = np.zeros((160, 240, 3), dtype=np.uint8)
    cv2.circle(frame, (90, 100), 10, (220, 0, 0), thickness=-1)

    candidates = ColorSaliencyDetector().detect(_frame(frame))

    assert candidates
    assert abs(candidates[0].center.x - 90) <= 3
    assert abs(candidates[0].center.y - 100) <= 3


def _frame(image: np.ndarray) -> VideoFrame:
    return VideoFrame(index=0, time_s=0.0, image=image)
