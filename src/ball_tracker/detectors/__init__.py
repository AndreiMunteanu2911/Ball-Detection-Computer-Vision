"""Detection components."""

from ball_tracker.detectors.base import BallDetector
from ball_tracker.detectors.motion import MotionDetector, MotionDetectorConfig

__all__ = ["BallDetector", "MotionDetector", "MotionDetectorConfig"]

