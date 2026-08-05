"""Small constant-velocity Kalman filter for image-space tracking."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ball_tracker.models import Point2D


@dataclass(frozen=True)
class KalmanState:
    """Current point and velocity estimate."""

    position: Point2D
    velocity: Point2D


class ConstantVelocityKalmanFilter:
    """Track 2D position with a constant-velocity motion model."""

    def __init__(
        self,
        *,
        process_noise: float = 8.0,
        measurement_noise: float = 36.0,
        initial_uncertainty: float = 100.0,
    ) -> None:
        self.process_noise = process_noise
        self.measurement_noise = measurement_noise
        self.initial_uncertainty = initial_uncertainty
        self._state: np.ndarray | None = None
        self._covariance: np.ndarray | None = None

    @property
    def initialized(self) -> bool:
        """Whether the filter has received an initial measurement."""

        return self._state is not None

    @property
    def state(self) -> KalmanState:
        """Return the current position and velocity estimate."""

        if self._state is None:
            raise RuntimeError("Kalman filter has not been initialized.")

        return KalmanState(
            position=Point2D(float(self._state[0]), float(self._state[1])),
            velocity=Point2D(float(self._state[2]), float(self._state[3])),
        )

    def initialize(self, position: Point2D) -> KalmanState:
        """Initialize the filter from a first position measurement."""

        self._state = np.array([position.x, position.y, 0.0, 0.0], dtype=np.float64)
        self._covariance = np.eye(4, dtype=np.float64) * self.initial_uncertainty
        return self.state

    def reset(self) -> None:
        """Clear filter state so tracking can restart from a new detection."""

        self._state = None
        self._covariance = None

    def predict(self, dt_s: float) -> KalmanState:
        """Advance the filter without a measurement."""

        self._require_initialized()
        dt_s = max(float(dt_s), 1e-6)
        transition = _transition_matrix(dt_s)
        process_noise = np.eye(4, dtype=np.float64) * self.process_noise

        self._state = transition @ self._state
        self._covariance = transition @ self._covariance @ transition.T + process_noise
        return self.state

    def correct(self, measurement: Point2D) -> KalmanState:
        """Correct the predicted state with a measured position."""

        self._require_initialized()
        observation = np.array([[measurement.x], [measurement.y]], dtype=np.float64)
        observation_matrix = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
        measurement_noise = np.eye(2, dtype=np.float64) * self.measurement_noise
        state_column = self._state.reshape(4, 1)

        innovation = observation - observation_matrix @ state_column
        innovation_covariance = (
            observation_matrix @ self._covariance @ observation_matrix.T + measurement_noise
        )
        kalman_gain = (
            self._covariance @ observation_matrix.T @ np.linalg.inv(innovation_covariance)
        )

        corrected = state_column + kalman_gain @ innovation
        identity = np.eye(4, dtype=np.float64)
        self._covariance = (identity - kalman_gain @ observation_matrix) @ self._covariance
        self._state = corrected.reshape(4)
        return self.state

    def _require_initialized(self) -> None:
        if self._state is None or self._covariance is None:
            raise RuntimeError("Kalman filter has not been initialized.")


def _transition_matrix(dt_s: float) -> np.ndarray:
    return np.array(
        [
            [1.0, 0.0, dt_s, 0.0],
            [0.0, 1.0, 0.0, dt_s],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
