"""Application configuration and validation."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import yaml

DEFAULT_INPUT_PATH = Path("rgb.avi")
DEFAULT_OUTPUT_DIR = Path("outputs")


class ConfigError(ValueError):
    """Raised when configuration values are invalid."""


class DepthMode(str, Enum):
    """Supported depth-estimation modes."""

    NONE = "none"
    AI_METRIC_DEPTH_ESTIMATE = "ai_metric_depth_estimate"


@dataclass(frozen=True)
class TrackingConfig:
    """Controls generic 2D candidate selection and temporal tracking."""

    min_tracking_confidence: float = 0.35
    max_missing_frames: int = 8
    use_motion_candidates: bool = True
    use_optional_ml_detector: bool = True


@dataclass(frozen=True)
class DepthConfig:
    """Controls automatic estimated metric-depth behavior."""

    mode: DepthMode = DepthMode.AI_METRIC_DEPTH_ESTIMATE
    strict: bool = False
    frame_stride: int = 1
    confidence_threshold: float = 0.25
    estimated_horizontal_fov_deg: float = 69.0
    backend: str = "depth_anything_v2"
    checkpoint_path: Path | None = None
    encoder: str = "vits"
    dataset: str = "hypersim"
    max_depth_m: float = 20.0
    device: str = "auto"


@dataclass(frozen=True)
class OutputConfig:
    """Controls generated challenge deliverables."""

    detection_video_name: str = "detection_overlay.mp4"
    trajectory_video_name: str = "trajectory_overlay.mp4"
    top_view_video_name: str = "top_view_estimated.mp4"
    csv_name: str = "tracking_data.csv"
    xlsx_name: str = "tracking_data.xlsx"
    metadata_name: str = "run_metadata.json"


@dataclass(frozen=True)
class AppConfig:
    """Top-level pipeline configuration.

    The default configuration intentionally has no ball diameter. Metric depth
    is estimated automatically when a compatible depth backend is available.
    """

    input_path: Path = DEFAULT_INPUT_PATH
    output_dir: Path = DEFAULT_OUTPUT_DIR
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    depth: DepthConfig = field(default_factory=DepthConfig)
    output: OutputConfig = field(default_factory=OutputConfig)


def load_config(config_path: str | Path | None = None, **overrides: Any) -> AppConfig:
    """Load and validate application configuration.

    Args:
        config_path: Optional YAML file with config values.
        **overrides: Keyword overrides using top-level config field names.

    Returns:
        A validated immutable application config.
    """

    raw: dict[str, Any] = {}
    if config_path is not None:
        raw = _read_yaml(Path(config_path))

    raw.update(overrides)
    return _build_config(raw)


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise ConfigError(f"Config file does not exist: {path}")

    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}

    if not isinstance(data, dict):
        raise ConfigError("Config file must contain a YAML mapping.")

    return data


def _build_config(raw: dict[str, Any]) -> AppConfig:
    allowed = {"input_path", "output_dir", "tracking", "depth", "output"}
    unknown = set(raw) - allowed
    if unknown:
        raise ConfigError(f"Unknown config field(s): {', '.join(sorted(unknown))}")

    tracking = _build_tracking_config(raw.get("tracking", {}))
    depth = _build_depth_config(raw.get("depth", {}))
    output = _build_output_config(raw.get("output", {}))

    return AppConfig(
        input_path=_as_path(raw.get("input_path", DEFAULT_INPUT_PATH)),
        output_dir=_as_path(raw.get("output_dir", DEFAULT_OUTPUT_DIR)),
        tracking=tracking,
        depth=depth,
        output=output,
    )


def _build_tracking_config(raw: Any) -> TrackingConfig:
    values = _expect_mapping(raw, "tracking")
    return TrackingConfig(
        min_tracking_confidence=_validate_probability(
            values.get("min_tracking_confidence", TrackingConfig.min_tracking_confidence),
            "tracking.min_tracking_confidence",
        ),
        max_missing_frames=_validate_positive_int(
            values.get("max_missing_frames", TrackingConfig.max_missing_frames),
            "tracking.max_missing_frames",
        ),
        use_motion_candidates=bool(
            values.get("use_motion_candidates", TrackingConfig.use_motion_candidates)
        ),
        use_optional_ml_detector=bool(
            values.get("use_optional_ml_detector", TrackingConfig.use_optional_ml_detector)
        ),
    )


def _build_depth_config(raw: Any) -> DepthConfig:
    values = _expect_mapping(raw, "depth")
    return DepthConfig(
        mode=_parse_depth_mode(values.get("mode", DepthConfig.mode)),
        strict=bool(values.get("strict", DepthConfig.strict)),
        frame_stride=_validate_positive_int(
            values.get("frame_stride", DepthConfig.frame_stride),
            "depth.frame_stride",
        ),
        confidence_threshold=_validate_probability(
            values.get("confidence_threshold", DepthConfig.confidence_threshold),
            "depth.confidence_threshold",
        ),
        estimated_horizontal_fov_deg=_validate_range(
            values.get(
                "estimated_horizontal_fov_deg",
                DepthConfig.estimated_horizontal_fov_deg,
            ),
            "depth.estimated_horizontal_fov_deg",
            minimum=1.0,
            maximum=179.0,
        ),
        backend=str(values.get("backend", DepthConfig.backend)),
        checkpoint_path=_optional_path(values.get("checkpoint_path")),
        encoder=str(values.get("encoder", DepthConfig.encoder)),
        dataset=str(values.get("dataset", DepthConfig.dataset)),
        max_depth_m=_validate_range(
            values.get("max_depth_m", DepthConfig.max_depth_m),
            "depth.max_depth_m",
            minimum=0.1,
            maximum=1000.0,
        ),
        device=str(values.get("device", DepthConfig.device)),
    )


def _build_output_config(raw: Any) -> OutputConfig:
    values = _expect_mapping(raw, "output")
    return OutputConfig(
        detection_video_name=str(
            values.get("detection_video_name", OutputConfig.detection_video_name)
        ),
        trajectory_video_name=str(
            values.get("trajectory_video_name", OutputConfig.trajectory_video_name)
        ),
        top_view_video_name=str(
            values.get("top_view_video_name", OutputConfig.top_view_video_name)
        ),
        csv_name=str(values.get("csv_name", OutputConfig.csv_name)),
        xlsx_name=str(values.get("xlsx_name", OutputConfig.xlsx_name)),
        metadata_name=str(values.get("metadata_name", OutputConfig.metadata_name)),
    )


def _expect_mapping(value: Any, field_name: str) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ConfigError(f"{field_name} config must be a mapping.")
    return value


def _parse_depth_mode(value: Any) -> DepthMode:
    try:
        return value if isinstance(value, DepthMode) else DepthMode(str(value))
    except ValueError as exc:
        valid = ", ".join(mode.value for mode in DepthMode)
        raise ConfigError(f"Invalid depth.mode '{value}'. Expected one of: {valid}") from exc


def _validate_probability(value: Any, field_name: str) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{field_name} must be a number between 0.0 and 1.0.") from exc

    if not 0.0 <= parsed <= 1.0:
        raise ConfigError(f"{field_name} must be between 0.0 and 1.0.")
    return parsed


def _validate_positive_int(value: Any, field_name: str) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{field_name} must be a positive integer.") from exc

    if parsed < 1:
        raise ConfigError(f"{field_name} must be a positive integer.")
    return parsed


def _validate_range(value: Any, field_name: str, *, minimum: float, maximum: float) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{field_name} must be a number.") from exc

    if not minimum <= parsed <= maximum:
        raise ConfigError(f"{field_name} must be between {minimum} and {maximum}.")
    return parsed


def _as_path(value: Any) -> Path:
    return value if isinstance(value, Path) else Path(str(value))


def _optional_path(value: Any) -> Path | None:
    if value is None or str(value).strip() == "":
        return None
    return _as_path(value)
