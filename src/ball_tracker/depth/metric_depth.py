"""Pretrained metric-depth integration points."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from ball_tracker.depth.base import DepthMapResult


class MetricDepthError(RuntimeError):
    """Raised when metric-depth inference cannot run."""


class MetricDepthUnavailableError(MetricDepthError):
    """Raised when no metric-depth backend is available."""


class MetricDepthBackend(Protocol):
    """Adapter protocol for concrete Metric3D/Depth Anything/ZoeDepth backends."""

    @property
    def method(self) -> str:
        """Backend method identifier."""

    def predict_depth_m(self, frame: np.ndarray) -> np.ndarray:
        """Predict a metric depth map in meters for one BGR frame."""


@dataclass(frozen=True)
class MetricDepthEstimatorConfig:
    """Runtime settings for a metric depth estimator."""

    confidence: float = 0.65
    resize_to_frame: bool = True


@dataclass(frozen=True)
class DepthAnythingV2MetricConfig:
    """Configuration for the optional Depth Anything V2 metric backend."""

    checkpoint_path: Path
    encoder: str = "vitl"
    dataset: str = "hypersim"
    max_depth_m: float = 20.0
    input_size: int | None = None
    device: str = "auto"


class MetricDepthEstimator:
    """Wrap a concrete pretrained metric-depth backend behind the project contract."""

    def __init__(
        self,
        backend: MetricDepthBackend,
        config: MetricDepthEstimatorConfig | None = None,
    ) -> None:
        self.backend = backend
        self.config = config or MetricDepthEstimatorConfig()

    @property
    def method(self) -> str:
        """Short method identifier written to output metadata."""

        return self.backend.method

    def estimate(self, frame: np.ndarray) -> DepthMapResult:
        """Run metric-depth inference and normalize the resulting depth map."""

        try:
            depth_map = np.asarray(self.backend.predict_depth_m(frame), dtype=np.float32)
        except Exception as exc:
            raise MetricDepthError(f"Metric depth inference failed: {exc}") from exc

        if depth_map.ndim != 2:
            raise MetricDepthError("Metric depth backend must return a single-channel map.")

        if self.config.resize_to_frame and depth_map.shape[:2] != frame.shape[:2]:
            depth_map = cv2.resize(
                depth_map,
                (frame.shape[1], frame.shape[0]),
                interpolation=cv2.INTER_LINEAR,
            )

        return DepthMapResult(
            depth_m=depth_map,
            confidence=self.config.confidence,
            method=self.method,
            status="ok",
        )


class DepthAnythingV2MetricBackend:
    """Depth Anything V2 metric-depth backend.

    This adapter follows the public Depth Anything V2 metric-depth API:
    `DepthAnythingV2(...).infer_image(frame)` returns an `HxW` depth map in
    meters. The package and checkpoint are optional project dependencies.
    """

    _MODEL_CONFIGS = {
        "vits": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]},
        "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
        "vitl": {
            "encoder": "vitl",
            "features": 256,
            "out_channels": [256, 512, 1024, 1024],
        },
    }

    def __init__(self, config: DepthAnythingV2MetricConfig) -> None:
        self.config = config
        self._method = f"depth_anything_v2_metric_{config.dataset}_{config.encoder}"
        self._model = self._load_model(config)

    @property
    def method(self) -> str:
        """Backend method identifier."""

        return self._method

    def predict_depth_m(self, frame: np.ndarray) -> np.ndarray:
        """Predict a metric depth map in meters for one BGR frame."""

        try:
            if self.config.input_size is None:
                depth = self._model.infer_image(frame)
            else:
                depth = self._model.infer_image(frame, self.config.input_size)
        except TypeError:
            depth = self._model.infer_image(frame)

        return np.asarray(depth, dtype=np.float32)

    def _load_model(self, config: DepthAnythingV2MetricConfig):
        if config.encoder not in self._MODEL_CONFIGS:
            valid = ", ".join(sorted(self._MODEL_CONFIGS))
            raise MetricDepthUnavailableError(
                f"Unsupported Depth Anything V2 encoder '{config.encoder}'. "
                f"Expected one of: {valid}"
            )
        if find_spec("torch") is None:
            raise MetricDepthUnavailableError(
                "Depth Anything V2 metric backend requires torch to be installed."
            )
        if find_spec("depth_anything_v2") is None:
            raise MetricDepthUnavailableError(
                "Depth Anything V2 metric backend requires the depth_anything_v2 package. "
                "Install the Depth-Anything-V2 metric_depth package before using this backend."
            )
        if not config.checkpoint_path.exists():
            raise MetricDepthUnavailableError(
                f"Depth Anything V2 checkpoint does not exist: {config.checkpoint_path}"
            )

        import torch

        _prefer_depth_anything_metric_package()
        from depth_anything_v2.dpt import DepthAnythingV2

        device = _resolve_device(config.device, torch)
        model = DepthAnythingV2(
            **{
                **self._MODEL_CONFIGS[config.encoder],
                "max_depth": config.max_depth_m,
            }
        )
        state = torch.load(str(config.checkpoint_path), map_location="cpu")
        model.load_state_dict(state)
        model.eval()
        model.to(device)
        return model


def create_metric_depth_estimator(
    *,
    preferred_backend: str = "metric3d",
    checkpoint_path: str | Path | None = None,
    encoder: str = "vitl",
    dataset: str = "hypersim",
    max_depth_m: float = 20.0,
    device: str = "auto",
    required: bool = True,
) -> MetricDepthEstimator | None:
    """Create a metric-depth estimator when a supported backend is installed.

    The heavy model-specific adapters are intentionally isolated behind
    `MetricDepthBackend`. This factory performs dependency detection and emits
    clear setup errors until a concrete backend package/model is configured.
    """

    normalized_backend = preferred_backend.lower()
    if normalized_backend in {"depth_anything_v2", "depth-anything-v2", "dav2"}:
        if checkpoint_path is None:
            if required:
                raise MetricDepthUnavailableError(
                    "Depth Anything V2 metric backend requires a checkpoint_path. "
                    "Use an indoor Hypersim or outdoor Virtual KITTI metric checkpoint."
                )
            return None

        backend = DepthAnythingV2MetricBackend(
            DepthAnythingV2MetricConfig(
                checkpoint_path=Path(checkpoint_path),
                encoder=encoder,
                dataset=dataset,
                max_depth_m=max_depth_m,
                device=device,
            )
        )
        return MetricDepthEstimator(backend)

    if find_spec("torch") is None:
        if required:
            raise MetricDepthUnavailableError(
                "Metric depth requires optional ML dependencies. Install torch and "
                "configure a Metric3D, Depth Anything V2 metric, or ZoeDepth backend."
            )
        return None

    raise MetricDepthUnavailableError(
        f"No concrete metric-depth adapter is configured for backend '{preferred_backend}'. "
        "Provide a MetricDepthBackend adapter for Metric3D, Depth Anything V2 metric, "
        "or ZoeDepth."
    )


def _resolve_device(requested_device: str, torch_module) -> str:
    if requested_device != "auto":
        return requested_device
    return "cuda" if torch_module.cuda.is_available() else "cpu"


def _prefer_depth_anything_metric_package() -> None:
    """Prefer Depth-Anything-V2/metric_depth over the top-level relative package."""

    spec = find_spec("depth_anything_v2")
    if spec is None or spec.submodule_search_locations is None:
        return

    for location in spec.submodule_search_locations:
        package_root = Path(location).resolve().parent
        metric_depth_root = package_root / "metric_depth"
        metric_package = metric_depth_root / "depth_anything_v2" / "dpt.py"
        if metric_package.exists():
            metric_path = str(metric_depth_root)
            if metric_path not in sys.path:
                sys.path.insert(0, metric_path)
            _clear_depth_anything_import_cache()
            return


def _clear_depth_anything_import_cache() -> None:
    for module_name in list(sys.modules):
        if module_name == "depth_anything_v2" or module_name.startswith("depth_anything_v2."):
            del sys.modules[module_name]
