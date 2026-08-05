"""Command-line entry point."""

from __future__ import annotations

import argparse
from pathlib import Path

from tqdm import tqdm

from ball_tracker.config import DepthMode, load_config
from ball_tracker.logging import configure_logging
from ball_tracker.pipeline import PipelineProgress, run_pipeline


def main(argv: list[str] | None = None) -> int:
    """Run the ball tracking pipeline from the command line."""

    parser = _build_parser()
    args = parser.parse_args(argv)
    configure_logging()

    overrides = {}
    if args.input is not None:
        overrides["input_path"] = Path(args.input)
    if args.output_dir is not None:
        overrides["output_dir"] = Path(args.output_dir)
    if args.depth_mode is not None:
        overrides["depth"] = {"mode": args.depth_mode}
    depth_overrides = overrides.setdefault("depth", {})
    if args.depth_backend is not None:
        depth_overrides["backend"] = args.depth_backend
    if args.depth_checkpoint is not None:
        depth_overrides["checkpoint_path"] = args.depth_checkpoint
    if args.depth_encoder is not None:
        depth_overrides["encoder"] = args.depth_encoder
    if args.depth_dataset is not None:
        depth_overrides["dataset"] = args.depth_dataset
    if args.depth_max_depth is not None:
        depth_overrides["max_depth_m"] = args.depth_max_depth
    if args.depth_device is not None:
        depth_overrides["device"] = args.depth_device
    if not depth_overrides:
        overrides.pop("depth", None)

    config = load_config(args.config, **overrides)
    progress_reporter = _CliProgressReporter()
    try:
        result = run_pipeline(config, progress_callback=progress_reporter)
    finally:
        progress_reporter.close()
    print(f"Processed {result.processed_frames} frames.")
    print(f"Tracked {len(result.tracked_states)} frames.")
    print(f"Detection video: {result.output_paths.detection_video}")
    print(f"Tracking CSV: {result.output_paths.csv}")
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Track a generic ball in an RGB video.")
    parser.add_argument("--config", type=Path, help="Optional YAML configuration file.")
    parser.add_argument("--input", help="Input RGB video path.")
    parser.add_argument("--output-dir", help="Directory for generated outputs.")
    parser.add_argument(
        "--depth-mode",
        choices=[mode.value for mode in DepthMode],
        help="Depth mode override.",
    )
    parser.add_argument(
        "--depth-backend",
        choices=["depth_anything_v2"],
        help="Metric-depth backend.",
    )
    parser.add_argument(
        "--depth-checkpoint",
        type=Path,
        help="Path to a metric-depth checkpoint file.",
    )
    parser.add_argument(
        "--depth-encoder",
        choices=["vits", "vitb", "vitl"],
        help="Depth Anything V2 encoder size.",
    )
    parser.add_argument(
        "--depth-dataset",
        choices=["hypersim", "vkitti"],
        help="Depth Anything V2 metric checkpoint dataset.",
    )
    parser.add_argument("--depth-max-depth", type=float, help="Maximum metric depth in meters.")
    parser.add_argument("--depth-device", help="Depth device: auto, cpu, cuda, or cuda:0.")
    return parser


class _CliProgressReporter:
    def __init__(self) -> None:
        self._bar: tqdm | None = None
        self._last_current = 0

    def __call__(self, progress: PipelineProgress) -> None:
        if progress.stage == "processing_frames":
            self._update_frame_progress(progress)
            return

        if self._bar is not None:
            self._bar.write(progress.message)
        else:
            print(progress.message)

    def close(self) -> None:
        if self._bar is not None:
            self._bar.close()
            self._bar = None

    def _update_frame_progress(self, progress: PipelineProgress) -> None:
        if self._bar is None:
            self._bar = tqdm(total=progress.total, unit="frame", desc="Processing")

        current = progress.current or 0
        increment = max(0, current - self._last_current)
        if increment:
            self._bar.update(increment)
            self._last_current = current

        self._bar.set_postfix_str(progress.message)


if __name__ == "__main__":
    raise SystemExit(main())
