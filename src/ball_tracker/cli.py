"""Command-line entry point."""

from __future__ import annotations

import argparse
from pathlib import Path

from ball_tracker.config import DepthMode, load_config
from ball_tracker.logging import configure_logging
from ball_tracker.pipeline import run_pipeline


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

    config = load_config(args.config, **overrides)
    result = run_pipeline(config)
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
    return parser


if __name__ == "__main__":
    raise SystemExit(main())

