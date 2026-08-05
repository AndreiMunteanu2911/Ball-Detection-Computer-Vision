from pathlib import Path

import pytest

from ball_tracker.config import ConfigError, DepthMode, load_config
from ball_tracker.paths import resolve_output_paths


def test_default_config_uses_generic_tracking_without_ball_diameter():
    config = load_config()

    assert config.depth.mode == DepthMode.AI_METRIC_DEPTH_ESTIMATE
    assert config.tracking.use_motion_candidates is True
    assert not hasattr(config, "ball_diameter_m")


def test_config_file_overrides_paths_and_depth_mode(tmp_path):
    config_file = tmp_path / "config.yaml"
    config_file.write_text(
        "\n".join(
            [
                "input_path: custom.avi",
                "output_dir: custom_outputs",
                "depth:",
                "  mode: none",
                "output:",
                "  csv_name: custom.csv",
            ]
        ),
        encoding="utf-8",
    )

    config = load_config(config_file)
    paths = resolve_output_paths(config)

    assert config.input_path == Path("custom.avi")
    assert config.output_dir == Path("custom_outputs")
    assert config.depth.mode == DepthMode.NONE
    assert paths.csv == Path("custom_outputs/custom.csv")


def test_invalid_depth_mode_reports_clear_error(tmp_path):
    config_file = tmp_path / "config.yaml"
    config_file.write_text("depth:\n  mode: calibrated_ball_size\n", encoding="utf-8")

    with pytest.raises(ConfigError, match="Invalid depth.mode"):
        load_config(config_file)

