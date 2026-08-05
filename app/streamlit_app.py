"""Streamlit UI for running the ball tracking pipeline."""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from ball_tracker.config import ConfigError, DepthMode, load_config  # noqa: E402
from ball_tracker.pipeline import PipelineResult, run_pipeline  # noqa: E402


DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "streamlit_run"
UPLOAD_DIR = PROJECT_ROOT / "outputs" / "streamlit_uploads"


def main() -> None:
    st.set_page_config(page_title="Ball Tracker", layout="wide")
    st.title("Ball Tracker")

    with st.sidebar:
        input_mode = st.radio(
            "Input",
            options=["Project video path", "Upload video"],
            horizontal=False,
        )
        input_path = _input_path(input_mode)
        output_dir = Path(
            st.text_input("Output directory", value=str(DEFAULT_OUTPUT_DIR))
        ).expanduser()
        depth_mode = st.selectbox(
            "Depth mode",
            options=[mode.value for mode in DepthMode],
            index=[mode.value for mode in DepthMode].index(DepthMode.NONE.value),
        )
        strict_depth = st.checkbox("Strict depth", value=False)
        frame_stride = st.number_input("Depth frame stride", min_value=1, value=1, step=1)
        fov = st.slider("Estimated horizontal FOV", min_value=30.0, max_value=120.0, value=69.0)
        run_requested = st.button("Run", type="primary", use_container_width=True)

    if run_requested:
        if input_path is None:
            st.error("Select a video input.")
            return
        _run_from_ui(
            input_path=input_path,
            output_dir=output_dir,
            depth_mode=depth_mode,
            strict_depth=strict_depth,
            frame_stride=int(frame_stride),
            horizontal_fov_deg=float(fov),
        )
    else:
        _render_existing_outputs(output_dir)


def _input_path(input_mode: str) -> Path | None:
    if input_mode == "Project video path":
        default_path = PROJECT_ROOT / "rgb.avi"
        selected = Path(st.text_input("Video path", value=str(default_path))).expanduser()
        return selected

    uploaded = st.file_uploader("Video file", type=["avi", "mp4", "mov", "mkv"])
    if uploaded is None:
        return None

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    upload_path = UPLOAD_DIR / f"{timestamp}_{uploaded.name}"
    upload_path.write_bytes(uploaded.getbuffer())
    return upload_path


def _run_from_ui(
    *,
    input_path: Path,
    output_dir: Path,
    depth_mode: str,
    strict_depth: bool,
    frame_stride: int,
    horizontal_fov_deg: float,
) -> None:
    if not input_path.exists():
        st.error(f"Input video does not exist: {input_path}")
        return

    try:
        config = load_config(
            input_path=input_path,
            output_dir=output_dir,
            depth={
                "mode": depth_mode,
                "strict": strict_depth,
                "frame_stride": frame_stride,
                "estimated_horizontal_fov_deg": horizontal_fov_deg,
            },
        )
    except ConfigError as exc:
        st.error(str(exc))
        return

    with st.spinner("Processing video"):
        try:
            result = run_pipeline(config)
        except Exception as exc:  # pragma: no cover - Streamlit boundary
            st.error(f"Pipeline failed: {exc}")
            return

    st.success(f"Processed {result.processed_frames} frames.")
    _render_result(result)


def _render_existing_outputs(output_dir: Path) -> None:
    metadata_path = output_dir / "run_metadata.json"
    if metadata_path.exists():
        st.caption(f"Existing output directory: {output_dir}")
        _render_output_grid(output_dir, metadata_path=metadata_path)
    else:
        st.caption("Choose a video and run the pipeline.")


def _render_result(result: PipelineResult) -> None:
    metrics = [
        ("Processed frames", result.processed_frames),
        ("Tracked frames", len(result.tracked_states)),
        ("Depth failures", result.depth_failures),
    ]
    columns = st.columns(len(metrics))
    for column, (label, value) in zip(columns, metrics):
        column.metric(label, value)

    _render_output_grid(result.output_paths.output_dir, metadata_path=result.output_paths.metadata)


def _render_output_grid(output_dir: Path, *, metadata_path: Path) -> None:
    csv_path = output_dir / "tracking_data.csv"
    xlsx_path = output_dir / "tracking_data.xlsx"
    detection_video = output_dir / "detection_overlay.mp4"
    trajectory_video = output_dir / "trajectory_overlay.mp4"
    top_view_video = output_dir / "top_view_estimated.mp4"

    video_columns = st.columns(3)
    _render_video(video_columns[0], "Detection", detection_video)
    _render_video(video_columns[1], "Trajectory", trajectory_video)
    _render_video(video_columns[2], "Top View", top_view_video)

    if csv_path.exists():
        st.subheader("Tracking Data")
        data = pd.read_csv(csv_path)
        st.dataframe(data, use_container_width=True)

    download_columns = st.columns(3)
    _download(download_columns[0], "CSV", csv_path, "text/csv")
    _download(
        download_columns[1],
        "XLSX",
        xlsx_path,
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
    _download(download_columns[2], "Metadata", metadata_path, "application/json")

    if metadata_path.exists():
        with st.expander("Run Metadata"):
            st.json(json.loads(metadata_path.read_text(encoding="utf-8")))


def _render_video(column, label: str, path: Path) -> None:
    with column:
        st.subheader(label)
        if path.exists():
            st.video(str(path))
        else:
            st.caption("Not generated")


def _download(column, label: str, path: Path, mime_type: str) -> None:
    with column:
        if path.exists():
            st.download_button(
                label,
                data=path.read_bytes(),
                file_name=path.name,
                mime=mime_type,
                use_container_width=True,
            )
        else:
            st.button(label, disabled=True, use_container_width=True)


if __name__ == "__main__":
    main()
