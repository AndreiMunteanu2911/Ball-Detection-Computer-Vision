# Ball Detection Computer Vision

Generic RGB ball detection and tracking pipeline for the dotLumen computer vision challenge.

The project tracks a generic ball without assuming a standard football appearance, color, pattern, or physical diameter. Pixel-space tracking is the primary measured output. Metric 3D values, when available, are automatic monocular-depth estimates and should be interpreted with their confidence metadata.

## Features

- Generic moving-ball candidate detection using motion, compactness, circularity, and temporal continuity.
- Kalman-based tracking through noisy detections and short missed-detection gaps.
- Detection overlay video with distinct detected, predicted, and lost states.
- Trajectory overlay video showing the path over time.
- CSV and XLSX exports with pixel coordinates, status, confidence, and optional metric estimates.
- Estimated top-view video using metric `(X, Z)` when depth exists, otherwise a clearly labeled relative image-space map.
- Optional metric-depth backend integration points for models such as Depth Anything V2 metric, Metric3D, or ZoeDepth.

## Install

From the project root:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e .
```

The core pipeline can run with `depth_mode=none`. Real metric-depth inference requires optional ML dependencies and a configured model checkpoint.

## Run

Run the pipeline on the provided video:

```powershell
.\.venv\Scripts\python.exe -m ball_tracker.cli --input rgb.avi --output-dir outputs --depth-mode none
```

After editable install, the console script is also available:

```powershell
ball-tracker --input rgb.avi --output-dir outputs --depth-mode none
```

Run the Streamlit UI:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app\streamlit_app.py
```

Default output files:

```txt
outputs/
  detection_overlay.mp4
  trajectory_overlay.mp4
  top_view_estimated.mp4
  tracking_data.csv
  tracking_data.xlsx
  run_metadata.json
```

## Depth Modes

`none`: produces 2D tracking, trajectory, relative top-view map, CSV, and XLSX without metric coordinates.

`ai_metric_depth_estimate`: attempts automatic metric-depth estimation. If no backend is configured and strict mode is disabled, the pipeline falls back to no-depth behavior instead of fabricating meter values.

The project does not hardcode ball diameter. It does not require the user to click calibration points.

## Output Columns

Tracking exports include:

```txt
frame, time_s, x_px, y_px, radius_px,
bbox_x, bbox_y, bbox_w, bbox_h,
tracking_status, tracking_confidence,
estimated_x_m, estimated_y_m, estimated_z_m, estimated_distance_m,
depth_confidence, metric_method, validation_status
```

Metric fields are empty when depth is unavailable.

## Documentation

- [Implementation](docs/implementation.md)
- [Assumptions and limitations](docs/assumptions.md)
- [Output manifest](docs/output_manifest.md)

## Tests

Automated tests are behavior-focused and use synthetic videos, fake detectors, and fake depth estimators rather than depending on the challenge video or large ML models:

```powershell
.\.venv\Scripts\python.exe -m pytest
```
