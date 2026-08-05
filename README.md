# Ball Detection Computer Vision

Generic RGB ball detection and tracking pipeline for the dotLumen computer vision challenge.

The project tracks a generic ball without assuming a standard football appearance, color, pattern, or physical diameter. Pixel-space tracking is the primary measured output. Metric 3D values, when available, are automatic monocular-depth estimates and should be interpreted with their confidence metadata.

## Features

- Generic moving-ball candidate detection using color saliency, circle/blob shape, motion, compactness, circularity, and temporal continuity.
- Temporal appearance consistency using an HSV histogram of the tracked object, without assuming a fixed ball color.
- Kalman-based tracking through noisy detections and off-screen gaps with bounded prediction.
- Camera-stabilized prediction for off-screen trajectory segments, using recent visible motion instead of camera jitter.
- Camera-motion compensation for trajectory/top-view outputs when the camera moves or jitters.
- Detection overlay video with distinct detected, predicted, and lost states.
- Trajectory overlay video showing the path over time.
- CSV and XLSX exports with pixel coordinates, velocity, speed, acceleration, status, confidence, and optional metric estimates.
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
  debug_candidates.mp4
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

### Depth Anything V2 Metric Setup

The implemented metric backend is Depth Anything V2 metric. It requires PyTorch, the Depth Anything V2 source package, and a metric checkpoint.

Clone the model repository inside this project:

```powershell
cd C:\Projects\Ball-Detection-Computer-Vision
mkdir third_party
git clone https://github.com/DepthAnything/Depth-Anything-V2.git third_party\Depth-Anything-V2
```

Install only the runtime dependencies needed by this project's inference adapter. Do not install the full Depth Anything metric requirements on Python 3.13 because they include `open3d`, which may not have Python 3.13 Windows wheels.

```powershell
.\.venv\Scripts\python.exe -m pip install torch torchvision
```

Optional acceleration for CUDA environments:

```powershell
.\.venv\Scripts\python.exe -m pip install xformers
```

If `xformers` is unavailable for your Python/PyTorch/Windows combination, the depth model can still run without it.

Make the cloned repository importable when running the CLI or UI:

```powershell
$env:PYTHONPATH="$PWD\third_party\Depth-Anything-V2;$env:PYTHONPATH"
```

Download one metric checkpoint from the official Depth Anything V2 metric-depth README and save it under `models/`. For outdoor videos, start with the small Virtual KITTI checkpoint:

```powershell
mkdir models
curl.exe -L `
  "https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-VKITTI-Small/resolve/main/depth_anything_v2_metric_vkitti_vits.pth?download=true" `
  -o "models\depth_anything_v2_metric_vkitti_vits.pth"
```

Run with metric depth:

```powershell
.\.venv\Scripts\python.exe -m ball_tracker.cli `
  --input rgb.avi `
  --output-dir outputs_depth `
  --depth-mode ai_metric_depth_estimate `
  --depth-backend depth_anything_v2 `
  --depth-checkpoint models\depth_anything_v2_metric_vkitti_vits.pth `
  --depth-encoder vits `
  --depth-dataset vkitti `
  --depth-max-depth 80 `
  --depth-device auto
```

Use `hypersim` with `max_depth=20` for indoor-style scenes and `vkitti` with `max_depth=80` for outdoor/driving-style scenes. The Streamlit UI automatically detects checkpoints matching `models/depth_anything_v2_metric_<dataset>_<encoder>.pth` and prefers outdoor `vkitti` models when present. Keep strict depth off while setting this up; turn it on only when you want the run to fail if the metric backend is not actually available.

## Output Columns

Tracking exports include:

```txt
frame, time_s, x_px, y_px,
stabilized_x_px, stabilized_y_px,
camera_offset_x_px, camera_offset_y_px,
velocity_x_px_s, velocity_y_px_s, speed_px_s,
acceleration_x_px_s2, acceleration_y_px_s2, acceleration_px_s2,
radius_px,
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
