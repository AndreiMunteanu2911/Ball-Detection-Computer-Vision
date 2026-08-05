# Ball Detection Computer Vision

Generic RGB ball detection and tracking pipeline for the dotLumen computer vision challenge.

The project is designed to track a generic ball without assuming a standard football appearance, color, or physical diameter. Metric 3D outputs are treated as automatic monocular-depth estimates, not calibrated measurements, unless a future calibration mode provides stronger evidence.

## Planned Outputs

- detection overlay video
- trajectory overlay video
- estimated top-view map
- CSV/XLSX tracking data
- run metadata with confidence and method details

## Development Status

Implementation is being built in commit-sized steps. The first step establishes the package skeleton, configuration defaults, and behavior-oriented tests.

## Quick Start

Install dependencies into the existing virtual environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Run the future pipeline:

```powershell
.\.venv\Scripts\python.exe -m ball_tracker.cli --input rgb.avi --output-dir outputs
```

The CLI will be added in a later implementation step.

## Core Assumptions

- The ball is tracked as a generic moving compact object.
- The default configuration does not include a ball diameter.
- User calibration points are not required by default.
- Metric 3D coordinates, when enabled, are estimated by monocular depth AI and should include confidence metadata.

