# Output Manifest

The pipeline writes all challenge deliverables under the configured output directory, which defaults to `outputs/`.

| File | Description |
| --- | --- |
| `detection_overlay.mp4` | Detection video showing the tracked ball location, bounding box or circle, tracking status, and confidence for each processed frame. |
| `debug_candidates.mp4` | Diagnostic video showing all detector candidates before tracker association, with source names and confidence scores. |
| `trajectory_overlay.mp4` | Trajectory video showing the tracked path overlaid on the original frame sequence. The path uses camera-stabilized coordinates when global camera motion is detected. |
| `top_view_estimated.mp4` | Estimated top-view map with the camera origin and ball path. It uses metric `(X, Z)` coordinates when available; otherwise it uses camera-stabilized relative image-space coordinates. |
| `tracking_data.csv` | Tabular export containing per-frame raw pixel tracking, camera-stabilized pixel tracking, status, confidence, optional estimated metric coordinates, and validation status. |
| `tracking_data.xlsx` | Spreadsheet export with the same tracking schema as the CSV for reviewer-friendly inspection. |
| `run_metadata.json` | Metadata describing input path, processed frame count, depth mode, depth method, output paths, depth failures, and top-view mode. |

Automated smoke tests generate small synthetic videos and use test doubles for detector/depth behavior. Real pretrained metric-depth execution remains a manual/demo path because it depends on local ML dependencies and model checkpoints.
