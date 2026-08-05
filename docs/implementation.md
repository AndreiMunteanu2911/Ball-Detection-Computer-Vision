# Implementation Notes

## Challenge Mapping

The original challenge asks for four outputs:

- 2D ball detection video.
- 3D ball position and distance versus time.
- Trajectory overlay video.
- Top-view 2D map with camera and ball trajectory.

This implementation treats the object as a generic ball. It does not assume the classic football hexagonal pattern, a specific color, or a physical diameter.

## Pipeline

```txt
RGB video
-> VideoReader
-> ColorSaliencyDetector, CircleBlobDetector, MotionDetector
-> candidate fusion
-> BallTracker with constant-velocity Kalman filter
-> camera-motion compensation
-> stabilized off-screen trajectory prediction
-> optional metric depth estimation
-> robust depth sampling
-> pixel/depth projection to camera coordinates
-> temporal and scene-context confidence validation
-> videos, CSV, XLSX, metadata
```

## 2D Detection

The default detector stack is non-ML and generic:

- `ColorSaliencyDetector`: finds small compact high-saturation objects without requiring a fixed hue.
- `CircleBlobDetector`: finds small compact circular blobs from image edges without requiring saturation.
- `MotionDetector`: finds compact moving objects using frame differencing.

The color-saliency detector exists because the challenge video contains a small saturated ball on a mostly gray floor while the person creates much larger motion. It does not hardcode red; blue, green, or other saturated balls can also be candidates.

The circle/blob detector is a weak signal for less saturated balls. It looks for compact, near-round image regions and rejects large body-sized shapes by radius, area, aspect ratio, circularity, and fill ratio. It is not reliable enough to drive tracking alone, but it gives the tracker candidates when color saliency is weak.

The motion detector:

- convert frames to grayscale
- compare adjacent frames
- threshold motion
- clean the mask with morphology
- extract contours
- score each contour using:
  - area
  - aspect ratio
  - circularity
  - fill ratio
  - motion density

Color remains a soft cue. It is not used to estimate metric depth, and it is not a physical ball assumption.

## Candidate Fusion

Candidates are ranked with weighted soft signals:

```txt
fused_confidence =
  base_confidence * w_base
+ compactness_score * w_compactness
+ motion_score * w_motion
+ appearance_score * w_appearance
```

Appearance is optional. If no appearance score exists, fusion still works.

## Tracking

The tracker uses a constant-velocity Kalman model in image coordinates:

```txt
state = [x_px, y_px, vx_px_s, vy_px_s]
```

Each tracked frame is marked as:

- `detected`: a candidate was associated with the prediction
- `predicted`: no candidate was accepted, so position is extrapolated from the Kalman velocity model
- `lost`: the configured prediction horizon is exhausted

The tracker does not invent confident detections during occlusions. Predicted states are explicitly marked and have decaying confidence.

After the first detected object, the tracker also stores a small HSV histogram for that candidate and uses it as a temporal consistency cue. Future candidates are scored by:

- distance from the Kalman prediction
- fused candidate confidence
- radius stability relative to the current track
- appearance histogram similarity relative to the current track

This is not a fixed-color rule. A red, blue, multicolor, or patterned ball can be tracked as long as its appearance is reasonably stable across adjacent visible frames.

When the tracker already has an appearance reference, candidates with a very different appearance are not allowed to reset the missing-frame counter just because they are near the Kalman prediction. This prevents a random background point from becoming the ball during an off-screen interval. If the ball leaves the frame and later returns, reinitialization ranks candidates by confidence, appearance consistency, and radius stability.

For off-screen gaps, the tracker keeps emitting predicted positions up to `max_prediction_frames`. After camera motion is known, predicted states are reprojected in the stabilized first-frame coordinate system using the recent velocity from consecutive visible detections. This prevents camera jitter from bending the predicted trajectory and avoids learning fake velocity across an off-screen/reacquisition gap. Exported rows include velocity, speed, and acceleration estimates so predicted segments can be inspected separately from detected segments.

## Camera Motion Compensation

The pipeline estimates global frame-to-frame camera motion with background feature tracking and a RANSAC affine transform. If affine estimation is unreliable, it falls back to phase-correlation translation. The raw `x_px` and `y_px` coordinates still describe where the ball appears in the current image, while `stabilized_x_px` and `stabilized_y_px` map the ball into the first-frame reference coordinate system.

Trajectory and relative top-view rendering use stabilized coordinates and skip `lost` states. Predicted states use a stabilized-center override, so changing camera transforms during an off-screen interval do not add extra jitter to the displayed path. This reduces fake ball motion caused by a mostly static scene moving because of camera jitter.

Top-view video scale is computed once from the full tracked trajectory before frames are rendered. The map is therefore zoomed out enough from the first frame and does not rescale during playback.

## Metric Depth

Depth estimation is optional and isolated behind `DepthEstimator`.

Supported contracts:

- `NoDepthEstimator`: deterministic no-depth fallback
- `MetricDepthEstimator`: wrapper for concrete metric-depth backends
- `DepthAnythingV2MetricBackend`: optional adapter shape for Depth Anything V2 metric checkpoints

Depth Anything V2 metric configuration is passed through:

```txt
depth.backend = depth_anything_v2
depth.checkpoint_path = path to .pth metric checkpoint
depth.encoder = vits | vitb | vitl
depth.dataset = hypersim | vkitti
depth.max_depth_m = 20 for hypersim, 80 for vkitti
depth.device = auto | cpu | cuda | cuda:0
```

Metric depth is sampled after 2D tracking. The depth model does not control object tracking.

Sampling preference:

```txt
ball mask depth values
-> center patch depth values
-> reject NaN, inf, non-positive, and out-of-range values
-> median depth
```

## Projection Formula

Given a tracked pixel `(u, v)`, sampled depth `Z`, and intrinsics `(fx, fy, cx, cy)`:

```txt
X = (u - cx) * Z / fx
Y = (v - cy) * Z / fy
distance = sqrt(X^2 + Y^2 + Z^2)
```

When exact camera intrinsics are unavailable, the project estimates focal length from image width and horizontal field of view:

```txt
fx = width / (2 * tan(horizontal_fov / 2))
fy = fx
cx = (width - 1) / 2
cy = (height - 1) / 2
```

## Validation

Scene/context validation adjusts confidence only. It does not overwrite coordinates.

Current checks:

- impossible or unlikely depth jumps
- very large image-space velocity
- availability of optional scene-context validation

Validation status is written with each metric estimate.

## Outputs

Videos:

- `detection_overlay.mp4`: current detection/tracking status
- `debug_candidates.mp4`: detector candidates before tracker association
- `trajectory_overlay.mp4`: historical image-space path
- `top_view_estimated.mp4`: estimated metric top-view or relative fallback map

Tables:

- `tracking_data.csv`
- `tracking_data.xlsx`

Metadata:

- `run_metadata.json`
