# Assumptions And Limitations

## What Is Measured

The most reliable measured output is 2D image-space tracking:

```txt
frame, time_s, x_px, y_px, stabilized_x_px, stabilized_y_px,
velocity, speed, acceleration, radius_px, bbox, status, confidence
```

These values come from the video frames and tracker state.

## What Is Estimated

Metric 3D coordinates are automatic monocular-depth estimates:

```txt
estimated_x_m, estimated_y_m, estimated_z_m, estimated_distance_m
```

They are not equivalent to RealSense depth, stereo depth, LiDAR, manual calibration, or known-object-size measurement.

## No Ball Diameter Assumption

The project intentionally does not use:

```txt
BALL_DIAMETER_M
```

This avoids building the solution around a false assumption when the object is a generic ball rather than a standard football.

## Monocular Scale Ambiguity

A single RGB camera cannot reliably distinguish a small nearby ball from a larger farther ball without an external scale cue. Pretrained metric-depth models estimate scale from learned scene priors. That can be useful, but it remains approximate.

## Camera Intrinsics

If exact intrinsics are unavailable, focal length is estimated from image size and configured horizontal field of view. This affects metric `X` and `Y` values. Depth `Z` comes from the depth backend when available.

## Top-View Map

The top-view map uses estimated `(X, Z)` coordinates when metric depth exists. If metric depth is unavailable, the renderer produces a `relative_image_space` map and labels it as such.

The top-view output should be read as a visualization of estimated trajectory, not guaranteed survey-grade ground truth.

## Confidence

Confidence is affected by:

- 2D detector confidence
- tracker state: detected, predicted, or lost
- depth-map availability
- local depth consistency
- temporal plausibility
- optional scene-context validation

Low-confidence segments should be inspected manually before drawing conclusions from metric outputs.

## Known Failure Modes

- Strong camera motion can confuse motion detection.
- Other compact moving objects can create false candidates.
- Motion blur can reduce both detection and depth quality.
- Off-screen periods are extrapolated as low-confidence `predicted` states until the configured prediction horizon is exhausted. The extrapolation uses recent camera-stabilized velocity from visible frames and resets after reacquisition, so it should be treated as a visual estimate rather than a new detection.
- Monocular metric-depth models can produce plausible but inaccurate meter values.
- No metric depth backend means metric fields remain empty.
