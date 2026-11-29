# Fire depth (watch tower)

Runs on the laptop next to the watch tower camera, without ROS. YOLO finds lit and unlit candles and Depth Anything 3
(`DA3METRIC-LARGE`) measures how far away they are. The robot runs only the YOLO part, see `FireVision/`.

Both models run in parallel on the same frame, so a distance always comes from that frame's depth map. Each distance
is the median depth of the middle of the box.

The `--max-depth-age` timer (0.5 s by default) starts when the frame's last JPEG byte arrives in WSL, on
`time.monotonic`. It covers decoding, waiting for the main loop, undistortion, YOLO, depth and computing positions. It
leaves out the camera exposure, JPEG encoding on Windows and the trip over TCP, because the Windows clock can't be
compared with the WSL one. If depth fails, or the measurement isn't finished in time, that frame still gets its
detections and a target (the lowest lit candle), but its distances and positions are null. A frame that is already too
old gets no depth run at all. An older depth map is never reused.

## Setup and running

```bash
bash Setup/setup_env.sh   # once: Setup/.venv with PyTorch, Depth Anything 3 and Ultralytics
Setup/.venv/bin/python FireDepth/fire_depth_view.py --calibration tower_camera.yaml
```

This shows the camera and the depth heatmap side by side with boxes and distances, and prints one JSON line per frame.
Esc quits. Without `--calibration` it assumes `--horizontal-fov-degrees 65` and no lens distortion, which is less
accurate, especially near the edges of the image.

## Calibrating the camera

Print a checkerboard, measure one square, then:

```bash
Setup/.venv/bin/python FireDepth/calibrate_camera.py tower_camera.yaml --corners 9x6 --square-meters 0.025
```

Press Space at 15 or more board poses, covering the edges and corners of the image, then Enter. Calibrate at the
resolution the tower will run at; a mismatch is an error. A YAML from ROS `camera_calibration` works too.

Each frame is undistorted before YOLO and depth, and positions use the undistorted camera matrix.

## Output

One JSON line per frame: `FrameResult.to_json` plus `target`, the index of the nearest lit candle (null when there is
none), and for each detection:
- `bearing`: -1 at the left edge of the image, 1 at the right.
- `distance`: meters in a straight line from the camera, null without depth.
- `position`: `[x, y, z]` in meters from the camera, x right, y down, z forward, null without depth.

The target is the lit candle with the smallest `distance`. While there is no depth it falls back to the lowest lit
candle in the image.

Tests (no models needed): `python -m pytest FireDepth/tests FireVision/tests`
