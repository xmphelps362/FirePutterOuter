# FireDepth (watch tower)

YOLO finds candles and Depth Anything 3 (`DA3METRIC-LARGE`) measures how far away they are, on the laptop next to the
tower camera. No ROS.

## Run

```bash
bash Setup/setup_env.sh   # once
Setup/.venv/bin/python FireDepth/fire_depth_view.py --calibration tower_camera.yaml
```

Shows the camera and depth heatmap with boxes and distances, and prints one JSON line per frame. Esc quits. Without
`--calibration` it assumes `--horizontal-fov-degrees 65` and no lens distortion, which is less accurate near the edges.

Depth and YOLO run one after the other on the same frame. A frame older than `--max-depth-age` (0.5 s, timed from
when it arrives in WSL) skips depth and gets detections only.

## Calibrate

Print a checkerboard and measure one square:

```bash
Setup/.venv/bin/python FireDepth/calibrate_camera.py tower_camera.yaml --corners 9x6 --square-meters 0.025
```

Press Space at 15 or more board poses, covering the edges and corners, then Enter. Calibrate at the resolution the
tower runs at. A YAML from ROS `camera_calibration` also works.

## Output

Each JSON line is `FrameResult.to_json` plus `target` (index of the nearest lit candle, or null) and, per detection:

- `bearing`: -1 at the left edge of the image, 1 at the right
- `distance`: meters from the camera, null without depth
- `position`: `[x, y, z]` meters, x right, y down, z forward, null without depth

Without depth, `target` falls back to the lowest lit candle in the image.
