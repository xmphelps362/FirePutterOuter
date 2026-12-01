# FirePutterOuter

Lit and unlit candle detection for an ENEE408I TurtleBot 3. Two pipelines share one YOLO model:

| Folder | Runs on | Does |
|---|---|---|
| [`FireDepth/`](FireDepth/README.md) | Watch tower laptop (WSL, no ROS) | YOLO + Depth Anything 3: each candle's distance and position |
| [`FireVision/`](FireVision/README.md) | Robot Jetson Xavier NX (ROS Noetic) | YOLO only: publishes each candle's bearing |
| [`YoloFire/`](YoloFire/README.md) | WSL for training, Jetson for inference | Dataset, training, evaluation, export, the detector itself |
| `DepthCode/` | WSL | Depth model and the Windows webcam bridge |
| `Setup/` | WSL | `setup_env.sh`: one venv for depth, training and tests |

## Laptop setup

```bash
bash Setup/setup_env.sh
```

This builds `Setup/.venv` (PyTorch, Depth Anything 3, Ultralytics). OpenCV windows also need
`sudo apt install libsm6 libice6`, and Windows Python needs `py -m pip install opencv-python` for the webcam.

WSL can't open USB webcams, so `DepthCode/windows_webcam.py` starts `DepthCode/send_webcam.py` under Windows
Python, which streams JPEG frames back over a local TCP socket.

```bash
Setup/.venv/bin/python FireDepth/fire_depth_view.py   # boxes and distances
Setup/.venv/bin/python DepthCode/live_view.py         # depth only; S saves a 16-bit PNG in mm
```

"No frames from camera 0." means another app has the camera or the index is wrong.

## Tests

```bash
Setup/.venv/bin/python -m pytest FireDepth/tests FireVision/tests
cd YoloFire && ../Setup/.venv/bin/python -m pytest
```

## Open items

- The YOLO test set was also used to choose the model. Measure precision, recall and false positives on fresh
  recordings from the robot and the tower.
- Measure distance error, latency and how often depth is skipped on the real tower.
- Nothing has run on the Jetson yet: ROS, `usb_cam` and the YOLO frame rate are unverified.
