# Project Summary: Candle Detection and Metric Depth (ENEE408I)

## Goal
A **TurtleBot 3** team project (FirePutterOuter): find lit and unlit tealights with YOLO and measure how far away they
are. There are two pipelines. My lab group writes the driving code; this repo supplies detections, bearings and
distances.
- **Watch tower** (`FireDepth/`, a laptop, no ROS): YOLO plus **Depth Anything 3** (`DA3METRIC-LARGE`) for distances.
- **Robot** (`FireVision/`, the Jetson Xavier NX, ROS 1 Noetic node): YOLO only, publishing bearings.

## My preferences (please follow these)
- **Keep code as short as possible.** Cut bloat aggressively and don't add features "for later."
- **Names must be intuitive and descriptive** and must not sound AI-generated.
- **No AI-style comments.** Don't narrate or restate the code. Only comment genuinely non-obvious facts.
- **Efficiency matters.** It has to run live.

## Environment
- **Laptop:** Windows 11 running **WSL2 Ubuntu**, Python 3.12, NVIDIA RTX 3060 Ti (8 GB). CUDA works inside WSL.
  - `Setup/setup_env.sh` builds `Setup/.venv` with `uv` (no sudo): PyTorch, ONNX Runtime GPU, Ultralytics, OpenCV.
  - OpenCV's window needs `libsm6 libice6`; the script warns if they're missing. Windows open through WSLg.
- **Jetson:** Xavier NX on **JetPack 5.1** (Ubuntu 20.04, **Python 3.8**, Volta GPU, TensorRT 8.5) with **ROS 1
  Noetic**, as in the course labs. `FireVision/setup_jetson.sh` sets it up. It runs YOLO only.

## Key constraint: the laptop webcam
WSL2 cannot see USB webcams (there is no `/dev/video*`). The workaround:
- **Windows side:** `DepthCode/send_webcam.py`, under Windows Python, captures the webcam with OpenCV (`CAP_DSHOW`). It
  streams frames over TCP to `127.0.0.1:5600` as length-prefixed JPEGs (a 4-byte big-endian length, then the JPEG bytes).
- **Automatic launch:** the Linux viewer launches that script itself through WSL interop (`py.exe`), so only one command
  is needed. Windows Python needs `opencv-python`.
- **Avoided option:** `usbipd` passthrough. It needs an admin install, and the WSL kernel usually lacks the UVC driver.

## Depth model (watch tower only)
- **Depth Anything 3** `DA3METRIC-LARGE` (`DepthCode/depth_estimator.py`) runs in `Setup/.venv`. Its depth scales with
  the focal length: from the calibration YAML, otherwise from `--horizontal-fov-degrees`.
- YOLO and depth run in parallel on the same frame. A frame not fully measured within `--max-depth-age` of arriving in
  WSL gets no distances. Depth is never reused for a later frame.
- Images are undistorted before both models when there is a calibration (`FireDepth/calibrate_camera.py`).
- MoGe-2 was tried for running depth on the Jetson; it was dropped because the robot doesn't need depth.

## How to run
- **Laptop:** `Setup/.venv/bin/python FireDepth/fire_depth_view.py` (boxes and distances) or
  `Setup/.venv/bin/python DepthCode/live_view.py` (depth only; **S** saves a 16-bit PNG in millimeters, 0 = no depth).
  Esc quits.
- **Jetson:** see `FireVision/README.md` (`roslaunch fire_vision fire_vision.launch`).
- **Troubleshooting:** "No frames from camera 0." means another app is using the camera or the index is wrong.
  "Address already in use" means an old viewer is still running.

## Open items
- **Independent test set:** the YOLO test set was used to choose the model. Tune on validation data and report
  precision, recall and false positives on fresh recordings (robot and tower views, lighting, no-candle scenes).
- **Hardware check:** measure distance error, latency and how often depth is dropped on the real tower and robot.
- **Jetson:** nothing has run on it yet: ROS, usb_cam and YOLO frame rates are unverified.
