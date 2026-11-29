"""Candle detection helpers shared by the robot node and the watch tower: camera calibration, bearing and the
JSON each frame is published as. Imports nothing heavy, so the robot needs no depth model."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "YoloFire" / "jetson"))
from detect_camera import DEFAULT_MODEL as DEFAULT_FIRE_MODEL  # noqa: E402, F401
from fire_detector import Detection, FireDetector, FrameResult  # noqa: E402, F401


class Rectifier:
    """Removes lens distortion. Detections and depth on the rectified image use `camera_matrix`."""

    def __init__(self, camera_matrix: np.ndarray, distortion: np.ndarray, width: int, height: int) -> None:
        self.size = (width, height)
        self.camera_matrix, _ = cv2.getOptimalNewCameraMatrix(camera_matrix, distortion, self.size, 0)
        self._maps = cv2.initUndistortRectifyMap(camera_matrix, distortion, None, self.camera_matrix, self.size,
                                                 cv2.CV_16SC2)

    def rectify(self, frame: np.ndarray) -> np.ndarray:
        if frame.shape[1::-1] != self.size:
            raise ValueError(f"Calibrated at {self.size[0]}x{self.size[1]}, got {frame.shape[1]}x{frame.shape[0]}.")
        return cv2.remap(frame, *self._maps, cv2.INTER_LINEAR)


def load_calibration(path: str) -> Rectifier:
    """Reads the YAML that ROS camera_calibration or calibrate_camera.py writes."""
    calibration = yaml.safe_load(Path(path).read_text())
    camera_matrix = np.reshape(calibration["camera_matrix"]["data"], (3, 3))
    distortion = np.array(calibration["distortion_coefficients"]["data"], dtype=float)
    return Rectifier(camera_matrix, distortion, calibration["image_width"], calibration["image_height"])


def bearing(detection: Detection, image_width: int) -> float:
    """-1 at the left edge of the image, 1 at the right edge."""
    return 2 * detection.center[0] / image_width - 1


def lowest_lit_candle(detections: list) -> int | None:
    """Without depth, the lit candle lowest in the image is the nearest one on the floor, as long as the camera looks
    over the floor rather than up at it."""
    lit = [i for i, detection in enumerate(detections) if detection.cls == "lit_candle"]
    return max(lit, key=lambda i: detections[i].box[3], default=None)


def detections_json(fires: FrameResult, target: int | None, **per_detection: list) -> str:
    """FrameResult.to_json plus each candle's bearing and any lists passed in, e.g. distance=[...]."""
    result = json.loads(fires.to_json())
    result["target"] = target
    for i, (detection, fire) in enumerate(zip(result["detections"], fires.detections)):
        detection["bearing"] = round(bearing(fire, fires.width), 3)
        for name, values in per_detection.items():
            detection[name] = values[i]
    return json.dumps(result, separators=(",", ":"))
