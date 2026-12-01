from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "YoloFire" / "jetson"))
from fire_detector import DEFAULT_MODEL, MIN_CONFIDENCE, Detection, FireDetector, FrameResult, draw_detections  # noqa: E402, F401


class Rectifier:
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
    calibration = yaml.safe_load(Path(path).read_text())
    camera_matrix = np.reshape(calibration["camera_matrix"]["data"], (3, 3))
    distortion = np.array(calibration["distortion_coefficients"]["data"], dtype=float)
    return Rectifier(camera_matrix, distortion, calibration["image_width"], calibration["image_height"])


def bearing(detection: Detection, image_width: int) -> float:
    return 2 * detection.center[0] / image_width - 1


def lowest_lit_candle(detections: list) -> int | None:
    lit = [i for i, detection in enumerate(detections) if detection.cls == "lit_candle"]
    return max(lit, key=lambda i: detections[i].box[3], default=None)


def detections_json(fires: FrameResult, target: int | None, **per_detection: list) -> str:
    result = fires.to_dict()
    result["target"] = target
    for i, (detection, fire) in enumerate(zip(result["detections"], fires.detections)):
        detection["bearing"] = round(bearing(fire, fires.width), 3)
        for name, values in per_detection.items():
            detection[name] = values[i]
    return json.dumps(result, separators=(",", ":"))
