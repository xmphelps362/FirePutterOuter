from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import yaml

MODEL_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL = MODEL_DIR / "fire.engine" if (MODEL_DIR / "fire.engine").exists() else MODEL_DIR / "fire.pt"
MIN_CONFIDENCE = 0.75
BOX_COLORS = {"lit_candle": (0, 0, 255), "unlit_candle": (255, 200, 0)}


@dataclass
class Detection:
    cls: str
    confidence: float
    box: tuple

    @property
    def center(self) -> tuple:
        x1, y1, x2, y2 = self.box
        return ((x1 + x2) / 2, (y1 + y2) / 2)


@dataclass
class FrameResult:
    frame_id: int
    timestamp: float
    width: int
    height: int
    detections: list = field(default_factory=list)


class FireDetector:
    def __init__(self, model_path=DEFAULT_MODEL, conf: float = MIN_CONFIDENCE, imgsz: int = 640, device=0):
        from ultralytics import YOLO

        self.model = YOLO(str(model_path), task="detect")
        self.conf, self.imgsz, self.device = conf, imgsz, device

    def detect(self, frame_bgr: np.ndarray, frame_id: int, timestamp: float | None = None) -> FrameResult:
        result = self.model.predict(frame_bgr, imgsz=self.imgsz, conf=self.conf, device=self.device, verbose=False)[0]
        boxes = result.boxes
        detections = [Detection(result.names[int(cls)], float(confidence), tuple(box))
                      for box, confidence, cls in zip(boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist())]
        height, width = frame_bgr.shape[:2]
        return FrameResult(frame_id, time.time() if timestamp is None else timestamp, width, height, detections)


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
    detections = []
    for i, detection in enumerate(fires.detections):
        detections.append({"class": detection.cls, "confidence": round(detection.confidence, 3),
                           "box": [round(v, 1) for v in detection.box],
                           "center": [round(v, 1) for v in detection.center],
                           "bearing": round(bearing(detection, fires.width), 3),
                           **{name: values[i] for name, values in per_detection.items()}})
    return json.dumps({"frame_id": fires.frame_id, "timestamp": round(fires.timestamp, 3), "width": fires.width,
                       "height": fires.height, "target": target, "detections": detections}, separators=(",", ":"))


def draw_detections(image: np.ndarray, detections: list, notes: list | None = None) -> None:
    for detection, note in zip(detections, notes or [""] * len(detections)):
        x1, y1, x2, y2 = (int(v) for v in detection.box)
        color = BOX_COLORS.get(detection.cls, (0, 255, 0))
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        cv2.putText(image, f"{detection.cls} {detection.confidence:.2f} {note}".rstrip(), (x1, max(12, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
