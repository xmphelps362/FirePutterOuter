import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import yaml

modelDir = Path(__file__).resolve().parent
minConfidence = 0.75
boxColors = {"lit_candle": (0, 0, 255), "unlit_candle": (255, 200, 0)}


@dataclass
class Detection:
    cls: str
    confidence: float
    box: tuple

    @property
    def center(self):
        x1, y1, x2, y2 = self.box
        return ((x1 + x2) / 2, (y1 + y2) / 2)


@dataclass
class Frame:
    frameId: int
    timestamp: float
    width: int
    height: int
    detections: list = field(default_factory=list)


class FireDetector:
    def __init__(self, modelPath, conf=minConfidence, imgsz=640, device=0):
        from ultralytics import YOLO

        self.model = YOLO(str(modelPath), task="detect")
        self.conf, self.imgsz, self.device = conf, imgsz, device

    def detect(self, image, frameId, timestamp=None):
        result = self.model.predict(image, imgsz=self.imgsz, conf=self.conf, device=self.device, verbose=False)[0]
        boxes = result.boxes
        detections = [Detection(result.names[int(cls)], float(conf), tuple(box))
                      for box, conf, cls in zip(boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist())]
        height, width = image.shape[:2]
        return Frame(frameId, time.time() if timestamp is None else timestamp, width, height, detections)


class Rectifier:
    def __init__(self, cameraMatrix, distortion, width, height):
        self.size = (width, height)
        self.cameraMatrix, _ = cv2.getOptimalNewCameraMatrix(cameraMatrix, distortion, self.size, 0)
        self.maps = cv2.initUndistortRectifyMap(cameraMatrix, distortion, None, self.cameraMatrix, self.size,
                                                cv2.CV_16SC2)

    def rectify(self, image):
        if image.shape[1::-1] != self.size:
            raise ValueError(f"Calibrated at {self.size[0]}x{self.size[1]}, got {image.shape[1]}x{image.shape[0]}.")
        return cv2.remap(image, *self.maps, cv2.INTER_LINEAR)


def loadCalibration(path):
    calib = yaml.safe_load(Path(path).read_text())
    cameraMatrix = np.reshape(calib["camera_matrix"]["data"], (3, 3))
    distortion = np.array(calib["distortion_coefficients"]["data"], dtype=float)
    return Rectifier(cameraMatrix, distortion, calib["image_width"], calib["image_height"])


def bearing(detection, width):
    return 2 * detection.center[0] / width - 1


def lowestLitCandle(detections):
    lit = [i for i, d in enumerate(detections) if d.cls == "lit_candle"]
    return max(lit, key=lambda i: detections[i].box[3], default=None)


def toJson(frame, target, **extra):
    detections = []
    for i, d in enumerate(frame.detections):
        detections.append({"class": d.cls, "confidence": round(d.confidence, 3),
                           "box": [round(v, 1) for v in d.box],
                           "center": [round(v, 1) for v in d.center],
                           "bearing": round(bearing(d, frame.width), 3),
                           **{key: values[i] for key, values in extra.items()}})
    return json.dumps({"frame_id": frame.frameId, "timestamp": round(frame.timestamp, 3), "width": frame.width,
                       "height": frame.height, "target": target, "detections": detections}, separators=(",", ":"))


def drawBoxes(image, detections, labels=None):
    for d, label in zip(detections, labels or [""] * len(detections)):
        x1, y1, x2, y2 = (int(v) for v in d.box)
        color = boxColors.get(d.cls, (0, 255, 0))
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        cv2.putText(image, f"{d.cls} {d.confidence:.2f} {label}".rstrip(), (x1, max(12, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
