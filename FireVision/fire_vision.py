import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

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
    def __init__(self, modelPath, conf=minConfidence, imgsz=640, device="auto"):
        import torch
        from ultralytics import YOLO

        onnx = str(modelPath).endswith(".onnx")
        if onnx:
            import onnxruntime
            getattr(onnxruntime, "preload_dlls", lambda: None)()
        if device == "auto":
            device = 0 if torch.cuda.is_available() else "cpu"
        self.model = YOLO(str(modelPath), task="detect")
        self.conf, self.imgsz = conf, imgsz
        self.device = int(device) if str(device).isdigit() else device
        self.detect(np.zeros((imgsz, imgsz, 3), np.uint8), -1)
        backend = self.model.predictor.model
        self.gpu = "CUDAExecutionProvider" in backend.session.get_providers() if onnx else self.device != "cpu"

    def detect(self, image, frameId, timestamp=None):
        result = self.model.predict(image, imgsz=self.imgsz, conf=self.conf, device=self.device, verbose=False)[0]
        boxes = result.boxes
        detections = [Detection(result.names[int(cls)], float(conf), tuple(box))
                      for box, conf, cls in zip(boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist())]
        height, width = image.shape[:2]
        return Frame(frameId, time.time() if timestamp is None else timestamp, width, height, detections)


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
