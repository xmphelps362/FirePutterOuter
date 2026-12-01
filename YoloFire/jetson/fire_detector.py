from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

EXPORT_DIR = Path(__file__).resolve().parent.parent / "export"
DEFAULT_MODEL = EXPORT_DIR / "fire.engine" if (EXPORT_DIR / "fire.engine").exists() else EXPORT_DIR / "fire.pt"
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

    def to_dict(self) -> dict:
        return {
            "frame_id": self.frame_id,
            "timestamp": round(self.timestamp, 3),
            "width": self.width,
            "height": self.height,
            "detections": [
                {
                    "class": detection.cls,
                    "confidence": round(float(detection.confidence), 3),
                    "box": [round(float(v), 1) for v in detection.box],
                    "center": [round(float(v), 1) for v in detection.center],
                }
                for detection in self.detections
            ],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), separators=(",", ":"))


def draw_detections(image: np.ndarray, detections: list, notes: list | None = None) -> None:
    for detection, note in zip(detections, notes or [""] * len(detections)):
        x1, y1, x2, y2 = (int(v) for v in detection.box)
        color = BOX_COLORS.get(detection.cls, (0, 255, 0))
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        cv2.putText(image, f"{detection.cls} {detection.confidence:.2f} {note}".rstrip(), (x1, max(12, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)


class FireDetector:
    def __init__(self, model_path: str, imgsz: int = 640, conf: float = MIN_CONFIDENCE, device=0):
        from ultralytics import YOLO

        self.model = YOLO(model_path, task="detect")
        self.imgsz = imgsz
        self.conf = conf
        self.device = device

    def detect(self, frame: np.ndarray, frame_id: int, timestamp: float | None = None,
               color: str = "bgr") -> FrameResult:
        if color not in ("bgr", "rgb"):
            raise ValueError("color must be 'bgr' or 'rgb'")
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(f"expected an HxWx3 color frame, got shape {frame.shape}")
        if color == "rgb":
            frame = np.ascontiguousarray(frame[..., ::-1])
        height, width = frame.shape[:2]
        result = self.model.predict(frame, imgsz=self.imgsz, conf=self.conf, device=self.device, verbose=False)[0]
        boxes = result.boxes
        detections = [Detection(result.names[int(cls)], float(confidence), tuple(box))
                      for box, confidence, cls in zip(boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist())]
        return FrameResult(frame_id, time.time() if timestamp is None else timestamp, width, height, detections)
