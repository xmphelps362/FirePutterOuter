"""python -m pytest FireVision/tests (needs numpy, opencv and pyyaml, not ROS or the model)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fire_vision import Detection, FrameResult, bearing, detections_json, load_calibration, lowest_lit_candle  # noqa: E402

CAMERA_MATRIX = [500.0, 0, 320, 0, 500, 240, 0, 0, 1]
DISTORTION = [-0.3, 0.1, 0, 0, 0]


def write_calibration(path: Path, width: int = 640, height: int = 480) -> str:
    path.write_text(yaml.safe_dump({"image_width": width, "image_height": height,
                                    "camera_matrix": {"rows": 3, "cols": 3, "data": CAMERA_MATRIX},
                                    "distortion_coefficients": {"rows": 1, "cols": 5, "data": DISTORTION}}))
    return str(path)


def test_bearing():
    assert bearing(Detection("lit_candle", 0.9, (300, 220, 340, 260)), 640) == pytest.approx(0.0)
    assert bearing(Detection("lit_candle", 0.9, (0, 0, 0, 0)), 640) == pytest.approx(-1.0)


def test_lowest_lit_candle():
    unlit = Detection("unlit_candle", 0.99, (0, 400, 10, 470))
    high = Detection("lit_candle", 0.95, (300, 100, 320, 150))
    low = Detection("lit_candle", 0.5, (500, 300, 520, 350))
    assert lowest_lit_candle([unlit, high, low]) == 2
    assert lowest_lit_candle([unlit]) is None


def test_detections_json():
    fires = FrameResult(7, 12.5, 640, 480, [Detection("lit_candle", 0.9, (300, 220, 340, 260))])
    result = json.loads(detections_json(fires, 0, distance=[1.2]))
    assert result["frame_id"] == 7 and result["timestamp"] == 12.5 and result["target"] == 0
    assert result["detections"][0]["bearing"] == 0.0 and result["detections"][0]["distance"] == 1.2


def test_calibration_must_match_image_size(tmp_path):
    rectifier = load_calibration(write_calibration(tmp_path / "camera.yaml"))
    assert rectifier.rectify(np.zeros((480, 640, 3), np.uint8)).shape == (480, 640, 3)
    with pytest.raises(ValueError):
        rectifier.rectify(np.zeros((720, 1280, 3), np.uint8))
