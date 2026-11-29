import argparse
import time

import cv2
import numpy as np

from fire_depth import FireDepth
from depth_estimator import MetricDepthEstimator
from fire_vision import DEFAULT_FIRE_MODEL, FireDetector, load_calibration
from live_view import color_scale, depth_heatmap
from windows_webcam import WindowsWebcam

ESCAPE_KEY = 27
BOX_COLORS = {"lit_candle": (0, 0, 255), "unlit_candle": (255, 200, 0)}


def draw_fires(image: np.ndarray, detections: list, positions: list) -> None:
    for detection, position in zip(detections, positions):
        x1, y1, x2, y2 = (int(v) for v in detection.box)
        color = BOX_COLORS.get(detection.cls, (0, 255, 0))
        distance = "no depth" if position is None else f"{np.linalg.norm(position):.2f} m"
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        cv2.putText(image, f"{detection.cls} {detection.confidence:.2f} {distance}", (x1, max(12, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Watch tower: candle detection with distances from the webcam. "
                                                 "Prints one JSON line per frame.")
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--fire-model", default=str(DEFAULT_FIRE_MODEL))
    parser.add_argument("--confidence", type=float, default=0.3)
    parser.add_argument("--calibration", help="YAML from calibrate_camera.py. Without it, --horizontal-fov-degrees.")
    parser.add_argument("--horizontal-fov-degrees", type=float, default=65.0)
    parser.add_argument("--processing-resolution", type=int, default=392, help="Lower is faster. Multiple of 14.")
    parser.add_argument("--max-depth-age", type=float, default=0.5, help="Seconds from a frame arriving in WSL until its depth is too late.")
    parser.add_argument("--max-display-meters", type=float, default=4.0)
    arguments = parser.parse_args()

    print("Loading models...")
    fire_depth = FireDepth(FireDetector(arguments.fire_model, conf=arguments.confidence),
                           MetricDepthEstimator(arguments.processing_resolution),
                           load_calibration(arguments.calibration) if arguments.calibration else None,
                           arguments.horizontal_fov_degrees, arguments.max_depth_age)
    webcam = WindowsWebcam(arguments.camera_index)
    print("Esc to quit.")
    frame_id, previous_frame_time = 0, time.monotonic()
    while webcam.is_streaming() and cv2.waitKey(1) != ESCAPE_KEY:
        frame_bgr, arrived_at = webcam.take_newest_frame()
        if frame_bgr is None:
            continue
        measurement = fire_depth.measure(frame_bgr, frame_id, arrived_at)
        frame_id += 1
        print(measurement.to_json(), flush=True)

        fires = measurement.fires
        image = measurement.frame_bgr.copy()  # the depth thread may still be reading it
        depth_meters = measurement.depth_meters
        heatmap = depth_heatmap(np.full(image.shape[:2], np.nan) if depth_meters is None else depth_meters,
                                arguments.max_display_meters)
        draw_fires(image, fires.detections, measurement.positions)
        draw_fires(heatmap, fires.detections, measurement.positions)
        frames_per_second = 1 / (time.monotonic() - previous_frame_time)
        previous_frame_time = time.monotonic()
        cv2.putText(image, f"{frames_per_second:.1f} fps", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow("Fire depth", np.hstack([image, heatmap, color_scale(heatmap.shape[0], arguments.max_display_meters)]))


if __name__ == "__main__":
    main()
