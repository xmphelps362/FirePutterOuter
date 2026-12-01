import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO_DIR / "DepthCode"), str(REPO_DIR / "FireVision")]

from depth_estimator import MetricDepthEstimator  # noqa: E402
from fire_depth import FireDepth  # noqa: E402
from fire_vision import DEFAULT_MODEL, MIN_CONFIDENCE, FireDetector, draw_detections, load_calibration  # noqa: E402
from live_view import color_scale, depth_heatmap  # noqa: E402
from windows_webcam import WindowsWebcam  # noqa: E402

ESCAPE_KEY = 27


def main() -> None:
    parser = argparse.ArgumentParser(description="Watch tower: candle detection with distances from the webcam. "
                                                 "Prints one JSON line per frame.")
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--fire-model", default=str(DEFAULT_MODEL))
    parser.add_argument("--confidence", type=float, default=MIN_CONFIDENCE)
    parser.add_argument("--calibration", help="YAML from calibrate_camera.py. Without it, --horizontal-fov-degrees.")
    parser.add_argument("--horizontal-fov-degrees", type=float, default=65.0)
    parser.add_argument("--processing-resolution", type=int, default=392, help="Lower is faster. Multiple of 14.")
    parser.add_argument("--max-depth-age", type=float, default=0.5,
                        help="Skip depth for frames older than this many seconds.")
    parser.add_argument("--max-display-meters", type=float, default=4.0)
    args = parser.parse_args()

    print("Loading models...")
    fire_depth = FireDepth(FireDetector(args.fire_model, conf=args.confidence),
                           MetricDepthEstimator(args.processing_resolution),
                           load_calibration(args.calibration) if args.calibration else None,
                           args.horizontal_fov_degrees, args.max_depth_age)
    print("Esc to quit.")
    frame_id, last_time = 0, time.monotonic()
    with WindowsWebcam(args.camera_index) as webcam:
        while webcam.is_streaming() and cv2.waitKey(1) & 0xFF != ESCAPE_KEY:
            frame_bgr, arrived_at = webcam.take_newest_frame()
            if frame_bgr is None:
                continue
            measurement = fire_depth.measure(frame_bgr, frame_id, arrived_at)
            frame_id += 1
            print(measurement.to_json(), flush=True)

            image = measurement.frame_bgr
            if measurement.depth_meters is None:
                heatmap = np.zeros_like(image)
            else:
                heatmap = depth_heatmap(measurement.depth_meters, args.max_display_meters)
            notes = ["no depth" if d is None else f"{d:.2f} m" for d in measurement.distances]
            draw_detections(image, measurement.fires.detections, notes)
            draw_detections(heatmap, measurement.fires.detections, notes)
            now = time.monotonic()
            if now > last_time:
                cv2.putText(image, f"{1 / (now - last_time):.1f} fps", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (255, 255, 255), 2)
            last_time = now
            cv2.imshow("Fire depth", np.hstack([image, heatmap, color_scale(heatmap.shape[0], args.max_display_meters)]))


if __name__ == "__main__":
    main()
