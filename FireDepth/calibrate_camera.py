import argparse

import cv2
import numpy as np
import yaml

from windows_webcam import WindowsWebcam

escKey, spaceKey = 27, 32
enterKeys = (10, 13)
minViews = 15


def main():
    parser = argparse.ArgumentParser(description="Calibrates the tower webcam from a printed checkerboard and writes "
                                                 "the same YAML as ROS camera_calibration.")
    parser.add_argument("output", help="e.g. tower_camera.yaml")
    parser.add_argument("--camera-index", dest="cameraIndex", type=int, default=0)
    parser.add_argument("--corners", default="9x6", help="inner corners: a board of 10x7 squares has 9x6")
    parser.add_argument("--square-meters", dest="squareSize", type=float, default=0.025)
    args = parser.parse_args()

    cols, rows = (int(n) for n in args.corners.split("x"))
    board = np.zeros((rows * cols, 3), np.float32)
    board[:, :2] = np.mgrid[:cols, :rows].T.reshape(-1, 2) * args.squareSize
    views, gray, wantSave = [], None, False
    print(f"Hold the board still at different places, distances and tilts, filling the edges too. "
          f"Space saves a view, Enter calibrates once there are {minViews}, Esc quits.")
    with WindowsWebcam(args.cameraIndex) as webcam:
        while webcam.isStreaming():
            key = cv2.waitKey(1) & 0xFF
            if key == escKey:
                return
            if key in enterKeys and len(views) >= minViews:
                break
            wantSave = wantSave or key == spaceKey
            image, _ = webcam.newestFrame()
            if image is None:
                continue
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            found, corners = cv2.findChessboardCorners(gray, (cols, rows))
            if found and wantSave:
                views.append(cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1),
                                              (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)))
            wantSave = False
            cv2.drawChessboardCorners(image, (cols, rows), corners, found)
            cv2.putText(image, f"{len(views)}/{minViews}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow("Calibration", image)
    if len(views) < minViews:
        return

    height, width = gray.shape
    error, cameraMatrix, distortion, _, _ = cv2.calibrateCamera([board] * len(views), views, (width, height),
                                                                None, None)
    print(f"Reprojection error {error:.2f} px (under 0.5 is good)")
    calib = {"image_width": width, "image_height": height,
             "camera_matrix": {"rows": 3, "cols": 3, "data": cameraMatrix.ravel().tolist()},
             "distortion_model": "plumb_bob",
             "distortion_coefficients": {"rows": 1, "cols": 5, "data": distortion.ravel().tolist()}}
    with open(args.output, "w") as f:
        yaml.safe_dump(calib, f, sort_keys=False)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
