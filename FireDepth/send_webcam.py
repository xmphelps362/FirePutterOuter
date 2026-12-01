import socket
import struct
import sys
import time

import cv2

header = struct.Struct(">I")
timeout = 2.0


def main():
    port, cameraIndex = int(sys.argv[1]), int(sys.argv[2])
    conn = socket.create_connection(("127.0.0.1", port))
    cam = cv2.VideoCapture(cameraIndex, cv2.CAP_DSHOW)
    try:
        lastFrame = time.monotonic()
        while time.monotonic() - lastFrame < timeout:
            ok, image = cam.read()
            if not ok:
                time.sleep(0.05)
                continue
            lastFrame = time.monotonic()
            jpeg = cv2.imencode(".jpg", image)[1].tobytes()
            try:
                conn.sendall(header.pack(len(jpeg)) + jpeg)
            except ConnectionError:
                return
        sys.exit(f"No frames from camera {cameraIndex}.")
    finally:
        cam.release()
        conn.close()


if __name__ == "__main__":
    main()
