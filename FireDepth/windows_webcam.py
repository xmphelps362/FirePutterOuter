import socket
import struct
import subprocess
import threading
import time
from pathlib import Path

import cv2
import numpy as np

header = struct.Struct(">I")
senderScript = Path(__file__).resolve().parent / "send_webcam.py"


class WindowsWebcam:
    # WSL can't open USB webcams, so a Windows process reads the camera and sends JPEGs over TCP.

    def __init__(self, cameraIndex):
        self.newest = None
        self.lock = threading.Lock()
        self.server = socket.create_server(("127.0.0.1", 0))
        port = self.server.getsockname()[1]
        senderPath = subprocess.run(["wslpath", "-w", str(senderScript)], capture_output=True, text=True,
                                    check=True).stdout.strip()
        # Windows processes reject a WSL (UNC) working directory.
        self.sender = subprocess.Popen(["py.exe", senderPath, str(port), str(cameraIndex)], cwd="/mnt/c")
        threading.Thread(target=self.receive, daemon=True).start()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        self.sender.terminate()
        self.server.close()

    def isStreaming(self):
        return self.sender.poll() is None

    def newestFrame(self):
        # (image, time.monotonic() when it arrived), or (None, 0.0) if nothing new came in
        with self.lock:
            newest, self.newest = self.newest, None
        return newest or (None, 0.0)

    def receive(self):
        conn, _ = self.server.accept()
        with conn, conn.makefile("rb") as stream:
            while len(head := stream.read(header.size)) == header.size:
                size = header.unpack(head)[0]
                jpeg = stream.read(size)
                if len(jpeg) != size:
                    return
                image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
                if image is not None:
                    with self.lock:
                        self.newest = image, time.monotonic()
