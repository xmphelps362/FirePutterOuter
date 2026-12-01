import socket
import struct
import subprocess
import threading
import time
from pathlib import Path

import cv2
import numpy as np

JPEG_LENGTH_HEADER = struct.Struct(">I")
SENDER_SCRIPT = Path(__file__).resolve().parent / "send_webcam.py"


class WindowsWebcam:
    """WSL can't open USB webcams, so a Windows process captures frames and sends them over TCP."""

    def __init__(self, camera_index: int) -> None:
        self._newest_frame = None
        self._lock = threading.Lock()
        self._server_socket = socket.create_server(("127.0.0.1", 0))
        port = self._server_socket.getsockname()[1]
        sender_path = subprocess.run(["wslpath", "-w", str(SENDER_SCRIPT)], capture_output=True, text=True,
                                     check=True).stdout.strip()
        # Windows processes reject a WSL (UNC) working directory.
        self._sender = subprocess.Popen(["py.exe", sender_path, str(port), str(camera_index)], cwd="/mnt/c")
        threading.Thread(target=self._receive_frames, daemon=True).start()

    def __enter__(self):
        return self

    def __exit__(self, *_) -> None:
        self.close()

    def close(self) -> None:
        self._sender.terminate()
        self._server_socket.close()

    def is_streaming(self) -> bool:
        return self._sender.poll() is None

    def take_newest_frame(self) -> tuple[np.ndarray | None, float]:
        """Returns the frame and its time.monotonic arrival in WSL, or (None, 0.0) if no new frame came."""
        with self._lock:
            newest, self._newest_frame = self._newest_frame, None
        return newest or (None, 0.0)

    def _receive_frames(self) -> None:
        sender_socket, _ = self._server_socket.accept()
        with sender_socket, sender_socket.makefile("rb") as frame_stream:
            while len(header := frame_stream.read(JPEG_LENGTH_HEADER.size)) == JPEG_LENGTH_HEADER.size:
                length = JPEG_LENGTH_HEADER.unpack(header)[0]
                jpeg_bytes = frame_stream.read(length)
                if len(jpeg_bytes) != length:
                    return
                frame = cv2.imdecode(np.frombuffer(jpeg_bytes, np.uint8), cv2.IMREAD_COLOR)
                if frame is not None:
                    with self._lock:
                        self._newest_frame = frame, time.monotonic()
