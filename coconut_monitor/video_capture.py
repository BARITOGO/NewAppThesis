"""Background RTMP video capture thread.

Reads frames from a local RTMP server (e.g. MediaMTX) and emits them to the
UI pipeline via Qt signals. Runs entirely off the main/UI thread.
"""

from __future__ import annotations

import logging
import threading
import time

import cv2
import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal

logger = logging.getLogger(__name__)

MAX_CONSECUTIVE_FAILURES = 30


class VideoCaptureThread(QThread):
    """Reads frames from an RTMP stream in the background."""

    frame_ready = pyqtSignal(np.ndarray, float)
    stream_error = pyqtSignal(str)
    stream_connected = pyqtSignal()

    def __init__(self, rtmp_url: str, target_fps: int = 30, parent=None):
        super().__init__(parent)
        self.rtmp_url = rtmp_url
        self.target_fps = target_fps
        self._stop_event = threading.Event()
        self._cap: cv2.VideoCapture | None = None

    def run(self) -> None:
        # Allow a plain integer (e.g. "0") or "webcam:0" to open a local
        # camera instead of an RTMP stream, for quick local model testing.
        source = self.rtmp_url.strip()
        camera_index: int | None = None
        if source.lower().startswith("webcam:"):
            camera_index = int(source.split(":", 1)[1])
        elif source.isdigit():
            camera_index = int(source)

        if camera_index is not None:
            logger.debug("Opening local camera index: %s", camera_index)
            self._cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        else:
            logger.debug("Opening RTMP stream: %s", self.rtmp_url)
            self._cap = cv2.VideoCapture(self.rtmp_url, cv2.CAP_FFMPEG)
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not self._cap.isOpened():
            msg = f"Could not open video source: {self.rtmp_url}"
            logger.warning(msg)
            self.stream_error.emit(msg)
            return

        consecutive_failures = 0
        connected = False
        frame_interval = 1.0 / self.target_fps if self.target_fps > 0 else 0.0

        while not self._stop_event.is_set():
            loop_start = time.time()
            ok, frame = self._cap.read()

            if ok and frame is not None:
                consecutive_failures = 0
                if not connected:
                    connected = True
                    logger.debug("RTMP stream connected: %s", self.rtmp_url)
                    self.stream_connected.emit()
                self.frame_ready.emit(frame, time.time())
            else:
                consecutive_failures += 1
                logger.debug(
                    "Frame read failed (%d/%d)",
                    consecutive_failures,
                    MAX_CONSECUTIVE_FAILURES,
                )
                if consecutive_failures > MAX_CONSECUTIVE_FAILURES:
                    msg = "Stream lost"
                    logger.warning(msg)
                    self.stream_error.emit(msg)
                    break

            if frame_interval:
                elapsed = time.time() - loop_start
                remaining = frame_interval - elapsed
                if remaining > 0:
                    time.sleep(remaining)

        if self._cap is not None:
            self._cap.release()
            logger.debug("RTMP capture released: %s", self.rtmp_url)

    def stop(self) -> None:
        """Signal the run loop to exit cleanly."""
        self._stop_event.set()
