"""Live annotated video display widget."""

from __future__ import annotations

import cv2
import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QImage, QPainter
from PyQt6.QtWidgets import QWidget


class VideoWidget(QWidget):
    """Displays the annotated BGR frame from StreamingEngine.process_frame()."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(640, 360)
        self.setStyleSheet("background-color: #000000;")
        self._image: QImage | None = None
        self._rgb_buffer: np.ndarray | None = None

    def update_frame(self, frame: np.ndarray) -> None:
        """Convert a BGR numpy frame to QImage and request a repaint."""
        # Keep a reference to the freshly-converted RGB buffer alive for the
        # lifetime of the QImage instead of taking an extra full-frame copy
        # (cvtColor already allocates a new array, so no aliasing risk).
        self._rgb_buffer = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = self._rgb_buffer.shape
        bytes_per_line = ch * w
        self._image = QImage(self._rgb_buffer.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802 (Qt override)
        painter = QPainter(self)
        painter.fillRect(self.rect(), Qt.GlobalColor.black)
        if self._image is not None:
            scaled = self._image.scaled(
                self.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.FastTransformation,
            )
            x = (self.width() - scaled.width()) // 2
            y = (self.height() - scaled.height()) // 2
            painter.drawImage(x, y, scaled)
        painter.end()
