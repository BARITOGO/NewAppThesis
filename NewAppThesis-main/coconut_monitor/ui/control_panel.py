"""Session controls and connection status indicators."""

from __future__ import annotations

from PyQt6.QtCore import QTimer, pyqtSignal
from PyQt6.QtWidgets import QLabel, QPushButton, QVBoxLayout, QWidget


class ControlPanel(QWidget):
    """Start/Stop/Export controls plus stream & GPS status indicators."""

    start_requested = pyqtSignal()
    stop_requested = pyqtSignal()
    export_requested = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        self.start_button = QPushButton("Start Session")
        self.start_button.setStyleSheet(
            "background-color: #1a5c1a; font-size: 16px; font-weight: bold; padding: 12px;"
        )
        self.start_button.clicked.connect(self.start_requested.emit)

        self.stop_button = QPushButton("Stop Session")
        self.stop_button.setStyleSheet(
            "background-color: #8b0000; font-size: 16px; font-weight: bold; padding: 12px;"
        )
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(self.stop_requested.emit)

        self.export_button = QPushButton("Export Report")
        self.export_button.clicked.connect(self.export_requested.emit)

        self.video_status_label = QLabel("\u25cf DISCONNECTED")
        self.video_status_label.setStyleSheet("color: #ff4444; font-weight: bold;")

        self.gps_status_label = QLabel("\u25cf NO FIX")
        self.gps_status_label.setStyleSheet("color: #ff4444; font-weight: bold;")

        self.duration_label = QLabel("00:00:00")
        self.duration_label.setStyleSheet("font-size: 20px; font-weight: bold;")

        layout.addWidget(self.start_button)
        layout.addWidget(self.stop_button)
        layout.addWidget(self.export_button)
        layout.addWidget(self.video_status_label)
        layout.addWidget(self.gps_status_label)
        layout.addWidget(QLabel("Session Duration:"))
        layout.addWidget(self.duration_label)

        self._elapsed_seconds = 0
        self._timer = QTimer(self)
        self._timer.setInterval(1000)
        self._timer.timeout.connect(self._tick)

    # ------------------------------------------------------------------
    def set_session_active(self, active: bool) -> None:
        self.start_button.setEnabled(not active)
        self.stop_button.setEnabled(active)
        if active:
            self._elapsed_seconds = 0
            self.duration_label.setText("00:00:00")
            self._timer.start()
        else:
            self._timer.stop()

    def set_video_connected(self, connected: bool) -> None:
        if connected:
            self.video_status_label.setText("\u25cf CONNECTED")
            self.video_status_label.setStyleSheet("color: #44ff44; font-weight: bold;")
        else:
            self.video_status_label.setText("\u25cf DISCONNECTED")
            self.video_status_label.setStyleSheet("color: #ff4444; font-weight: bold;")

    def set_gps_fix(self, has_fix: bool) -> None:
        if has_fix:
            self.gps_status_label.setText("\u25cf FIX")
            self.gps_status_label.setStyleSheet("color: #44ff44; font-weight: bold;")
        else:
            self.gps_status_label.setText("\u25cf NO FIX")
            self.gps_status_label.setStyleSheet("color: #ff4444; font-weight: bold;")

    def _tick(self) -> None:
        self._elapsed_seconds += 1
        h, rem = divmod(self._elapsed_seconds, 3600)
        m, s = divmod(rem, 60)
        self.duration_label.setText(f"{h:02d}:{m:02d}:{s:02d}")
