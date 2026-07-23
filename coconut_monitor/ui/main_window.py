"""Top-level QMainWindow orchestrating all panels, threads and the pipeline."""

from __future__ import annotations

import logging
from collections import deque

from PyQt6.QtCore import QUrl
from PyQt6.QtGui import QAction, QDesktopServices
from PyQt6.QtWidgets import (
    QGridLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QStatusBar,
    QWidget,
)

from config import AppConfig, save_config
from frame_sync import FrameGPSSync
from report_generator import ReportGenerator
from session_logger import SessionLogger
from streaming_engine import StreamingConfig, StreamingEngine
from telemetry_reader import TelemetryReaderThread
from video_capture import VideoCaptureThread

from ui.control_panel import ControlPanel
from ui.map_widget import MapWidget
from ui.settings_dialog import SettingsDialog
from ui.stats_panel import StatsPanel
from ui.video_widget import VideoWidget

logger = logging.getLogger(__name__)


class MainWindow(QMainWindow):
    """Central orchestrator: owns threads, pipeline glue, and all UI panels."""

    def __init__(self, config: AppConfig):
        super().__init__()
        self.config = config
        self.setWindowTitle("Coconut Palm Health Monitor")
        self.setStyleSheet("background-color: #1a1a2e;")
        self.resize(1024, 680)

        self.engine = self._build_engine(config)
        self.sync = FrameGPSSync(max_fix_age_s=config.max_fix_age_s)
        self.logger_ = SessionLogger(config.output_dir)
        self.report_generator = ReportGenerator(template_dir="assets/templates/")

        self._video_thread: VideoCaptureThread | None = None
        self._telemetry_thread: TelemetryReaderThread | None = None
        self._session_active = False
        self._fps_samples: deque[float] = deque(maxlen=30)
        self._last_categories: dict[int, str] = {}

        self._build_ui()
        self._build_menu()

    # ------------------------------------------------------------------
    def _build_engine(self, config: AppConfig) -> StreamingEngine:
        streaming_config = StreamingConfig(
            tree_model_path=config.tree_model_path,
            tree_conf=config.tree_conf,
            min_crown_px_for_classification=config.min_crown_px,
            vote_window=config.vote_window,
            high_threshold=config.high_threshold,
            mid_threshold=config.mid_threshold,
            max_frame_width=config.max_frame_width,
        )
        return StreamingEngine(streaming_config)

    def _build_ui(self) -> None:
        central = QWidget()
        layout = QGridLayout(central)

        self.video_widget = VideoWidget()
        self.stats_panel = StatsPanel()
        self.control_panel = ControlPanel()
        self.map_widget = MapWidget()

        layout.addWidget(self.video_widget, 0, 0, 1, 1)
        layout.addWidget(self.stats_panel, 0, 1, 1, 1)
        layout.addWidget(self.control_panel, 1, 1, 1, 1)
        layout.addWidget(self.map_widget, 2, 1, 1, 1)
        layout.setColumnStretch(0, 3)
        layout.setColumnStretch(1, 1)

        self.setCentralWidget(central)

        self.control_panel.start_requested.connect(self.start_session)
        self.control_panel.stop_requested.connect(self.stop_session)
        self.control_panel.export_requested.connect(self.export_report_now)

        status_bar = QStatusBar()
        self.stream_status_label = QLabel("Stream: disconnected")
        self.gps_status_label = QLabel("GPS: no fix")
        self.fps_label = QLabel("FPS: 0.0")
        status_bar.addWidget(self.stream_status_label)
        status_bar.addWidget(self.gps_status_label)
        status_bar.addPermanentWidget(self.fps_label)
        self.setStatusBar(status_bar)

    def _build_menu(self) -> None:
        menu_bar = self.menuBar()

        file_menu = menu_bar.addMenu("File")
        settings_action = QAction("Settings", self)
        settings_action.triggered.connect(self.open_settings)
        file_menu.addAction(settings_action)

        exit_action = QAction("Exit", self)
        exit_action.triggered.connect(self._exit_app)
        file_menu.addAction(exit_action)

        session_menu = menu_bar.addMenu("Session")
        start_action = QAction("Start", self)
        start_action.triggered.connect(self.start_session)
        session_menu.addAction(start_action)

        stop_action = QAction("Stop", self)
        stop_action.triggered.connect(self.stop_session)
        session_menu.addAction(stop_action)

        export_action = QAction("Export Report Now", self)
        export_action.triggered.connect(self.export_report_now)
        session_menu.addAction(export_action)

        help_menu = menu_bar.addMenu("Help")
        about_action = QAction("About", self)
        about_action.triggered.connect(self._show_about)
        help_menu.addAction(about_action)

    # ------------------------------------------------------------------
    # Session lifecycle
    # ------------------------------------------------------------------
    def start_session(self) -> None:
        if self._session_active:
            return

        # Rebuild engine and sync buffer fresh for every session so that
        # tracks, geotags, counts, and GPS history from the previous session
        # never bleed into the new one.  Also picks up any config changes the
        # user made in Settings between sessions.
        self.engine = self._build_engine(self.config)
        self.sync = FrameGPSSync(max_fix_age_s=self.config.max_fix_age_s)

        if not self.engine.model_loaded:
            QMessageBox.warning(
                self,
                "Model Not Found",
                f"Tree crown model could not be loaded from:\n"
                f"{self.config.tree_model_path}\n\n"
                "Detection will be disabled until a valid path is set in Settings.",
            )

        self.logger_ = SessionLogger(self.config.output_dir)
        self._last_categories = {}
        self._plotted_geotags = set()
        self.map_widget.clear()

        self._video_thread = VideoCaptureThread(self.config.rtmp_url, self.config.target_fps)
        self._video_thread.frame_ready.connect(self._on_frame_ready)
        self._video_thread.stream_error.connect(self._on_stream_error)
        self._video_thread.stream_connected.connect(lambda: self.control_panel.set_video_connected(True))
        self._video_thread.start()

        self._telemetry_thread = TelemetryReaderThread(self.config.serial_port, self.config.serial_baud)
        self._telemetry_thread.fix_ready.connect(self._on_fix_ready)
        self._telemetry_thread.telemetry_error.connect(self._on_telemetry_error)
        self._telemetry_thread.telemetry_connected.connect(lambda: self.control_panel.set_gps_fix(True))
        self._telemetry_thread.start()

        self._session_active = True
        self.control_panel.set_session_active(True)
        self.stream_status_label.setText("Stream: connecting...")
        self.gps_status_label.setText("GPS: connecting...")

    def stop_session(self) -> None:
        if not self._session_active:
            return

        if self._video_thread is not None:
            self._video_thread.stop()
            self._video_thread.wait(2000)
            self._video_thread = None

        if self._telemetry_thread is not None:
            self._telemetry_thread.stop()
            self._telemetry_thread.wait(2000)
            self._telemetry_thread = None

        self._session_active = False
        self.control_panel.set_session_active(False)
        self.control_panel.set_video_connected(False)
        self.control_panel.set_gps_fix(False)
        self.stream_status_label.setText("Stream: disconnected")
        self.gps_status_label.setText("GPS: no fix")

        self._finalize_and_export()

    def _finalize_and_export(self) -> None:
        summary = self.engine.export_session_summary()
        csv_path = self.logger_.export_csv()
        geojson_path = self.logger_.export_geojson(summary)
        self.logger_.export_summary_json(summary)
        report_path = self.report_generator.generate(
            summary, self.logger_.session_dir, csv_path, geojson_path
        )
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(report_path)))

    def export_report_now(self) -> None:
        try:
            self._finalize_and_export()
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed to export report")
            QMessageBox.warning(self, "Export Failed", str(exc))

    # ------------------------------------------------------------------
    # Pipeline slots
    # ------------------------------------------------------------------
    def _on_frame_ready(self, frame, ts: float) -> None:
        fix = self.sync.get_fix_for_frame(ts)
        annotated, stats = self.engine.process_frame(frame, fix)

        self.video_widget.update_frame(annotated)
        self.stats_panel.update(stats)
        self._update_fps()
        self._log_category_changes(fix)

    def _on_fix_ready(self, fix) -> None:
        self.sync.push_fix(fix)
        self.map_widget.update_drone_position(fix.lat, fix.lon)
        self.control_panel.set_gps_fix(True)
        self.gps_status_label.setText("GPS: fix acquired")

        for track in self.engine._tracks.values():  # noqa: SLF001 - internal read for UI sync
            if track.geotag is not None:
                self._sync_map_marker(track)

    def _sync_map_marker(self, track) -> None:
        key = track.track_id
        if getattr(self, "_plotted_geotags", None) is None:
            self._plotted_geotags = set()
        if key not in self._plotted_geotags and track.geotag is not None:
            lat, lon = track.geotag
            if track.category == "HIGH":
                self.map_widget.add_high_risk_marker(lat, lon, track.track_id)
            elif track.category == "MID":
                self.map_widget.add_mid_risk_marker(lat, lon, track.track_id)
            self._plotted_geotags.add(key)

    def _on_stream_error(self, msg: str) -> None:
        self.control_panel.set_video_connected(False)
        self.stream_status_label.setText(f"Stream: {msg}")
        QMessageBox.warning(self, "Video Stream Error", msg)

    def _on_telemetry_error(self, msg: str) -> None:
        self.control_panel.set_gps_fix(False)
        self.gps_status_label.setText(f"GPS: {msg}")
        QMessageBox.warning(self, "Telemetry Error", msg)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _update_fps(self) -> None:
        import time

        now = time.time()
        self._fps_samples.append(now)
        if len(self._fps_samples) >= 2:
            span = self._fps_samples[-1] - self._fps_samples[0]
            if span > 0:
                fps = (len(self._fps_samples) - 1) / span
                self.fps_label.setText(f"FPS: {fps:.1f}")

    def _log_category_changes(self, fix) -> None:
        """Log any tracks whose category changed this frame.

        ``fix`` is the TelemetryFix synced to the current frame — used as the
        position for LOW-risk tracks (which have no projected geotag).  HIGH
        and MID tracks use ``track.geotag`` inside SessionLogger, so the value
        of ``fix`` for those is only used as a fallback when geotagging hasn't
        fired yet (e.g. telemetry was momentarily absent).
        """
        for track in self.engine._tracks.values():  # noqa: SLF001
            previous = self._last_categories.get(track.track_id)
            if previous != track.category:
                self.logger_.log_track(track, fix)
                self._last_categories[track.track_id] = track.category

    def open_settings(self) -> None:
        dialog = SettingsDialog(self.config, self)
        dialog.config_changed.connect(self._on_config_changed)
        dialog.exec()

    def _on_config_changed(self, new_config: AppConfig) -> None:
        self.config = new_config
        self.engine = self._build_engine(new_config)
        save_config(new_config)

    def _show_about(self) -> None:
        QMessageBox.about(
            self,
            "About Coconut Palm Health Monitor",
            "Coconut Palm Health Monitor v1.0.0\n\n"
            "Real-time aerial health monitoring of coconut palm trees using "
            "live drone video and GPS telemetry.",
        )

    def _exit_app(self) -> None:
        self.stop_session()
        self.close()

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt override)
        if self._session_active:
            self.stop_session()
        event.accept()



