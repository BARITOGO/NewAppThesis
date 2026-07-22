"""Modal dialog for editing all AppConfig fields, with live validation."""

from __future__ import annotations

from pathlib import Path

import serial.tools.list_ports
from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from config import AppConfig, save_config

BAUD_RATES = ["9600", "19200", "38400", "57600", "115200", "230400"]


class SettingsDialog(QDialog):
    """Tabbed dialog for editing connection, detection and path settings."""

    config_changed = pyqtSignal(object)  # emits AppConfig

    def __init__(self, config: AppConfig, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self.setMinimumWidth(420)
        self._config = config

        layout = QVBoxLayout(self)
        tabs = QTabWidget(self)
        layout.addWidget(tabs)

        tabs.addTab(self._build_connection_tab(config), "Connection")
        tabs.addTab(self._build_detection_tab(config), "Detection")
        tabs.addTab(self._build_paths_tab(config), "Paths")

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._on_save)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    # ------------------------------------------------------------------
    # Tab builders
    # ------------------------------------------------------------------
    def _build_connection_tab(self, config: AppConfig) -> QWidget:
        widget = QWidget()
        form = QFormLayout(widget)

        self.rtmp_edit = QLineEdit(config.rtmp_url)
        form.addRow("RTMP URL:", self.rtmp_edit)

        self.port_combo = QComboBox()
        self.port_combo.setEditable(True)
        available_ports = [p.device for p in serial.tools.list_ports.comports()]
        if config.serial_port not in available_ports:
            available_ports.insert(0, config.serial_port)
        self.port_combo.addItems(available_ports)
        self.port_combo.setCurrentText(config.serial_port)
        form.addRow("Serial Port:", self.port_combo)

        self.baud_combo = QComboBox()
        self.baud_combo.setEditable(True)
        self.baud_combo.addItems(BAUD_RATES)
        self.baud_combo.setCurrentText(str(config.serial_baud))
        form.addRow("Baud Rate:", self.baud_combo)

        return widget

    def _build_detection_tab(self, config: AppConfig) -> QWidget:
        widget = QWidget()
        form = QFormLayout(widget)

        self.tree_conf_spin = QDoubleSpinBox()
        self.tree_conf_spin.setRange(0.0, 1.0)
        self.tree_conf_spin.setSingleStep(0.05)
        self.tree_conf_spin.setValue(config.tree_conf)
        form.addRow("Tree Confidence:", self.tree_conf_spin)

        self.min_crown_spin = QSpinBox()
        self.min_crown_spin.setRange(1, 5000)
        self.min_crown_spin.setValue(config.min_crown_px)
        form.addRow("Min Crown Pixels:", self.min_crown_spin)

        self.vote_window_spin = QSpinBox()
        self.vote_window_spin.setRange(1, 100)
        self.vote_window_spin.setValue(config.vote_window)
        form.addRow("Vote Window:", self.vote_window_spin)

        self.high_threshold_spin = QDoubleSpinBox()
        self.high_threshold_spin.setRange(0.0, 1.0)
        self.high_threshold_spin.setSingleStep(0.05)
        self.high_threshold_spin.setValue(config.high_threshold)
        form.addRow("HIGH Threshold:", self.high_threshold_spin)

        self.mid_threshold_spin = QDoubleSpinBox()
        self.mid_threshold_spin.setRange(0.0, 1.0)
        self.mid_threshold_spin.setSingleStep(0.05)
        self.mid_threshold_spin.setValue(config.mid_threshold)
        form.addRow("MID Threshold:", self.mid_threshold_spin)

        self.max_frame_width_spin = QSpinBox()
        self.max_frame_width_spin.setRange(0, 4096)
        self.max_frame_width_spin.setSingleStep(80)
        self.max_frame_width_spin.setValue(config.max_frame_width)
        self.max_frame_width_spin.setToolTip(
            "Downscale wider frames to this width before processing/display "
            "to reduce memory and CPU use. 0 disables downscaling."
        )
        form.addRow("Max Frame Width:", self.max_frame_width_spin)

        return widget

    def _build_paths_tab(self, config: AppConfig) -> QWidget:
        widget = QWidget()
        form = QFormLayout(widget)

        self.mediamtx_path_edit = QLineEdit(config.mediamtx_path)
        mediamtx_browse = QPushButton("Browse...")
        mediamtx_browse.clicked.connect(lambda: self._browse_executable(self.mediamtx_path_edit))
        form.addRow(
            "MediaMTX Path:",
            self._row_with_button(self.mediamtx_path_edit, mediamtx_browse),
        )

        self.tree_model_edit = QLineEdit(config.tree_model_path)
        tree_browse = QPushButton("Browse...")
        tree_browse.clicked.connect(lambda: self._browse_file(self.tree_model_edit))
        form.addRow("Tree Model Path:", self._row_with_button(self.tree_model_edit, tree_browse))

        self.output_dir_edit = QLineEdit(config.output_dir)
        output_browse = QPushButton("Browse...")
        output_browse.clicked.connect(lambda: self._browse_folder(self.output_dir_edit))
        form.addRow("Output Directory:", self._row_with_button(self.output_dir_edit, output_browse))

        return widget

    @staticmethod
    def _row_with_button(line_edit: QLineEdit, button: QPushButton) -> QWidget:
        container = QWidget()
        from PyQt6.QtWidgets import QHBoxLayout

        row = QHBoxLayout(container)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(line_edit)
        row.addWidget(button)
        return container

    def _browse_file(self, target: QLineEdit) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Select Model File", "", "PyTorch Model (*.pt);;All Files (*)")
        if path:
            target.setText(path)

    def _browse_executable(self, target: QLineEdit) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Select MediaMTX Executable", "", "Executable (*.exe);;All Files (*)")
        if path:
            target.setText(path)

    def _browse_folder(self, target: QLineEdit) -> None:
        path = QFileDialog.getExistingDirectory(self, "Select Output Directory")
        if path:
            target.setText(path)

    # ------------------------------------------------------------------
    # Validation / save
    # ------------------------------------------------------------------
    def _validate(self) -> list[str]:
        errors = []
        if not self.rtmp_edit.text().strip().startswith("rtmp://"):
            errors.append("RTMP URL must start with rtmp://")
        if self.high_threshold_spin.value() <= self.mid_threshold_spin.value():
            errors.append("HIGH threshold must be greater than MID threshold.")

        label, edit = "Tree model path", self.tree_model_edit
        if not Path(edit.text().strip()).exists():
            edit.setStyleSheet("border: 1px solid red;")
            edit.setToolTip(f"{label} does not exist on disk.")
            errors.append(f"{label} does not exist: {edit.text()}")
        else:
            edit.setStyleSheet("")
            edit.setToolTip("")

        return errors

    def _on_save(self) -> None:
        errors = self._validate()
        if errors:
            QMessageBox.warning(self, "Invalid Settings", "\n".join(errors))
            return

        try:
            baud = int(self.baud_combo.currentText())
        except ValueError:
            baud = self._config.serial_baud

        new_config = AppConfig(
            rtmp_url=self.rtmp_edit.text().strip(),
            mediamtx_path=self.mediamtx_path_edit.text().strip(),
            serial_port=self.port_combo.currentText().strip(),
            serial_baud=baud,
            tree_model_path=self.tree_model_edit.text().strip(),
            tree_conf=self.tree_conf_spin.value(),
            min_crown_px=self.min_crown_spin.value(),
            vote_window=self.vote_window_spin.value(),
            high_threshold=self.high_threshold_spin.value(),
            mid_threshold=self.mid_threshold_spin.value(),
            output_dir=self.output_dir_edit.text().strip(),
            target_fps=self._config.target_fps,
            max_fix_age_s=self._config.max_fix_age_s,
            max_frame_width=self.max_frame_width_spin.value(),
        )

        save_config(new_config)
        self.config_changed.emit(new_config)
        self.accept()
