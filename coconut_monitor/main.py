"""Entry point for the Coconut Palm Health Monitor desktop app."""

import sys

from PyQt6.QtGui import QIcon
from PyQt6.QtWidgets import QApplication

from config import load_config
from ui.main_window import MainWindow

DARK_STYLESHEET = """
    QWidget { background-color: #1a1a2e; color: #e0e0e0; font-family: 'Segoe UI', sans-serif; }
    QPushButton { background-color: #16213e; border: 1px solid #0f3460; border-radius: 6px; padding: 8px 16px; }
    QPushButton:hover { background-color: #0f3460; }
    QPushButton:disabled { color: #555; }
    QLabel { color: #e0e0e0; }
    QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {
        background-color: #16213e; border: 1px solid #0f3460; border-radius: 4px; padding: 4px; }
    QTabWidget::pane { border: 1px solid #0f3460; }
    QTabBar::tab { background: #16213e; padding: 8px 16px; }
    QTabBar::tab:selected { background: #0f3460; }
    QStatusBar { background-color: #12121f; }
    QMenuBar { background-color: #12121f; }
    QMenu { background-color: #16213e; border: 1px solid #0f3460; }
"""


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("Coconut Palm Health Monitor")
    app.setApplicationVersion("1.0.0")
    app.setStyleSheet(DARK_STYLESHEET)
    cfg = load_config()
    window = MainWindow(cfg)
    window.setWindowIcon(QIcon("assets/icon.png"))
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
