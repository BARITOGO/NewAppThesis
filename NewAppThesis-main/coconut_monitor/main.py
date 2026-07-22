"""Entry point for the Coconut Palm Health Monitor desktop app."""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path

from PyQt6.QtGui import QIcon
from PyQt6.QtWidgets import QApplication

ROOT_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROOT_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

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


def _find_mediamtx_executable(explicit_path: str = "") -> Path | None:
    """Best-effort discovery of the local MediaMTX binary on Windows."""
    if explicit_path:
        candidate = Path(explicit_path).expanduser()
        if candidate.exists():
            return candidate.resolve()

    candidates: list[Path] = []

    mediamtx_in_path = shutil.which("mediamtx.exe") or shutil.which("mediamtx")
    if mediamtx_in_path:
        candidates.append(Path(mediamtx_in_path))

    for base in (
        Path.home() / "Downloads",
        Path.home() / "Desktop",
        Path("C:/Program Files"),
        Path("C:/Program Files (x86)"),
    ):
        if base.exists():
            candidates.extend(base.rglob("mediamtx.exe"))

    seen: set[Path] = set()
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved in seen or not resolved.exists():
            continue
        seen.add(resolved)
        return resolved
    return None


def _is_port_open(host: str = "127.0.0.1", port: int = 1935) -> bool:
    """True when the RTMP port is already serving traffic."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.2)
        return sock.connect_ex((host, port)) == 0


def _launch_mediamtx_if_available(explicit_path: str = "") -> subprocess.Popen | None:
    """Start MediaMTX in the background when it is present and not already running."""
    if _is_port_open():
        return None

    mediamtx_path = _find_mediamtx_executable(explicit_path)
    if mediamtx_path is None:
        return None

    try:
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        return subprocess.Popen(
            [str(mediamtx_path)],
            cwd=str(mediamtx_path.parent),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creationflags if os.name == "nt" else 0,
        )
    except OSError:
        return None


def _shutdown_mediamtx(process: subprocess.Popen | None) -> None:
    if process is None:
        return
    if process.poll() is None:
        process.terminate()


def main():
    os.chdir(ROOT_DIR)
    cfg = load_config(str(REPO_ROOT / "config.json"))
    mediamtx_process = _launch_mediamtx_if_available(cfg.mediamtx_path)

    app = QApplication(sys.argv)
    app.setApplicationName("Coconut Palm Health Monitor")
    app.setApplicationVersion("1.0.0")
    app.setStyleSheet(DARK_STYLESHEET)

    window = MainWindow(cfg)
    window.setWindowIcon(QIcon(str(ROOT_DIR / "assets" / "icon.png")))
    app.aboutToQuit.connect(lambda: _shutdown_mediamtx(mediamtx_process))
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
