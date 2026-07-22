"""Background serial GPS telemetry reader thread.

Reads NMEA GPS sentences (or a compact JSON fallback format) from the ESP32
ground station over serial USB and emits TelemetryFix objects to the pipeline.
"""

from __future__ import annotations

import json
import logging
import threading
import time

import pynmea2
import serial
from PyQt6.QtCore import QThread, pyqtSignal

from streaming_engine import TelemetryFix

logger = logging.getLogger(__name__)


class TelemetryReaderThread(QThread):
    """Reads GPS fixes from a serial port in the background."""

    fix_ready = pyqtSignal(object)  # emits TelemetryFix
    telemetry_error = pyqtSignal(str)
    telemetry_connected = pyqtSignal()

    def __init__(self, port: str, baud: int = 115200, parent=None):
        super().__init__(parent)
        self.port = port
        self.baud = baud
        self._stop_event = threading.Event()
        self._ser: serial.Serial | None = None

    def run(self) -> None:
        logger.debug("Opening serial port %s @ %d baud", self.port, self.baud)
        try:
            self._ser = serial.Serial(self.port, self.baud, timeout=1)
        except (serial.SerialException, OSError) as exc:
            msg = f"Could not open serial port {self.port}: {exc}"
            logger.warning(msg)
            self.telemetry_error.emit(msg)
            return

        connected = False

        while not self._stop_event.is_set():
            try:
                raw = self._ser.readline()
            except (serial.SerialException, OSError) as exc:
                msg = f"Serial read error: {exc}"
                logger.warning(msg)
                self.telemetry_error.emit(msg)
                break

            if not raw:
                continue

            line = raw.decode("utf-8", errors="ignore").strip()
            if not line:
                continue

            fix = self._parse_line(line)
            if fix is not None:
                if not connected:
                    connected = True
                    logger.debug("Telemetry connected on %s", self.port)
                    self.telemetry_connected.emit()
                self.fix_ready.emit(fix)

        if self._ser is not None and self._ser.is_open:
            self._ser.close()
            logger.debug("Serial port closed: %s", self.port)

    def _parse_line(self, line: str) -> TelemetryFix | None:
        # Try NMEA (GGA/RMC) first.
        try:
            msg = pynmea2.parse(line)
        except pynmea2.ParseError:
            msg = None

        if msg is not None and hasattr(msg, "latitude") and hasattr(msg, "longitude"):
            lat = getattr(msg, "latitude", None)
            lon = getattr(msg, "longitude", None)
            if lat is not None and lon is not None:
                altitude = getattr(msg, "altitude", None) or 0.0
                return TelemetryFix(
                    timestamp=time.time(), lat=float(lat), lon=float(lon), altitude_m=float(altitude)
                )

        # Fallback: compact JSON format
        # {"lat": f, "lon": f, "alt": f, "heading": f (optional, degrees from
        # true north, clockwise)}. "heading" is expected to come from a
        # compass/magnetometer on the drone-side ground station firmware;
        # omit it (or send null) if no compass is wired up yet.
        try:
            data = json.loads(line)
            heading = data.get("heading")
            return TelemetryFix(
                timestamp=time.time(),
                lat=float(data["lat"]),
                lon=float(data["lon"]),
                altitude_m=float(data.get("alt", 0.0)),
                heading_deg=float(heading) if heading is not None else None,
            )
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            return None

    def stop(self) -> None:
        """Signal the run loop to exit and close the serial port."""
        self._stop_event.set()
