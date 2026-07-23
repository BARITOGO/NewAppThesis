"""Offline vector map widget showing drone position and HIGH-risk geotags."""

from __future__ import annotations

from typing import List, Tuple

from PyQt6.QtCore import QRectF, Qt
from PyQt6.QtGui import QBrush, QColor, QPainter, QPen
from PyQt6.QtWidgets import QWidget

from streaming_engine import haversine_m


class MapWidget(QWidget):
    """Minimal offline map: drone marker (blue) + HIGH-risk geotags (red)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(260, 200)
        self.setStyleSheet("background-color: #12121f;")
        self._drone_pos: Tuple[float, float] | None = None
        self._markers: List[Tuple[float, float, int]] = []  # (lat, lon, track_id)

    def update_drone_position(self, lat: float, lon: float) -> None:
        self._drone_pos = (lat, lon)
        self.update()

    def add_high_risk_marker(self, lat: float, lon: float, track_id: int) -> None:
        self._markers.append((lat, lon, track_id))
        self.update()

    def clear(self) -> None:
        """Reset drone position and markers for a fresh session."""
        self._drone_pos = None
        self._markers = []
        self.update()

    # ------------------------------------------------------------------
    def _all_points(self) -> List[Tuple[float, float]]:
        points = [(lat, lon) for lat, lon, _ in self._markers]
        if self._drone_pos is not None:
            points.append(self._drone_pos)
        return points

    def _project(self, lat: float, lon: float, bounds, margin: float) -> Tuple[float, float]:
        min_lat, max_lat, min_lon, max_lon = bounds
        w = self.width() - 2 * margin
        h = self.height() - 2 * margin

        lon_span = (max_lon - min_lon) or 1e-9
        lat_span = (max_lat - min_lat) or 1e-9

        x = margin + (lon - min_lon) / lon_span * w
        # Invert y-axis: higher latitude drawn higher on screen.
        y = margin + (1 - (lat - min_lat) / lat_span) * h
        return x, y

    def paintEvent(self, _event) -> None:  # noqa: N802 (Qt override)
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#12121f"))

        points = self._all_points()
        if not points:
            painter.setPen(QPen(QColor("#888888")))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "No GPS data yet")
            painter.end()
            return

        lats = [p[0] for p in points]
        lons = [p[1] for p in points]
        min_lat, max_lat = min(lats), max(lats)
        min_lon, max_lon = min(lons), max(lons)

        # Pad degenerate bounding boxes (single point) so scaling doesn't divide by zero.
        if max_lat - min_lat < 1e-6:
            min_lat -= 0.0005
            max_lat += 0.0005
        if max_lon - min_lon < 1e-6:
            min_lon -= 0.0005
            max_lon += 0.0005

        bounds = (min_lat, max_lat, min_lon, max_lon)
        margin = 20.0

        # HIGH-risk markers, each labeled with its track ID.
        painter.setBrush(QBrush(QColor("#ff2222")))
        painter.setPen(Qt.PenStyle.NoPen)
        for lat, lon, track_id in self._markers:
            x, y = self._project(lat, lon, bounds, margin)
            painter.drawEllipse(QRectF(x - 4, y - 4, 8, 8))
            painter.setPen(QPen(QColor("#ff8888")))
            painter.drawText(int(x + 7), int(y + 4), f"#{track_id}")
            painter.setPen(Qt.PenStyle.NoPen)

        # Drone marker.
        if self._drone_pos is not None:
            x, y = self._project(self._drone_pos[0], self._drone_pos[1], bounds, margin)
            painter.setBrush(QBrush(QColor("#2255ff")))
            painter.setPen(QPen(QColor("#ffffff"), 1.5))
            painter.drawEllipse(QRectF(x - 5, y - 5, 10, 10))

        self._draw_scale_bar(painter, bounds, margin)
        painter.end()

    def _draw_scale_bar(self, painter: QPainter, bounds, margin: float) -> None:
        min_lat, max_lat, min_lon, max_lon = bounds
        mid_lat = (min_lat + max_lat) / 2

        # Meters spanned by the widget's usable width at the mid latitude.
        total_m = haversine_m(mid_lat, min_lon, mid_lat, max_lon)
        if total_m <= 0:
            return

        usable_w = self.width() - 2 * margin
        bar_px = min(80.0, usable_w * 0.3)
        bar_m = total_m * (bar_px / usable_w) if usable_w else 0.0

        x0 = margin
        y0 = self.height() - margin
        painter.setPen(QPen(QColor("#ffffff"), 2))
        painter.drawLine(int(x0), int(y0), int(x0 + bar_px), int(y0))
        painter.drawText(int(x0), int(y0 - 6), f"~{bar_m:.0f} m")
