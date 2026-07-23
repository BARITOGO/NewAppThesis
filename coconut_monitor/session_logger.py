"""Session logging: records tree track events and exports structured data."""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path
from typing import IO, Dict, List, Optional

from streaming_engine import TelemetryFix, TreeTrack

_FIELDNAMES = [
    "track_id", "category", "lat", "lon",
    "altitude_m", "frames_seen", "timestamp",
]


class SessionLogger:
    """Logs detection events for a single session and exports them on demand.

    CSV rows are written incrementally to disk on every ``log_track`` call so
    that a crash mid-session never loses accumulated detections.  The in-memory
    ``_events`` list is kept in parallel for GeoJSON / summary-JSON access.
    """

    def __init__(self, output_dir: str | Path):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.session_dir = self.output_dir / timestamp
        self.session_dir.mkdir(parents=True, exist_ok=True)

        self._events: List[Dict] = []

        # Open the CSV immediately and write the header so each log_track call
        # can append a row without needing to buffer events in memory first.
        self._csv_path = self.session_dir / "detections.csv"
        self._csv_file: IO = self._csv_path.open("w", newline="", encoding="utf-8")
        self._csv_writer = csv.DictWriter(self._csv_file, fieldnames=_FIELDNAMES)
        self._csv_writer.writeheader()
        self._csv_file.flush()

    # ------------------------------------------------------------------
    def log_track(self, track: TreeTrack, telemetry: Optional[TelemetryFix]) -> None:
        """Record a track event and immediately persist it to disk.

        Position priority:
        - HIGH / MID tracks: use ``track.geotag`` (projected tree ground
          position from the camera model) when available.
        - LOW tracks: use the live drone GPS from ``telemetry``.
        """
        if track.category in ("HIGH", "MID") and track.geotag is not None:
            lat, lon = track.geotag
            alt = track.geotag_altitude_m
        else:
            lat = telemetry.lat if telemetry else None
            lon = telemetry.lon if telemetry else None
            alt = telemetry.altitude_m if telemetry else None

        row = {
            "track_id": track.track_id,
            "category": track.category,
            "lat": lat,
            "lon": lon,
            "altitude_m": alt,
            "frames_seen": track.frames_seen,
            "timestamp": datetime.now().isoformat(),
        }
        self._events.append(row)

        # Write to disk immediately — survives a crash at any point.
        try:
            self._csv_writer.writerow(row)
            self._csv_file.flush()
        except (ValueError, OSError):
            # File already closed (e.g. export_csv was called first).
            pass

    # ------------------------------------------------------------------
    def export_csv(self) -> Path:
        """Flush and close the incremental CSV file, then return its path."""
        try:
            self._csv_file.flush()
            self._csv_file.close()
        except (ValueError, OSError):
            pass
        return self._csv_path

    def export_geojson(self, summary: dict) -> Path:
        """Write a GeoJSON FeatureCollection of all geotagged HIGH and MID trees."""
        path = self.session_dir / "detections.geojson"
        features = []

        for category_key in ("high_risk_geotags", "mid_risk_geotags"):
            for geotag in summary.get(category_key, []):
                if geotag.get("lat") is None or geotag.get("lon") is None:
                    continue
                features.append(
                    {
                        "type": "Feature",
                        "geometry": {
                            "type": "Point",
                            "coordinates": [geotag["lon"], geotag["lat"]],
                        },
                        "properties": {
                            "track_id": geotag["track_id"],
                            "altitude_m": geotag["altitude_m"],
                            "category": geotag["category"],
                        },
                    }
                )

        feature_collection = {"type": "FeatureCollection", "features": features}
        with path.open("w", encoding="utf-8") as f:
            json.dump(feature_collection, f, indent=2)
        return path

    def export_summary_json(self, summary: dict) -> Path:
        path = self.session_dir / "summary.json"
        with path.open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        return path

    def __del__(self) -> None:
        """Safety net: close the CSV file if the logger is garbage-collected."""
        try:
            if hasattr(self, "_csv_file") and not self._csv_file.closed:
                self._csv_file.close()
        except Exception:  # noqa: BLE001
            pass
