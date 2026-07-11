"""Session logging: records tree track events and exports structured data."""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from streaming_engine import TelemetryFix, TreeTrack


class SessionLogger:
    """Logs detection events for a single session and exports them on demand."""

    _FIELDNAMES = ["track_id", "category", "lat", "lon", "altitude_m", "frames_seen", "timestamp"]

    def __init__(self, output_dir: str | Path):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.session_dir = self.output_dir / timestamp
        self.session_dir.mkdir(parents=True, exist_ok=True)

        self._events: List[Dict] = []

        # Write the CSV incrementally (header now, one row per event as it
        # happens) so a crash mid-session doesn't lose all detection data —
        # previously the CSV was only written once, at export_csv() time.
        self._csv_path = self.session_dir / "detections.csv"
        with self._csv_path.open("w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=self._FIELDNAMES).writeheader()

    def log_track(self, track: TreeTrack, telemetry: Optional[TelemetryFix]) -> None:
        """Record a track event, typically when its category first changes/confirms.

        Position priority:
        - HIGH-risk tracks: use ``track.geotag`` (projected tree ground position)
          when available, falling back to raw drone GPS only if geotagging has
          not yet fired (e.g. telemetry was absent at confirmation time).
        - MID / LOW tracks: use the drone's current GPS position from telemetry,
          since these tracks are not individually geotagged.

        This ensures the CSV and GeoJSON reflect where the tree actually is
        rather than where the drone happened to be overhead.
        """
        if track.category == "HIGH" and track.geotag is not None:
            # Projected tree ground position — more accurate than drone GPS.
            lat, lon = track.geotag
            alt = track.geotag_altitude_m
        else:
            # Drone position at logging time (best available for MID/LOW).
            lat = telemetry.lat if telemetry else None
            lon = telemetry.lon if telemetry else None
            alt = telemetry.altitude_m if telemetry else None

        event = {
            "track_id": track.track_id,
            "category": track.category,
            "lat": lat,
            "lon": lon,
            "altitude_m": alt,
            "frames_seen": track.frames_seen,
            "timestamp": datetime.now().isoformat(),
        }
        self._events.append(event)
        with self._csv_path.open("a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=self._FIELDNAMES).writerow(event)

    def export_csv(self) -> Path:
        """Return the CSV path (already fully written incrementally by log_track)."""
        return self._csv_path

    def export_geojson(self, summary: dict) -> Path:
        path = self.session_dir / "detections.geojson"
        features = []
        for geotag in summary.get("high_risk_geotags", []):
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
                        "category": "HIGH",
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
