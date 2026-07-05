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

    def __init__(self, output_dir: str | Path):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.session_dir = self.output_dir / timestamp
        self.session_dir.mkdir(parents=True, exist_ok=True)

        self._events: List[Dict] = []

    def log_track(self, track: TreeTrack, telemetry: Optional[TelemetryFix]) -> None:
        """Record a track event, typically when its category first changes/confirms."""
        self._events.append(
            {
                "track_id": track.track_id,
                "category": track.category,
                "lat": telemetry.lat if telemetry else None,
                "lon": telemetry.lon if telemetry else None,
                "altitude_m": telemetry.altitude_m if telemetry else None,
                "frames_seen": track.frames_seen,
                "timestamp": datetime.now().isoformat(),
            }
        )

    def export_csv(self) -> Path:
        path = self.session_dir / "detections.csv"
        fieldnames = ["track_id", "category", "lat", "lon", "altitude_m", "frames_seen", "timestamp"]
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for event in self._events:
                writer.writerow(event)
        return path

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
