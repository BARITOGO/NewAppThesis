"""Central typed application configuration, persisted as JSON."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel


class AppConfig(BaseModel):
    rtmp_url: str = "rtmp://localhost:1935/live/drone"
    mediamtx_path: str = ""
    serial_port: str = "COM3"
    serial_baud: int = 115200
    tree_model_path: str = "C:/Users/Arjeric Mark/Downloads/NewAppThesis-main/NewAppThesis-main/models/best.pt"
    tree_conf: float = 0.35
    min_crown_px: int = 90
    vote_window: int = 8
    high_threshold: float = 0.6
    mid_threshold: float = 0.25
    output_dir: str = "C:/Users/Arjeric Mark/Downloads/NewAppThesis-main/sessions"
    target_fps: int = 120
    max_fix_age_s: float = 2.0
    # Frames wider than this are downscaled before inference/drawing to keep
    # memory/CPU usage bounded regardless of the source stream's resolution.
    max_frame_width: int = 960


def load_config(path: str = "config.json") -> AppConfig:
    """Load AppConfig from JSON if it exists, else return defaults."""
    config_path = Path(path)
    if config_path.exists():
        try:
            data = json.loads(config_path.read_text(encoding="utf-8"))
            return AppConfig(**data)
        except (json.JSONDecodeError, OSError, ValueError):
            pass
    return AppConfig()


def save_config(cfg: AppConfig, path: str = "config.json") -> None:
    """Serialize AppConfig to JSON with indent=2."""
    config_path = Path(path)
    config_path.write_text(json.dumps(cfg.model_dump(), indent=2), encoding="utf-8")
