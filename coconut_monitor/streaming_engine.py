"""Core inference engine for the Coconut Palm Health Monitor.

This module owns the tree-crown YOLO detection pipeline, per-track
voting/classification, HUD/box drawing, geotagging of confirmed HIGH-risk
trees, and session summary export.

Public API (consumed by the rest of the application):
    - StreamingConfig
    - TelemetryFix
    - TreeTrack
    - SessionStats
    - StreamingEngine
    - haversine_m
"""

from __future__ import annotations

import logging
import math
import platform
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover - optional at import time for tooling
    cv2 = None  # type: ignore

try:
    from ultralytics import YOLO
except ImportError:  # pragma: no cover - optional at import time for tooling
    YOLO = None  # type: ignore

try:
    import torch
except ImportError:  # pragma: no cover - optional at import time for tooling
    torch = None  # type: ignore

logger = logging.getLogger(__name__)

# YOLOv5 checkpoints trained on Linux (e.g. Google Colab) embed PosixPath
# references. Loading them on Windows raises "cannot instantiate 'PosixPath'"
# unless we remap it to WindowsPath before the model is unpickled.
if platform.system() == "Windows" and torch is not None:
    import pathlib

    pathlib.PosixPath = pathlib.WindowsPath  # type: ignore[assignment,misc]


class _DetectionModel:
    """Loads a YOLO checkpoint of either the YOLOv8+ (`ultralytics`) or
    YOLOv5 (`torch.hub`) format and exposes a uniform `predict()` interface
    returning a list of (x1, y1, x2, y2, conf) tuples in pixel coordinates.
    """

    def __init__(self, model_path: str):
        self.model_path = model_path
        self._backend: Optional[str] = None  # "yolov8" or "yolov5"
        self._model = None
        self._load(model_path)

    def _load(self, model_path: str) -> None:
        if YOLO is not None:
            try:
                candidate = YOLO(model_path)
                # Some legacy (YOLOv5-wrapped) checkpoints can construct
                # successfully via ultralytics.YOLO() but fail once predict()
                # actually runs (e.g. an internal `fuse()` argument mismatch).
                # Validate with a tiny dummy inference before committing.
                candidate.predict(np.zeros((32, 32, 3), dtype=np.uint8), verbose=False)
                self._model = candidate
                self._backend = "yolov8"
                return
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Could not load '%s' as an ultralytics YOLOv8+ model (%s); "
                    "attempting YOLOv5 torch.hub fallback.",
                    model_path,
                    exc,
                )

        if torch is not None:
            try:
                self._model = self._load_yolov5_via_hub(model_path)
                self._model.eval()
                self._backend = "yolov5"
                return
            except Exception as exc:  # noqa: BLE001
                logger.warning("Could not load '%s' as a YOLOv5 model: %s", model_path, exc)

        logger.warning("Could not load model '%s'; detection disabled for this stage.", model_path)

    @staticmethod
    def _load_yolov5_via_hub(model_path: str):
        """Load a YOLOv5 checkpoint via torch.hub, working around a namespace
        collision between this project's `models/` weights folder and the
        YOLOv5 repo's own `models` Python package (used to unpickle the
        checkpoint). Without this fix, unpickling fails with
        "No module named 'models.common'" because our script directory's
        `models/` folder shadows the real one as an implicit namespace package.
        """
        import sys

        stale_models_modules = {
            name: mod for name, mod in sys.modules.items() if name == "models" or name.startswith("models.")
        }
        for name in stale_models_modules:
            del sys.modules[name]

        original_sys_path = sys.path[:]
        sys.path = [p for p in sys.path if p not in ("", ".") and not p.endswith("coconut_monitor")]

        try:
            return torch.hub.load(
                "ultralytics/yolov5", "custom", path=model_path, force_reload=False
            )
        finally:
            sys.path = original_sys_path

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def predict(self, image: np.ndarray, conf: float) -> List[Tuple[int, int, int, int, float]]:
        if self._model is None or image.size == 0:
            return []

        if self._backend == "yolov8":
            results = self._model.predict(image, conf=conf, verbose=False)
            detections: List[Tuple[int, int, int, int, float]] = []
            for result in results:
                boxes = getattr(result, "boxes", None)
                if boxes is None:
                    continue
                for box in boxes:
                    xyxy = box.xyxy[0].tolist()
                    box_conf = float(box.conf[0]) if box.conf is not None else 0.0
                    x1, y1, x2, y2 = (int(v) for v in xyxy)
                    detections.append((x1, y1, x2, y2, box_conf))
            return detections

        if self._backend == "yolov5":
            self._model.conf = conf
            # YOLOv5 hub models expect RGB input; frames are BGR (OpenCV).
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if cv2 is not None else image
            with torch.no_grad():
                results = self._model(rgb)
            detections = []
            for det in results.xyxy[0]:
                x1, y1, x2, y2, box_conf, _cls_id = det[:6].tolist()
                detections.append((int(x1), int(y1), int(x2), int(y2), float(box_conf)))
            return detections

        return []


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two lat/lon points, in meters."""
    r = 6371000.0  # Earth radius in meters
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)
    a = (
        math.sin(d_phi / 2) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2) ** 2
    )
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return r * c


# ---------------------------------------------------------------------------
# Ground projection
# ---------------------------------------------------------------------------

# DJI Mini 4K horizontal field of view (degrees). Fixed for this sensor.
_HFOV_DEG: float = 82.0


def project_bbox_to_ground(
    drone_lat: float,
    drone_lon: float,
    altitude_m: float,
    bbox_cx_px: float,
    bbox_cy_px: float,
    frame_w: int,
    frame_h: int,
    heading_deg: Optional[float] = None,
) -> Tuple[float, float]:
    """Project a bounding-box centre pixel to an approximate ground lat/lon.

    Uses a pinhole camera model with a flat-Earth approximation.
    Expected accuracy: ±2–5 m at 30–80 m AGL for a nadir-pointing camera.

    Coordinate system
    -----------------
    For a DJI nadir camera the image top aligns with the drone's nose:
      +cx_off (pixel right of centre) = drone's RIGHT
      +cy_off (pixel below centre)    = drone's REAR  (y grows downward in
                                        OpenCV; top = forward = nose)

    When ``heading_deg`` is supplied (0° = North, 90° = East), the drone-
    relative (right, forward) offsets are rotated into true geographic
    (east, north) before converting to lat/lon.  Without a heading the
    projection assumes the drone faces north — acceptable as a fallback but
    will produce directional errors proportional to the actual yaw angle.

    Args:
        drone_lat:    Drone GPS latitude (degrees).
        drone_lon:    Drone GPS longitude (degrees).
        altitude_m:   Drone altitude AGL (metres).
        bbox_cx_px:   Bounding-box centre x in the *processed* frame (px).
        bbox_cy_px:   Bounding-box centre y in the *processed* frame (px).
        frame_w:      Processed frame width (px).  Must match bbox space.
        frame_h:      Processed frame height (px). Must match bbox space.
        heading_deg:  Compass heading of the drone (degrees, true north = 0).
                      Pass ``None`` (default) until the compass module is
                      wired in — falls back to north-facing behaviour.

    Returns:
        (tree_lat, tree_lon) — approximate WGS-84 ground position.
    """
    if altitude_m <= 0:
        return drone_lat, drone_lon

    R = 6_371_000.0

    # Focal length in pixels from HFOV and frame width.
    f_px = (frame_w / 2.0) / math.tan(math.radians(_HFOV_DEG / 2.0))

    # Pixel offsets from image centre → drone-relative ground offsets.
    cx_off = bbox_cx_px - (frame_w / 2.0)
    cy_off = bbox_cy_px - (frame_h / 2.0)

    # Drone-frame metric offsets (metres).
    # right_m  > 0 → object is to the drone's right.
    # forward_m > 0 → object is ahead of the drone's nose.
    right_m   =  altitude_m * math.tan(math.atan(cx_off  / f_px))
    forward_m = -altitude_m * math.tan(math.atan(cy_off  / f_px))
    # Negative on forward_m because cy grows downward in OpenCV but the
    # drone's nose is at the top of the image (positive = up = forward).

    if heading_deg is not None:
        # Rotate drone-frame (right, forward) → geographic (east, north).
        #
        # Rotation matrix for a clockwise heading angle h from north:
        #   east  =  right * cos(h) + forward * sin(h)
        #   north = -right * sin(h) + forward * cos(h)
        #
        # Verification (heading = 0° / north):
        #   east = right,  north = forward  ✓
        # Verification (heading = 90° / east):
        #   east = forward, north = -right
        #   (drone's right points south when facing east)  ✓
        h = math.radians(heading_deg)
        delta_east  =  right_m * math.cos(h) + forward_m * math.sin(h)
        delta_north = -right_m * math.sin(h) + forward_m * math.cos(h)
    else:
        # No heading available — assume drone faces north.
        # right → east, forward → north (same as heading = 0° above).
        delta_east  = right_m
        delta_north = forward_m

    # Convert metric east/north offsets to lat/lon deltas.
    delta_lat = math.degrees(delta_north / R)
    delta_lon = math.degrees(delta_east  / (R * math.cos(math.radians(drone_lat))))

    return drone_lat + delta_lat, drone_lon + delta_lon


@dataclass
class StreamingConfig:
    tree_model_path: str = "models/tree_crown_yolo.pt"
    tree_conf: float = 0.35
    min_crown_px_for_classification: int = 90
    vote_window: int = 8
    high_threshold: float = 0.6
    mid_threshold: float = 0.25
    box_thickness: int = 2
    font_scale: float = 0.6
    font_thickness: int = 2
    # Frames wider than this are downscaled (aspect-preserving) before
    # inference/drawing. Keeps per-frame memory/CPU bounded regardless of the
    # source stream's native resolution (e.g. 4K drone footage). Set to 0 to
    # disable downscaling.
    max_frame_width: int = 960
    # Tracks not matched to a detection for this many consecutive frames are
    # evicted from the tracker to bound memory growth over long sessions.
    track_ttl_frames: int = 60
    colors_bgr: Dict[str, Tuple[int, int, int]] = field(
        default_factory=lambda: {
            "HIGH": (0, 0, 255),   # red
            "MID": (0, 215, 255),  # yellow
            "LOW": (0, 180, 0),    # green
        }
    )


@dataclass
class TelemetryFix:
    timestamp: float
    lat: float
    lon: float
    altitude_m: float
    # Compass heading in degrees (0° = North, 90° = East, 180° = South,
    # 270° = West).  Optional until the compass module is wired into the
    # ESP32 firmware; when None the projection falls back to north-facing.
    heading_deg: Optional[float] = None


@dataclass
class TreeTrack:
    track_id: int
    bbox: Tuple[int, int, int, int]
    category: str = "LOW"
    votes: Deque[float] = field(default_factory=deque)
    classified_at_least_once: bool = False
    geotag: Optional[Tuple[float, float]] = None
    geotag_altitude_m: Optional[float] = None
    frames_seen: int = 0
    last_conf: float = 0.0
    missed_frames: int = 0


@dataclass
class SessionStats:
    counts: Counter = field(default_factory=Counter)
    peak_altitude_high_m: float = 0.0
    peak_distance_high_m: float = 0.0
    current_altitude_m: float = 0.0
    current_distance_high_m: float = 0.0

    @property
    def total(self) -> int:
        return sum(self.counts.values())


class StreamingEngine:
    """Runs the tree-crown detection pipeline on frames."""

    def __init__(self, config: StreamingConfig):
        self.config = config
        self.stats = SessionStats()
        self._tracks: Dict[int, TreeTrack] = {}
        self._next_track_id = 1
        # Keyed by track_id. Stores geotag entries for HIGH and MID tracks.
        # HIGH-only entries are also mirrored into _high_risk_positions for
        # the HUD DIST metric (distance to nearest HIGH-risk tree).
        self._confirmed_geotags: Dict[int, Dict] = {}
        self._high_risk_positions: list = []  # (lat, lon) pairs, HIGH only

        self._tree_model = _DetectionModel(config.tree_model_path)
        if not self._tree_model.is_loaded:
            logger.warning("Tree crown model failed to load; tree detection disabled.")

    @property
    def model_loaded(self) -> bool:
        """True if the tree crown YOLO model loaded successfully."""
        return self._tree_model.is_loaded

    # ------------------------------------------------------------------
    # Detection helpers
    # ------------------------------------------------------------------
    def _detect_tree_crowns(self, frame: np.ndarray) -> List[Tuple[int, int, int, int, float]]:
        """Return list of (x1, y1, x2, y2, conf) for detected tree crowns."""
        return self._tree_model.predict(frame, conf=self.config.tree_conf)

    # ------------------------------------------------------------------
    # Tracking / association
    # ------------------------------------------------------------------
    @staticmethod
    def _iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        inter_x1, inter_y1 = max(ax1, bx1), max(ay1, by1)
        inter_x2, inter_y2 = min(ax2, bx2), min(ay2, by2)
        inter_w, inter_h = max(0, inter_x2 - inter_x1), max(0, inter_y2 - inter_y1)
        inter_area = inter_w * inter_h
        if inter_area == 0:
            return 0.0
        area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
        area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
        union = area_a + area_b - inter_area
        return inter_area / union if union > 0 else 0.0

    def _associate_tracks(
        self, detections: List[Tuple[int, int, int, int, float]]
    ) -> List[TreeTrack]:
        """Match detections to existing tracks by IoU, creating new tracks as needed."""
        matched_ids: set = set()
        active_tracks: List[TreeTrack] = []

        for (x1, y1, x2, y2, conf) in detections:
            bbox = (x1, y1, x2, y2)
            best_id, best_iou = None, 0.3  # IoU threshold to consider a match
            for tid, track in self._tracks.items():
                if tid in matched_ids:
                    continue
                iou = self._iou(track.bbox, bbox)
                if iou > best_iou:
                    best_iou, best_id = iou, tid

            if best_id is not None:
                track = self._tracks[best_id]
                track.bbox = bbox
                track.frames_seen += 1
                matched_ids.add(best_id)
            else:
                track = TreeTrack(
                    track_id=self._next_track_id,
                    bbox=bbox,
                    votes=deque(maxlen=self.config.vote_window),
                )
                self._tracks[track.track_id] = track
                matched_ids.add(track.track_id)
                self._next_track_id += 1

            track.last_conf = conf
            track.missed_frames = 0
            active_tracks.append(track)

        self._evict_stale_tracks(matched_ids)
        return active_tracks

    def _evict_stale_tracks(self, matched_ids: set) -> None:
        """Drop tracks not matched for `track_ttl_frames` frames to bound memory."""
        stale_ids = []
        for tid, track in self._tracks.items():
            if tid in matched_ids:
                continue
            track.missed_frames += 1
            if track.missed_frames > self.config.track_ttl_frames:
                stale_ids.append(tid)
        for tid in stale_ids:
            del self._tracks[tid]


    # ------------------------------------------------------------------
    # Classification
    # ------------------------------------------------------------------
    def _classify_track(self, track: TreeTrack) -> None:
        x1, y1, x2, y2 = track.bbox
        crown_width_px = max(0, x2 - x1)

        if crown_width_px < self.config.min_crown_px_for_classification:
            # Too far / small to reliably classify — drawn but not reclassified.
            return

        # Severity score derived from the tree-crown model's own detection
        # confidence: a lower-confidence crown detection (irregular canopy
        # shape/texture) is treated as a higher-risk signal. Normalized to
        # [0, 1], where higher score == higher risk.
        score = max(0.0, min(1.0, 1.0 - track.last_conf))
        track.votes.append(score)

        avg_score = sum(track.votes) / len(track.votes)
        if avg_score >= self.config.high_threshold:
            new_category = "HIGH"
        elif avg_score >= self.config.mid_threshold:
            new_category = "MID"
        else:
            new_category = "LOW"

        track.category = new_category
        track.classified_at_least_once = True

    def _maybe_geotag(
        self,
        track: TreeTrack,
        telemetry: Optional[TelemetryFix],
        frame_w: int,
        frame_h: int,
    ) -> None:
        """Geotag a newly confirmed HIGH or MID-risk track using ground projection.

        Fires once per track (guarded by _confirmed_geotags).  The stored
        lat/lon is the *projected tree position* (bounding-box centre ray
        intersected with the ground plane), not the drone's own GPS position.

        HIGH-risk geotags are additionally stored in _high_risk_positions so
        the HUD DIST metric (nearest HIGH-risk tree) remains HIGH-only.
        """
        if track.category not in ("HIGH", "MID"):
            return
        if track.track_id in self._confirmed_geotags:
            return
        if telemetry is None:
            return

        x1, y1, x2, y2 = track.bbox
        cx_px = (x1 + x2) / 2.0
        cy_px = (y1 + y2) / 2.0

        tree_lat, tree_lon = project_bbox_to_ground(
            drone_lat=telemetry.lat,
            drone_lon=telemetry.lon,
            altitude_m=telemetry.altitude_m,
            bbox_cx_px=cx_px,
            bbox_cy_px=cy_px,
            frame_w=frame_w,
            frame_h=frame_h,
            heading_deg=telemetry.heading_deg,  # None until compass module wired
        )

        track.geotag = (tree_lat, tree_lon)
        track.geotag_altitude_m = telemetry.altitude_m
        self._confirmed_geotags[track.track_id] = {
            "track_id": track.track_id,
            "category": track.category,
            "lat": tree_lat,
            "lon": tree_lon,
            "altitude_m": telemetry.altitude_m,
        }

        if track.category == "HIGH":
            self._high_risk_positions.append((tree_lat, tree_lon))
            self.stats.peak_altitude_high_m = max(
                self.stats.peak_altitude_high_m, telemetry.altitude_m
            )

        logger.debug(
            "Geotagged track %d as %s: drone=(%.6f, %.6f) → "
            "tree=(%.6f, %.6f) alt=%.1fm",
            track.track_id,
            track.category,
            telemetry.lat, telemetry.lon,
            tree_lat, tree_lon,
            telemetry.altitude_m,
        )

    # ------------------------------------------------------------------
    # Drawing
    # ------------------------------------------------------------------
    def _draw_box(self, frame: np.ndarray, track: TreeTrack) -> None:
        if cv2 is None:
            return
        x1, y1, x2, y2 = track.bbox
        color = self.config.colors_bgr.get(track.category, (255, 255, 255))
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, self.config.box_thickness)
        label = f"{track.category} RISK"
        cv2.putText(
            frame,
            label,
            (x1, max(0, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            self.config.font_scale,
            color,
            self.config.font_thickness,
            cv2.LINE_AA,
        )

    def _draw_hud(self, frame: np.ndarray, telemetry: Optional[TelemetryFix]) -> None:
        if cv2 is None:
            return
        lines = [
            f"TOTAL: {self.stats.total}",
            f"HIGH: {self.stats.counts.get('HIGH', 0)}",
            f"MID: {self.stats.counts.get('MID', 0)}",
            f"LOW: {self.stats.counts.get('LOW', 0)}",
        ]

        if telemetry is not None:
            self.stats.current_altitude_m = telemetry.altitude_m
            nearest = self._nearest_high_risk_distance(telemetry)
            self.stats.current_distance_high_m = nearest if nearest is not None else 0.0
            self.stats.peak_distance_high_m = max(
                self.stats.peak_distance_high_m, self.stats.current_distance_high_m
            )
            lines.append(f"ALT: {telemetry.altitude_m:.1f}m")
            dist_str = f"{self.stats.current_distance_high_m:.1f}m" if nearest is not None else "N/A"
            lines.append(f"DIST: {dist_str}")
        else:
            lines.append("GPS: NO FIX")

        y = 24
        for line in lines:
            cv2.putText(
                frame,
                line,
                (10, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                self.config.font_scale,
                (255, 255, 255),
                self.config.font_thickness,
                cv2.LINE_AA,
            )
            y += 26

    def _nearest_high_risk_distance(self, telemetry: TelemetryFix) -> Optional[float]:
        """Distance in metres to the nearest geotagged HIGH-risk tree."""
        if not self._high_risk_positions:
            return None
        distances = [
            haversine_m(telemetry.lat, telemetry.lon, lat, lon)
            for lat, lon in self._high_risk_positions
        ]
        return min(distances) if distances else None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def _downscale(self, frame: np.ndarray) -> np.ndarray:
        """Resize the frame down to `max_frame_width` (aspect-preserving).

        Keeps per-frame memory/CPU cost bounded regardless of the source
        stream's native resolution. Returns a fresh copy either way (the
        original `frame` buffer must never be mutated by drawing).
        """
        max_width = self.config.max_frame_width
        h, w = frame.shape[:2]
        if cv2 is None or max_width <= 0 or w <= max_width:
            return frame.copy()
        scale = max_width / w
        new_size = (max_width, max(1, int(round(h * scale))))
        return cv2.resize(frame, new_size, interpolation=cv2.INTER_AREA)

    def process_frame(
        self, frame: np.ndarray, telemetry: Optional[TelemetryFix]
    ) -> Tuple[np.ndarray, SessionStats]:
        """Run detection + tracking + classification + HUD drawing on one frame.

        Returns (annotated_frame, current SessionStats).
        """
        annotated = self._downscale(frame)

        detections = self._detect_tree_crowns(annotated)
        active_tracks = self._associate_tracks(detections)

        # Frame dimensions in the downscaled pixel space — must match the space
        # in which bounding-box coordinates are expressed so that the ground
        # projection math produces correct angular offsets.
        frame_h, frame_w = annotated.shape[:2]

        self.stats.counts = Counter()
        for track in active_tracks:
            if track.frames_seen == 0:
                track.frames_seen = 1
            self._classify_track(track)
            self._maybe_geotag(track, telemetry, frame_w, frame_h)
            self.stats.counts[track.category] += 1
            self._draw_box(annotated, track)

        self._draw_hud(annotated, telemetry)

        return annotated, self.stats

    def export_session_summary(self) -> dict:
        """Return a summary dict describing the full session so far."""
        high_geotags = [
            g for g in self._confirmed_geotags.values() if g["category"] == "HIGH"
        ]
        mid_geotags = [
            g for g in self._confirmed_geotags.values() if g["category"] == "MID"
        ]
        return {
            "total_trees": self.stats.total,
            "counts": dict(self.stats.counts),
            "high_risk_geotags": high_geotags,
            "mid_risk_geotags": mid_geotags,
        }
