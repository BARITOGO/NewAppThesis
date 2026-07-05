# Coconut Palm Health Monitor

A production-quality Python desktop application for real-time aerial health
monitoring of coconut palm trees using live video from a DJI Mini 4K drone.

The app ingests a live RTMP video stream and a serial GPS telemetry feed, runs
a single YOLO tree-crown detection model, classifies each visible tree as
HIGH / MID / LOW risk based on detection confidence, overlays color-coded
bounding boxes and a HUD, geotags confirmed HIGH-risk trees, and exports a
session summary report on demand.

## Repository Layout

```
coconut_monitor/
├── main.py                  # App entry point
├── streaming_engine.py      # Core detection/tracking/classification pipeline
├── video_capture.py         # RTMP capture thread
├── telemetry_reader.py      # ESP32 serial GPS thread
├── frame_sync.py            # Frame ↔ GPS sync buffer
├── session_logger.py        # Per-detection logging + CSV/GeoJSON export
├── report_generator.py      # End-of-session HTML report
├── ui/
│   ├── main_window.py       # Top-level QMainWindow
│   ├── video_widget.py      # Live annotated video display
│   ├── control_panel.py     # Session controls sidebar
│   ├── stats_panel.py       # Live count cards (HIGH/MID/LOW/TOTAL)
│   ├── map_widget.py        # Mini geotag map
│   └── settings_dialog.py   # RTMP URL, serial port, model paths, thresholds
├── config.py                # Pydantic app config + JSON persistence
├── models/
│   └── tree_crown_yolo.pt   # (user-supplied YOLO weights)
├── assets/
│   └── templates/report_template.html
├── requirements.txt
└── README.md
```

## Setup

1. Create and activate a virtual environment:
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```
2. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
3. Place your trained YOLO weights at `models/tree_crown_yolo.pt`
   (or update the path in Settings).
4. Run the app:
   ```powershell
   python main.py
   ```

## Usage

- **File → Settings** to configure the RTMP URL, serial port/baud, detection
  thresholds, and model path.
- **Start Session** begins video capture and GPS telemetry ingestion.
- Live detections are drawn on the video feed and tallied in the sidebar;
  HIGH-risk trees are geotagged automatically the first time they cross the
  HIGH threshold.
- **Stop Session** ends capture, exports `detections.csv`, `detections.geojson`,
  and `summary.json` under `sessions/<timestamp>/`, and opens an HTML session
  report in your default browser.
- **Session → Export Report Now** can trigger an export mid-session without
  stopping capture.

## Memory-efficient UI

The interface and pipeline are tuned to run on low-memory machines:

- **Frame downscaling**: incoming frames wider than `max_frame_width`
  (default 960px, configurable in Settings → Detection) are downscaled
  before inference/drawing, keeping per-frame memory and CPU cost bounded
  regardless of the source stream's native resolution (e.g. 4K drone
  footage). Set to `0` to disable.
- **Track eviction**: trees that drop out of frame for more than
  `track_ttl_frames` (default 60) are pruned from the tracker instead of
  accumulating indefinitely over a long session.
- **Fewer frame copies**: the video widget reuses the single RGB conversion
  buffer per frame instead of taking an extra defensive copy.
- **Leaner layout**: a more compact default window size, a simplified menu
  bar (no duplicate entries), and a smaller minimum video-panel size so the
  app fits comfortably on constrained displays/systems.

## Notes

- Video capture expects an RTMP server (e.g. [MediaMTX](https://github.com/bluenviron/mediamtx))
  relaying the drone's stream, e.g. `rtmp://127.0.0.1:1935/live/drone`.
- GPS telemetry is read from a serial-connected ESP32 ground station sending
  NMEA sentences (GGA/RMC) or compact JSON lines `{"lat": .., "lon": .., "alt": ..}`.
- All map rendering is done with vector drawing — no internet connection or
  external tile server is required at runtime.

## YOLOv5 vs YOLOv8+ model weights

`streaming_engine.py` accepts either weight format transparently:

- **YOLOv8+ checkpoints** (trained with the `ultralytics` package) load via
  `ultralytics.YOLO()` directly.
- **Legacy YOLOv5 checkpoints** (trained with `ultralytics/yolov5`) are
  detected automatically and loaded via `torch.hub.load('ultralytics/yolov5', ...)`
  instead, since YOLOv5 weights are not forwards-compatible with the YOLOv8+ loader.

If you see a `models.common` import error when loading a YOLOv5 checkpoint,
it's due to a namespace collision between this project's `models/` weights
folder and YOLOv5's own `models` Python package used to unpickle the
checkpoint — `streaming_engine.py` already works around this internally.

**Note on risk classification:** with the coconut-cluster detection stage
removed, HIGH/MID/LOW risk is now derived from the tree-crown model's own
detection confidence (lower confidence → higher assumed risk), smoothed over
a rolling vote window. This is a proxy signal, not a direct health
measurement — tune `high_threshold`/`mid_threshold` in Settings to match your
model's confidence distribution.
