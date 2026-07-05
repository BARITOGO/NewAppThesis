"""Frame <-> GPS synchronization buffer.

Matches each incoming video frame timestamp to the closest-in-time
TelemetryFix so StreamingEngine.process_frame() always gets a synced pair.
"""

from __future__ import annotations

import threading
from collections import deque
from typing import Deque, Optional

from streaming_engine import TelemetryFix

MAX_FIXES = 60


class FrameGPSSync:
    """Thread-safe rolling buffer of GPS fixes, queryable by frame timestamp."""

    def __init__(self, max_fix_age_s: float = 2.0):
        self.max_fix_age_s = max_fix_age_s
        self._fixes: Deque[TelemetryFix] = deque(maxlen=MAX_FIXES)
        self._lock = threading.Lock()

    def push_fix(self, fix: TelemetryFix) -> None:
        with self._lock:
            self._fixes.append(fix)

    def get_fix_for_frame(self, frame_timestamp: float) -> Optional[TelemetryFix]:
        with self._lock:
            if not self._fixes:
                return None
            closest = min(self._fixes, key=lambda f: abs(f.timestamp - frame_timestamp))

        if abs(closest.timestamp - frame_timestamp) > self.max_fix_age_s:
            return None
        return closest
