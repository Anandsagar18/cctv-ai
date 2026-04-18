import threading
from collections import deque
from typing import List, Tuple, Optional
import numpy as np
import time


class FrameBuffer:
    """
    Thread-safe rolling buffer of (frame, timestamp) pairs.

    Design decisions:
    - deque(maxlen=N) is the only data structure for this job. It has O(1)
      append and automatic eviction of old frames — no manual GC needed.
    - A threading.Lock protects all reads and writes. The lock is held for
      the minimum possible time (a single append or a list copy).
    - get_clip() returns a shallow copy of the deque snapshot so the caller
      owns the data and the buffer can keep filling without blocking.
    - maxlen is computed from desired_seconds × fps at construction time so
      the rest of the system thinks in time, not in frame counts.
    """

    def __init__(self, pre_event_seconds: int = 10, fps: int = 30):
        self._maxlen = pre_event_seconds * fps
        self._buffer: deque = deque(maxlen=self._maxlen)
        self._lock = threading.Lock()
        self._fps = fps

    # ── Public API ────────────────────────────────────────────────────────────

    def push(self, frame: np.ndarray, timestamp: float) -> None:
        """Add a frame to the buffer. Called from the reader thread."""
        with self._lock:
            self._buffer.append((frame, timestamp))

    def get_clip(self, last_n_seconds: Optional[float] = None) -> List[Tuple[np.ndarray, float]]:
        """
        Returns a snapshot of the buffer as a list.

        If last_n_seconds is specified, returns only the frames within that
        time window ending at the most recent frame. Otherwise returns all frames.

        Called from the EventManager thread — does NOT block the reader.
        """
        with self._lock:
            if not self._buffer:
                return []

            if last_n_seconds is None:
                return list(self._buffer)

            cutoff = self._buffer[-1][1] - last_n_seconds
            return [(f, t) for f, t in self._buffer if t >= cutoff]

    def get_latest_frame(self) -> Tuple[Optional[np.ndarray], Optional[float]]:
        """Returns the most recent frame without consuming it."""
        with self._lock:
            if not self._buffer:
                return None, None
            frame, ts = self._buffer[-1]
            return frame, ts

    @property
    def size(self) -> int:
        with self._lock:
            return len(self._buffer)

    @property
    def capacity(self) -> int:
        return self._maxlen

    @property
    def fill_percent(self) -> float:
        return (self.size / self._maxlen) * 100.0