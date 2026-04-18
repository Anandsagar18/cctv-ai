import threading
import time
import queue
from dataclasses import dataclass
from typing import Optional
import cv2
from monitoring.logger import get_logger

logger = get_logger(__name__)


@dataclass
class StreamConfig:
    rtsp_url: str
    reconnect_delay: float = 2.0      # seconds between reconnect attempts
    reconnect_max_delay: float = 30.0 # exponential backoff ceiling
    watchdog_timeout: float = 5.0     # seconds before watchdog triggers
    queue_maxsize: int = 30           # ~1s of frames at 30fps; drops old frames if full


class StreamReader:
    """
    Reads frames from an RTSP stream on a daemon thread.

    Design decisions:
    - Daemon thread: dies automatically when the main process exits.
    - Bounded queue (maxsize=30): drops the OLDEST frame when full rather than
      blocking the producer. This keeps the consumer always working on fresh data.
    - Exponential backoff: prevents hammering the camera on persistent failure.
    - Watchdog: detects stale streams where VideoCapture.read() hangs silently.
    """

    def __init__(self, config: StreamConfig):
        self.config = config
        self._frame_queue: queue.Queue = queue.Queue(maxsize=config.queue_maxsize)
        self._stop_event = threading.Event()
        self._last_frame_time: float = 0.0
        self._reader_thread: Optional[threading.Thread] = None
        self._watchdog_thread: Optional[threading.Thread] = None
        self._reconnect_flag = threading.Event()  # set by watchdog, cleared by reader

    # ── Public API ────────────────────────────────────────────────────────────

    def start(self) -> None:
        """Start the reader and watchdog threads."""
        self._stop_event.clear()
        self._reader_thread = threading.Thread(
            target=self._read_loop, name="StreamReader", daemon=True
        )
        self._watchdog_thread = threading.Thread(
            target=self._watchdog_loop, name="StreamWatchdog", daemon=True
        )
        self._reader_thread.start()
        self._watchdog_thread.start()
        logger.info("StreamReader started", url=self.config.rtsp_url)

    def stop(self) -> None:
        """Signal both threads to exit gracefully."""
        self._stop_event.set()
        if self._reader_thread:
            self._reader_thread.join(timeout=5.0)
        logger.info("StreamReader stopped")

    def get_frame(self, timeout: float = 1.0):
        """
        Returns (frame, timestamp) or (None, None) on timeout.
        Called by the pipeline on the main thread.
        """
        try:
            return self._frame_queue.get(timeout=timeout)
        except queue.Empty:
            return None, None

    @property
    def is_alive(self) -> bool:
        return self._reader_thread is not None and self._reader_thread.is_alive()

    # ── Private: reader thread ────────────────────────────────────────────────

    def _read_loop(self) -> None:
        delay = self.config.reconnect_delay

        while not self._stop_event.is_set():
            cap = self._open_capture()
            if cap is None:
                # Failed to open — wait with backoff, then retry
                logger.warning("Failed to open stream, retrying", delay=delay)
                time.sleep(delay)
                delay = min(delay * 2, self.config.reconnect_max_delay)
                continue

            delay = self.config.reconnect_delay  # reset on success
            logger.info("Stream connected")

            while not self._stop_event.is_set() and not self._reconnect_flag.is_set():
                ok, frame = cap.read()
                if not ok:
                    logger.warning("Stream read failed — reconnecting")
                    break

                self._last_frame_time = time.monotonic()

                # Non-blocking put: if queue is full, drop the oldest frame
                if self._frame_queue.full():
                    try:
                        self._frame_queue.get_nowait()
                    except queue.Empty:
                        pass

                self._frame_queue.put((frame, self._last_frame_time))

            self._reconnect_flag.clear()
            cap.release()

    def _open_capture(self) -> Optional[cv2.VideoCapture]:
        cap = cv2.VideoCapture(self.config.rtsp_url, cv2.CAP_FFMPEG)
        if not cap.isOpened():
            return None
        # Minimize internal OpenCV buffer to reduce latency
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    # ── Private: watchdog thread ──────────────────────────────────────────────

    def _watchdog_loop(self) -> None:
        """
        Monitors time since last frame. If it exceeds the timeout, it signals
        the reader thread to drop the current capture and reconnect.
        This handles the case where VideoCapture.read() hangs silently on
        a dead stream without raising an error.
        """
        self._last_frame_time = time.monotonic()  # initialise

        while not self._stop_event.is_set():
            time.sleep(1.0)
            elapsed = time.monotonic() - self._last_frame_time
            if elapsed > self.config.watchdog_timeout:
                logger.warning(
                    "Watchdog triggered: no frame received",
                    elapsed_seconds=round(elapsed, 1),
                )
                self._reconnect_flag.set()
                self._last_frame_time = time.monotonic()  # reset to avoid re-trigger