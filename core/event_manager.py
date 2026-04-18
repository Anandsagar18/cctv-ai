from __future__ import annotations
import time
import uuid
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Set
import cv2
import numpy as np
import httpx
from monitoring.logger import get_logger
from core.zone_checker import ZoneEvent
from core.frame_buffer import FrameBuffer

logger = get_logger(__name__)

ABSENCE_GRACE_SECONDS = 3.0   # seconds without detection before zone is "clear"
MIN_INTERVAL_SECONDS  = 15.0  # minimum gap between two events on the same zone


@dataclass
class EventPayload:
    event_id: str
    timestamp: float
    zone_id: str
    zone_name: str
    confidence: float
    foot_x: float
    foot_y: float
    snapshot_path: str
    clip_path: str

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)


class ZonePresenceTracker:
    """
    State machine per zone:
        ABSENT --(detection)--> PRESENT  -> fire event
        PRESENT --(detection)--> PRESENT -> suppress
        PRESENT --(no detection for N sec)--> ABSENT -> zone is clear
    This replaces the old timer-only cooldown that caused the event storm
    (events=284 for detections=448 in the logs).
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._last_seen: Dict[str, float] = {}
        self._last_event: Dict[str, float] = {}
        self._occupied: Set[str] = set()

    def should_fire(self, zone_id: str) -> bool:
        now = time.monotonic()
        with self._lock:
            self._last_seen[zone_id] = now
            if zone_id in self._occupied:
                return False
            if (now - self._last_event.get(zone_id, 0.0)) < MIN_INTERVAL_SECONDS:
                return False
            self._occupied.add(zone_id)
            self._last_event[zone_id] = now
            return True

    def tick(self) -> None:
        now = time.monotonic()
        with self._lock:
            cleared = {
                zid for zid in self._occupied
                if (now - self._last_seen.get(zid, 0.0)) > ABSENCE_GRACE_SECONDS
            }
            self._occupied -= cleared
            if cleared:
                logger.debug("Zones cleared (person left)", zones=list(cleared))


class EventManager:
    def __init__(self, output_dir: str, backend_url: str,
                 clip_seconds: float = 10.0, fps: int = 30, max_workers: int = 2):
        self._output_dir = Path(output_dir)
        self._backend_url = backend_url.rstrip("/")
        self._clip_seconds = clip_seconds
        self._fps = fps
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="EventWorker")
        self._tracker = ZonePresenceTracker()
        self._http_client = httpx.Client(timeout=5.0)
        self._output_dir.mkdir(parents=True, exist_ok=True)

    def handle(self, zone_event: ZoneEvent, buffer: FrameBuffer, trigger_frame: np.ndarray) -> None:
        self._tracker.tick()
        if not self._tracker.should_fire(zone_event.zone_id):
            return
        self._executor.submit(self._process_event, zone_event, buffer, trigger_frame)

    def shutdown(self) -> None:
        logger.info("EventManager shutting down — waiting for in-flight events")
        self._executor.shutdown(wait=True)
        self._http_client.close()
        logger.info("EventManager shut down cleanly")

    def _process_event(self, zone_event: ZoneEvent, buffer: FrameBuffer, trigger_frame: np.ndarray) -> None:
        event_id = str(uuid.uuid4())[:8]
        ts = time.time()
        try:
            snapshot_path = self._save_snapshot(trigger_frame, event_id)
            clip_path = self._save_clip(buffer, event_id)
            payload = EventPayload(
                event_id=event_id, timestamp=ts,
                zone_id=zone_event.zone_id, zone_name=zone_event.zone_name,
                confidence=round(zone_event.detection.confidence, 4),
                foot_x=round(zone_event.foot_point[0], 1),
                foot_y=round(zone_event.foot_point[1], 1),
                snapshot_path=str(snapshot_path), clip_path=str(clip_path),
            )
            self._post_event(payload)
            logger.info("Event processed", event_id=event_id, zone=zone_event.zone_name, clip=clip_path.name)
        except Exception as e:
            logger.error("Event processing failed", event_id=event_id, error=str(e))

    def _save_snapshot(self, frame: np.ndarray, event_id: str) -> Path:
        path = self._output_dir / "snapshots" / f"{event_id}.jpg"
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
        return path

    def _save_clip(self, buffer: FrameBuffer, event_id: str) -> Path:
        frames_with_ts = buffer.get_clip(last_n_seconds=self._clip_seconds)
        path = self._output_dir / "clips" / f"{event_id}.mp4"
        path.parent.mkdir(parents=True, exist_ok=True)
        if not frames_with_ts:
            path.touch()
            return path
        h, w = frames_with_ts[0][0].shape[:2]
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), self._fps, (w, h))
        for frame, _ in frames_with_ts:
            writer.write(frame)
        writer.release()
        return path

    def _post_event(self, payload: EventPayload) -> None:
        try:
            resp = self._http_client.post(f"{self._backend_url}/events", json=asdict(payload))
            resp.raise_for_status()
        except httpx.HTTPError as e:
            logger.error("Failed to POST event to backend", error=str(e))
