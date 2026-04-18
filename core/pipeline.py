from __future__ import annotations
import signal
import time
import threading
import httpx
from dataclasses import dataclass, field
from monitoring.logger import get_logger
from core.stream_reader import StreamReader, StreamConfig
from core.frame_buffer import FrameBuffer
from core.inference_engine import InferenceEngine, InferenceConfig
from core.zone_checker import ZoneChecker
from core.event_manager import EventManager
from core.frame_annotator import FrameAnnotator

logger = get_logger(__name__)


@dataclass
class PipelineConfig:
    rtsp_url: str
    model_path: str = "yolov8n.pt"
    confidence_threshold: float = 0.50
    input_size: int = 640
    half_precision: bool = True
    frame_skip: int = 3
    pre_event_seconds: int = 10
    fps: int = 30
    zones_path: str = "config/zones.json"
    output_dir: str = "storage/events"
    backend_url: str = "http://localhost:8000"
    log_interval_frames: int = 300
    # Stream push: push annotated JPEG to API every N inferred frames
    stream_push_every: int = 1    # 1 = push every inferred frame (~10fps)
    stream_jpeg_quality: int = 65  # lower = smaller payload, faster push


class Pipeline:
    """
    Orchestrator — same thread model as before, now also:
    - FrameAnnotator draws zone polygons + bounding boxes on each inferred frame
    - Pushes annotated JPEG to POST /stream/frame on the API (non-blocking thread)
    """

    def __init__(self, config: PipelineConfig):
        self.config = config
        self._running = False

        self._stream = StreamReader(StreamConfig(rtsp_url=config.rtsp_url))
        self._buffer = FrameBuffer(pre_event_seconds=config.pre_event_seconds, fps=config.fps)
        self._inference = InferenceEngine(InferenceConfig(
            model_path=config.model_path,
            confidence_threshold=config.confidence_threshold,
            input_size=config.input_size,
            half_precision=config.half_precision,
        ))
        self._zone_checker = ZoneChecker(config.zones_path)
        self._event_manager = EventManager(
            output_dir=config.output_dir,
            backend_url=config.backend_url,
            clip_seconds=config.pre_event_seconds,
            fps=config.fps,
        )
        self._annotator = FrameAnnotator(
            zones_path=config.zones_path,
            frame_width=640,
            frame_height=480,
        )
        # Separate httpx client just for stream pushes — short timeout, fire-and-forget
        self._stream_client = httpx.Client(timeout=0.5)
        self._push_counter = 0

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def start(self) -> None:
        logger.info("Pipeline starting")
        self._register_signal_handlers()
        self._inference.load()
        self._stream.start()
        self._running = True
        logger.info(
            "Pipeline running",
            zones=self._zone_checker.zone_count,
            frame_skip=self.config.frame_skip,
            model=self.config.model_path,
        )
        try:
            self._run_loop()
        finally:
            self._shutdown()

    def stop(self) -> None:
        self._running = False

    # ── Hot loop ──────────────────────────────────────────────────────────────

    def _run_loop(self) -> None:
        frame_count = 0
        skip_counter = 0
        total_detections = 0
        total_events = 0
        loop_start = time.monotonic()

        while self._running:
            frame, timestamp = self._stream.get_frame(timeout=1.0)
            if frame is None:
                continue

            self._buffer.push(frame, timestamp)
            frame_count += 1
            skip_counter += 1

            if skip_counter < self.config.frame_skip:
                continue
            skip_counter = 0

            # ── Inference ─────────────────────────────────────────────────
            try:
                detections = self._inference.detect(frame, timestamp)
            except Exception as e:
                logger.error("Inference error — skipping frame", error=str(e))
                continue

            total_detections += len(detections)

            # ── Zone check ────────────────────────────────────────────────
            zone_events = []
            if detections:
                zone_events = self._zone_checker.check(detections)
                for zone_event in zone_events:
                    total_events += 1
                    # Mark zone as alert in annotator (red highlight)
                    self._annotator.set_alert(zone_event.zone_id, True)
                    self._event_manager.handle(zone_event, self._buffer, frame)

            # Tick annotator alerts (clears zones where person left)
            self._event_manager._tracker.tick()
            # Sync alert state back to annotator
            for zone in self._zone_checker._zones:
                in_alert = zone.zone_id in self._event_manager._tracker._occupied
                self._annotator.set_alert(zone.zone_id, in_alert)

            # ── Annotate and push to stream ───────────────────────────────
            self._push_counter += 1
            if self._push_counter >= self.config.stream_push_every:
                self._push_counter = 0
                annotated = self._annotator.annotate(frame, detections)
                jpeg_bytes = self._annotator.to_jpeg(annotated, self.config.stream_jpeg_quality)
                # Non-blocking push in a daemon thread — never stall the loop
                t = threading.Thread(
                    target=self._push_stream_frame,
                    args=(jpeg_bytes,),
                    daemon=True,
                )
                t.start()

            # ── Periodic logging ──────────────────────────────────────────
            if frame_count % self.config.log_interval_frames == 0:
                elapsed = time.monotonic() - loop_start
                logger.info(
                    "Pipeline stats",
                    frames=frame_count,
                    effective_fps=round(frame_count / elapsed, 1),
                    detections=total_detections,
                    events=total_events,
                    buffer_fill=f"{self._buffer.fill_percent:.0f}%",
                    avg_inference_ms=round(self._inference.avg_inference_ms, 1),
                )

    # ── Stream push ───────────────────────────────────────────────────────────

    def _push_stream_frame(self, jpeg_bytes: bytes) -> None:
        """
        POST annotated JPEG to the API's /stream/frame endpoint.
        Runs on a daemon thread — if it fails or times out, the pipeline continues.
        """
        try:
            self._stream_client.post(
                f"{self.config.backend_url}/stream/frame",
                content=jpeg_bytes,
                headers={"Content-Type": "image/jpeg"},
            )
        except Exception:
            pass  # stream push failure never affects the CV pipeline

    # ── Shutdown ──────────────────────────────────────────────────────────────

    def _shutdown(self) -> None:
        logger.info("Pipeline shutting down")
        self._inference.unload()
        self._event_manager.shutdown()
        self._stream.stop()
        self._stream_client.close()
        logger.info("Pipeline shut down cleanly")

    def _register_signal_handlers(self) -> None:
        signal.signal(signal.SIGINT, self._handle_signal)
        signal.signal(signal.SIGTERM, self._handle_signal)

    def _handle_signal(self, signum, frame) -> None:
        logger.info("Received shutdown signal", signal=signum)
        self.stop()
