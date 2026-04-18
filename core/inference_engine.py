from __future__ import annotations
import time
from dataclasses import dataclass, field
from typing import List, Optional
import numpy as np
import torch
from ultralytics import YOLO
from monitoring.logger import get_logger

logger = get_logger(__name__)

COCO_PERSON_CLASS_ID = 0  # YOLOv8 trained on COCO — class 0 is always "person"


@dataclass
class Detection:
    """A single person detection from one frame."""
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    frame_timestamp: float = 0.0

    @property
    def centroid_x(self) -> float:
        """Horizontal centre of the bounding box."""
        return (self.x1 + self.x2) / 2.0

    @property
    def foot_x(self) -> float:
        """
        Bottom-centre X — where the person's feet touch the ground.
        This is the correct point to use for zone intersection, not the
        box centroid, because the zone polygon represents a floor region.
        """
        return (self.x1 + self.x2) / 2.0

    @property
    def foot_y(self) -> float:
        """Bottom-centre Y."""
        return self.y2

    @property
    def area(self) -> float:
        return (self.x2 - self.x1) * (self.y2 - self.y1)


@dataclass
class InferenceConfig:
    model_path: str = "yolov8n.pt"    # nano: fastest; swap to yolov8s/m for accuracy
    device: str = "auto"              # "auto" | "cpu" | "cuda" | "cuda:0"
    confidence_threshold: float = 0.50
    iou_threshold: float = 0.45       # NMS IoU — 0.45 is YOLO default
    input_size: int = 640             # inference resolution (must be multiple of 32)
    half_precision: bool = True       # FP16 on GPU — halves VRAM, ~same accuracy


class InferenceEngine:
    """
    Thin, stateless wrapper around YOLOv8 for person detection.

    Design decisions:
    - Model is loaded once at construction. Never reloaded mid-run.
    - FP16 (half precision) is enabled on GPU by default. On a T4 GPU this
      reduces VRAM from ~1.2GB to ~600MB and keeps throughput well above 10fps.
    - Only class 0 (person) predictions are returned. All other COCO classes
      are discarded at the tensor level before any Python overhead.
    - The engine is intentionally NOT thread-safe — call it from one thread
      only (the pipeline's inference thread). YOLO's internal CUDA context is
      not designed for concurrent calls from multiple threads.
    - verbose=False suppresses per-frame ultralytics console output.
    """

    def __init__(self, config: InferenceConfig):
        self.config = config
        self._model: Optional[YOLO] = None
        self._device: str = ""
        self._inference_times: List[float] = []  # rolling window for monitoring

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def load(self) -> None:
        """Load the model onto the target device. Call once at startup."""
        device = self._resolve_device()
        logger.info("Loading YOLO model", model=self.config.model_path, device=device)
        self._model = YOLO(self.config.model_path)
        self._device = device

        # Warm-up: run one dummy inference to initialise CUDA kernels.
        # Without this, the first real inference takes 3-5x longer.
        dummy = np.zeros((self.config.input_size, self.config.input_size, 3), dtype=np.uint8)
        self._model.predict(
            dummy,
            device=device,
            half=self.config.half_precision and device != "cpu",
            verbose=False,
        )
        logger.info("Inference engine ready", device=device)

    def unload(self) -> None:
        """Release GPU memory. Call on shutdown."""
        if self._model is not None:
            del self._model
            self._model = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            logger.info("Inference engine unloaded")

    # ── Inference ─────────────────────────────────────────────────────────────

    def detect(self, frame: np.ndarray, timestamp: float = 0.0) -> List[Detection]:
        """
        Run person detection on a single frame.

        Returns a list of Detection objects (may be empty).
        Raises RuntimeError if called before load().
        """
        if self._model is None:
            raise RuntimeError("InferenceEngine.load() must be called before detect()")

        t0 = time.monotonic()

        results = self._model.predict(
            frame,
            device=self._device,
            half=self.config.half_precision and self._device != "cpu",
            conf=self.config.confidence_threshold,
            iou=self.config.iou_threshold,
            imgsz=self.config.input_size,
            classes=[COCO_PERSON_CLASS_ID],  # only persons — skip all other COCO classes
            verbose=False,
        )

        elapsed = time.monotonic() - t0
        self._record_inference_time(elapsed)

        return self._parse_results(results, timestamp)

    # ── Private ───────────────────────────────────────────────────────────────

    def _resolve_device(self) -> str:
        if self.config.device != "auto":
            return self.config.device
        if torch.cuda.is_available():
            logger.info("GPU detected", name=torch.cuda.get_device_name(0))
            return "cuda"
        logger.warning("No GPU detected — running on CPU. Expect high latency.")
        return "cpu"

    def _parse_results(self, results, timestamp: float) -> List[Detection]:
        detections: List[Detection] = []
        for result in results:
            if result.boxes is None:
                continue
            # .xyxy gives absolute pixel coords: [x1, y1, x2, y2]
            # .conf gives confidence scores
            boxes = result.boxes.xyxy.cpu().numpy()
            confs = result.boxes.conf.cpu().numpy()

            for (x1, y1, x2, y2), conf in zip(boxes, confs):
                detections.append(Detection(
                    x1=float(x1), y1=float(y1),
                    x2=float(x2), y2=float(y2),
                    confidence=float(conf),
                    frame_timestamp=timestamp,
                ))
        return detections

    def _record_inference_time(self, elapsed: float) -> None:
        self._inference_times.append(elapsed)
        if len(self._inference_times) > 100:
            self._inference_times.pop(0)

    @property
    def avg_inference_ms(self) -> float:
        if not self._inference_times:
            return 0.0
        return (sum(self._inference_times) / len(self._inference_times)) * 1000