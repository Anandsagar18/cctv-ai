"""
core/frame_annotator.py

Draws bounding boxes and zone polygons onto a frame before streaming.
Kept separate from inference_engine.py so annotation never touches the hot path
(it runs only on frames that will be pushed to the MJPEG stream).
"""
from __future__ import annotations
import cv2
import json
import numpy as np
from pathlib import Path
from typing import List
from core.inference_engine import Detection

# Zone polygon colours (BGR for OpenCV)
ZONE_COLOR_NORMAL  = (0, 200, 100)   # green
ZONE_COLOR_ALERT   = (0, 80, 255)    # red
BOX_COLOR          = (0, 220, 255)   # yellow
TEXT_COLOR         = (255, 255, 255)
FONT               = cv2.FONT_HERSHEY_SIMPLEX


class FrameAnnotator:
    """
    Draws zone polygons and detection boxes on a copy of the frame.
    Does NOT modify the original frame passed in.
    """

    def __init__(self, zones_path: str, frame_width: int = 640, frame_height: int = 480):
        self._zones = []
        self._frame_w = frame_width
        self._frame_h = frame_height
        self._load_zones(zones_path)
        self._active_zones: set = set()  # zone_ids currently in alert state

    def _load_zones(self, zones_path: str) -> None:
        path = Path(zones_path)
        if not path.exists():
            return
        with open(path) as f:
            data = json.load(f)
        for z in data.get("zones", []):
            pts = np.array(z["polygon"], dtype=np.int32)
            self._zones.append({
                "id": z["id"],
                "name": z["name"],
                "pts": pts,
            })

    def set_alert(self, zone_id: str, active: bool) -> None:
        """Call from pipeline when a zone event fires / clears."""
        if active:
            self._active_zones.add(zone_id)
        else:
            self._active_zones.discard(zone_id)

    def annotate(self, frame: np.ndarray, detections: List[Detection]) -> np.ndarray:
        """
        Returns an annotated copy of the frame.
        Never mutates the input frame (safe to call while buffer holds the original).
        """
        out = frame.copy()

        # ── Draw zone polygons ────────────────────────────────────────────────
        for zone in self._zones:
            is_alert = zone["id"] in self._active_zones
            color = ZONE_COLOR_ALERT if is_alert else ZONE_COLOR_NORMAL
            alpha = 0.25 if is_alert else 0.12

            # Semi-transparent fill
            overlay = out.copy()
            cv2.fillPoly(overlay, [zone["pts"]], color)
            cv2.addWeighted(overlay, alpha, out, 1 - alpha, 0, out)

            # Solid border
            cv2.polylines(out, [zone["pts"]], isClosed=True, color=color, thickness=2)

            # Zone label at top-left vertex of polygon
            label_pt = tuple(zone["pts"][0])
            cv2.rectangle(out,
                          (label_pt[0], label_pt[1] - 20),
                          (label_pt[0] + len(zone["name"]) * 9, label_pt[1]),
                          color, -1)
            cv2.putText(out, zone["name"], (label_pt[0] + 3, label_pt[1] - 5),
                        FONT, 0.45, TEXT_COLOR, 1, cv2.LINE_AA)

        # ── Draw detection bounding boxes ─────────────────────────────────────
        for det in detections:
            x1, y1, x2, y2 = int(det.x1), int(det.y1), int(det.x2), int(det.y2)
            cv2.rectangle(out, (x1, y1), (x2, y2), BOX_COLOR, 2)

            label = f"person {det.confidence:.2f}"
            (lw, lh), _ = cv2.getTextSize(label, FONT, 0.45, 1)
            cv2.rectangle(out, (x1, y1 - lh - 6), (x1 + lw + 4, y1), BOX_COLOR, -1)
            cv2.putText(out, label, (x1 + 2, y1 - 4),
                        FONT, 0.45, (0, 0, 0), 1, cv2.LINE_AA)

            # Foot point marker
            cx, cy = int(det.foot_x), int(det.foot_y)
            cv2.circle(out, (cx, cy), 4, (0, 0, 255), -1)

        return out

    def to_jpeg(self, frame: np.ndarray, quality: int = 70) -> bytes:
        """Encode annotated frame to JPEG bytes for MJPEG stream."""
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            return b""
        return buf.tobytes()
