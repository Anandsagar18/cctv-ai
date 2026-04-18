from __future__ import annotations
import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple
from shapely.geometry import Point, Polygon
from monitoring.logger import get_logger
from core.inference_engine import Detection

logger = get_logger(__name__)


@dataclass
class Zone:
    """A single named restricted zone defined by a pixel-coordinate polygon."""
    zone_id: str
    name: str
    polygon: Polygon

    @classmethod
    def from_dict(cls, data: dict) -> "Zone":
        """
        Expected zones.json format per zone:
        {
            "id": "zone_1",
            "name": "Server Room Entrance",
            "polygon": [[120, 200], [380, 200], [380, 450], [120, 450]]
        }
        """
        points = [tuple(p) for p in data["polygon"]]
        if len(points) < 3:
            raise ValueError(f"Zone '{data['id']}' has fewer than 3 polygon vertices")
        return cls(
            zone_id=data["id"],
            name=data["name"],
            polygon=Polygon(points),
        )


@dataclass
class ZoneEvent:
    """Produced when a person's foot point falls inside a zone."""
    zone_id: str
    zone_name: str
    detection: Detection
    foot_point: Tuple[float, float]


class ZoneChecker:
    """
    Checks whether detected persons have crossed into any restricted zone.

    Design decisions:
    - Zones are loaded once from JSON and stored as pre-built Shapely Polygon
      objects. Shapely.contains() is a C-extension call — essentially free per
      frame (~1µs per point-in-polygon test).
    - We test the FOOT POINT (bottom-centre of bounding box), not the centroid.
      This correctly represents where a person is standing relative to floor zones.
    - supports_hot_reload(): call this + reload_zones() at runtime if you want
      to update zone polygons without restarting the pipeline.
    - Multiple zones are supported. If a person is in two overlapping zones,
      one ZoneEvent is emitted per zone.
    """

    def __init__(self, zones_path: str):
        self._zones_path = Path(zones_path)
        self._zones: List[Zone] = []
        self._load_zones()

    # ── Public API ────────────────────────────────────────────────────────────

    def check(self, detections: List[Detection]) -> List[ZoneEvent]:
        """
        Given a list of detections from one frame, return all ZoneEvents.
        Empty list means no intrusion detected.
        """
        events: List[ZoneEvent] = []
        for detection in detections:
            foot = Point(detection.foot_x, detection.foot_y)
            for zone in self._zones:
                if zone.polygon.contains(foot):
                    events.append(ZoneEvent(
                        zone_id=zone.zone_id,
                        zone_name=zone.name,
                        detection=detection,
                        foot_point=(detection.foot_x, detection.foot_y),
                    ))
                    logger.debug(
                        "Intrusion detected",
                        zone=zone.name,
                        foot=f"({detection.foot_x:.1f}, {detection.foot_y:.1f})",
                        confidence=round(detection.confidence, 3),
                    )
        return events

    def reload_zones(self) -> None:
        """Hot-reload zone definitions from disk. Safe to call from any thread."""
        logger.info("Hot-reloading zone definitions")
        self._load_zones()

    @property
    def zone_count(self) -> int:
        return len(self._zones)

    # ── Private ───────────────────────────────────────────────────────────────

    def _load_zones(self) -> None:
        if not self._zones_path.exists():
            raise FileNotFoundError(f"zones.json not found at {self._zones_path}")

        with open(self._zones_path) as f:
            data = json.load(f)

        zones = []
        for zone_data in data.get("zones", []):
            try:
                zone = Zone.from_dict(zone_data)
                if not zone.polygon.is_valid:
                    logger.warning("Invalid polygon for zone", zone_id=zone_data.get("id"))
                    continue
                zones.append(zone)
            except Exception as e:
                logger.error("Failed to load zone", zone_id=zone_data.get("id"), error=str(e))

        self._zones = zones
        logger.info("Zones loaded", count=len(self._zones), names=[z.name for z in self._zones])