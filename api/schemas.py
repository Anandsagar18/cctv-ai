"""
api/schemas.py

The single source of truth for the event payload structure.
Both the pipeline (core/event_manager.py) and the API import from here.
If you need to add a field, change it in ONE place.
"""
from __future__ import annotations
from typing import Optional
from pydantic import BaseModel, Field
import time


class EventPayload(BaseModel):
    """
    Structured JSON event posted by the CV pipeline when an intrusion occurs.
    Mirrors core/event_manager.py::EventPayload exactly — kept in sync manually.
    """
    event_id: str = Field(..., description="Short UUID identifying this event")
    timestamp: float = Field(..., description="Unix timestamp of the intrusion")
    zone_id: str = Field(..., description="ID of the triggered zone")
    zone_name: str = Field(..., description="Human-readable zone name")
    confidence: float = Field(..., ge=0.0, le=1.0, description="YOLO detection confidence")
    foot_x: float = Field(..., description="X coordinate of person's foot in frame")
    foot_y: float = Field(..., description="Y coordinate of person's foot in frame")
    snapshot_path: str = Field(..., description="Absolute path to the JPEG snapshot")
    clip_path: str = Field(..., description="Absolute path to the MP4 clip")


class EventResponse(BaseModel):
    """Response returned by POST /events."""
    event_id: str
    received: bool = True


class EventRecord(EventPayload):
    """
    EventPayload extended with server-side metadata.
    Stored in the database and returned by GET /events.
    """
    id: int = Field(..., description="Auto-increment DB primary key")
    received_at: float = Field(default_factory=time.time)

    class Config:
        from_attributes = True


class WebSocketMessage(BaseModel):
    """Shape of messages broadcast over WebSocket to the frontend."""
    type: str = "intrusion_event"
    payload: EventPayload


class HealthResponse(BaseModel):
    status: str = "ok"
    events_received: int
    connected_clients: int