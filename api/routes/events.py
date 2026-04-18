"""
api/routes/events.py

REST endpoints for intrusion events.

POST /events   — called by core/event_manager.py when an intrusion fires
GET  /events   — called by the frontend to load event history
GET  /events/{event_id} — single event detail
"""
from __future__ import annotations
import time
from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select, insert, desc
from sqlalchemy.engine import Connection

from api.schemas import EventPayload, EventResponse, EventRecord
from api.db import events_table, get_connection
from api.routes.ws import manager as ws_manager
from monitoring.logger import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/events", tags=["events"])

# Module-level counter for the health endpoint
_events_received: int = 0


@router.post("", response_model=EventResponse, status_code=201)
async def receive_event(
    payload: EventPayload,
    conn: Connection = Depends(get_connection),
):
    """
    Called by the CV pipeline's EventManager when an intrusion is confirmed.

    Writes the event to the database, then immediately broadcasts it to all
    connected WebSocket clients for real-time dashboard updates.
    """
    global _events_received

    # Upsert guard: if the pipeline retries, don't duplicate the record
    existing = conn.execute(
        select(events_table.c.id).where(
            events_table.c.event_id == payload.event_id
        )
    ).fetchone()

    if existing:
        logger.warning("Duplicate event_id — ignoring", event_id=payload.event_id)
        return EventResponse(event_id=payload.event_id, received=True)

    # Write to DB
    conn.execute(
        insert(events_table).values(
            event_id=payload.event_id,
            timestamp=payload.timestamp,
            zone_id=payload.zone_id,
            zone_name=payload.zone_name,
            confidence=payload.confidence,
            foot_x=payload.foot_x,
            foot_y=payload.foot_y,
            snapshot_path=payload.snapshot_path,
            clip_path=payload.clip_path,
            received_at=time.time(),
        )
    )
    conn.commit()
    _events_received += 1

    # Broadcast to WebSocket clients (non-blocking — fire and forget is fine here)
    await ws_manager.broadcast({
        "type": "intrusion_event",
        "payload": payload.model_dump(),
    })

    logger.info(
        "Event received and stored",
        event_id=payload.event_id,
        zone=payload.zone_name,
        confidence=payload.confidence,
        clients_notified=ws_manager.client_count,
    )

    return EventResponse(event_id=payload.event_id, received=True)


@router.get("", response_model=List[dict])
def list_events(
    limit: int = 50,
    zone_id: Optional[str] = None,
    conn: Connection = Depends(get_connection),
):
    """
    Returns the most recent intrusion events, newest first.
    Optionally filter by zone_id.
    """
    q = select(events_table).order_by(desc(events_table.c.timestamp)).limit(limit)
    if zone_id:
        q = q.where(events_table.c.zone_id == zone_id)

    rows = conn.execute(q).fetchall()
    return [dict(row._mapping) for row in rows]


@router.get("/{event_id}", response_model=dict)
def get_event(
    event_id: str,
    conn: Connection = Depends(get_connection),
):
    """Returns a single event by its event_id string."""
    row = conn.execute(
        select(events_table).where(events_table.c.event_id == event_id)
    ).fetchone()

    if row is None:
        raise HTTPException(status_code=404, detail=f"Event '{event_id}' not found")

    return dict(row._mapping)


def get_events_received_count() -> int:
    return _events_received