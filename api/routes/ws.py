"""
api/routes/ws.py

WebSocket endpoint for real-time intrusion alerts.

Design decisions:
- ConnectionManager holds a Set[WebSocket] of active connections.
  A set is used (not a list) so disconnect removes in O(1).
- broadcast() is called by the events route handler immediately after
  writing to the DB — same request, under 1ms extra latency.
- Each client receives the full EventPayload as JSON so the frontend
  needs zero additional API calls to display an alert.
- Stale connections (browser tab closed without clean disconnect) are
  detected via the send exception and removed from the active set.
"""
from __future__ import annotations
import json
from typing import Set
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from monitoring.logger import get_logger

logger = get_logger(__name__)

router = APIRouter()


class ConnectionManager:
    """Thread-safe (within FastAPI's single async event loop) WebSocket registry."""

    def __init__(self):
        self._active: Set[WebSocket] = set()

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self._active.add(ws)
        logger.info("WebSocket client connected", total=len(self._active))

    def disconnect(self, ws: WebSocket) -> None:
        self._active.discard(ws)
        logger.info("WebSocket client disconnected", total=len(self._active))

    async def broadcast(self, message: dict) -> None:
        """
        Send a JSON message to all connected clients.
        Stale connections are silently removed.
        """
        dead: Set[WebSocket] = set()
        for ws in list(self._active):
            try:
                await ws.send_json(message)
            except Exception:
                dead.add(ws)

        for ws in dead:
            self._active.discard(ws)

    @property
    def client_count(self) -> int:
        return len(self._active)


# Single global instance — shared by the events router via import
manager = ConnectionManager()


@router.websocket("/ws/alerts")
async def websocket_alerts(ws: WebSocket):
    """
    Connect to receive real-time intrusion alerts as JSON.

    Message format:
    {
        "type": "intrusion_event",
        "payload": { ...EventPayload fields... }
    }

    Send any message to receive a heartbeat pong (useful for keepalive).
    """
    await manager.connect(ws)
    try:
        while True:
            # Keep connection alive; handle client-initiated pings
            data = await ws.receive_text()
            if data == "ping":
                await ws.send_text("pong")
    except WebSocketDisconnect:
        manager.disconnect(ws)
    except Exception as e:
        logger.error("WebSocket error", error=str(e))
        manager.disconnect(ws)