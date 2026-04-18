"""
api/routes/stream.py

MJPEG stream endpoint + latest-frame snapshot endpoint.

The pipeline pushes frames into a shared FrameStore (in-process singleton).
The API reads from it to serve:
  GET /stream/feed   — MJPEG stream (img src in the browser)
  GET /stream/frame  — single JPEG (for polling fallback)
  POST /stream/frame — pipeline pushes a frame here

Design: the pipeline calls POST /stream/frame every N frames (e.g. every 3rd)
with the annotated JPEG bytes. The API stores only the latest frame in memory
(~50-100KB). MJPEG clients get it at ~10fps. Zero disk I/O in the hot path.
"""
import asyncio
import time
import threading
from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse, Response

router = APIRouter(prefix="/stream", tags=["stream"])


class FrameStore:
    """
    In-memory store for the latest annotated JPEG frame.
    Thread-safe: pipeline writes from its thread, API reads from async context.
    """
    def __init__(self):
        self._lock = threading.Lock()
        self._frame: bytes = b""
        self._timestamp: float = 0.0
        self._subscribers: list = []   # asyncio.Queue per connected MJPEG client

    def push(self, jpeg_bytes: bytes) -> None:
        with self._lock:
            self._frame = jpeg_bytes
            self._timestamp = time.monotonic()
            # Notify all MJPEG subscribers
            for q in list(self._subscribers):
                try:
                    q.put_nowait(jpeg_bytes)
                except asyncio.QueueFull:
                    pass  # client too slow — skip this frame

    def get_latest(self) -> bytes:
        with self._lock:
            return self._frame

    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=2)
        with self._lock:
            self._subscribers.append(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        with self._lock:
            try:
                self._subscribers.remove(q)
            except ValueError:
                pass

    @property
    def has_frame(self) -> bool:
        with self._lock:
            return len(self._frame) > 0

    @property
    def age_seconds(self) -> float:
        with self._lock:
            if self._timestamp == 0:
                return 999.0
            return time.monotonic() - self._timestamp


# Singleton shared between this router and the pipeline push route
frame_store = FrameStore()

BOUNDARY = b"--frame"
MJPEG_CONTENT_TYPE = 'multipart/x-mixed-replace; boundary=frame'


async def _mjpeg_generator(request: Request):
    """Async generator that yields MJPEG parts to a streaming HTTP response."""
    q = frame_store.subscribe()
    try:
        while True:
            if await request.is_disconnected():
                break
            try:
                jpeg = await asyncio.wait_for(q.get(), timeout=5.0)
            except asyncio.TimeoutError:
                # No frame for 5s — send a keepalive boundary so the browser
                # doesn't close the connection, then loop
                yield BOUNDARY + b"\r\n\r\n"
                continue

            yield (
                BOUNDARY + b"\r\n"
                b"Content-Type: image/jpeg\r\n"
                b"Content-Length: " + str(len(jpeg)).encode() + b"\r\n"
                b"\r\n" +
                jpeg +
                b"\r\n"
            )
    finally:
        frame_store.unsubscribe(q)


@router.get("/feed")
async def mjpeg_feed(request: Request):
    """
    MJPEG stream. Use as <img src="/stream/feed"> in the browser.
    Works in all modern browsers. No JS required for the stream itself.
    """
    return StreamingResponse(
        _mjpeg_generator(request),
        media_type=MJPEG_CONTENT_TYPE,
        headers={"Cache-Control": "no-cache, no-store"},
    )


@router.get("/frame")
def latest_frame():
    """Returns the latest annotated JPEG as a single image."""
    jpeg = frame_store.get_latest()
    if not jpeg:
        # Return a tiny placeholder if no frame yet
        return Response(content=b"", media_type="image/jpeg", status_code=204)
    return Response(
        content=jpeg,
        media_type="image/jpeg",
        headers={"Cache-Control": "no-cache"},
    )


@router.post("/frame", status_code=204)
async def push_frame(request: Request):
    """
    Called by the pipeline to push the latest annotated JPEG.
    Body: raw JPEG bytes (Content-Type: image/jpeg).
    """
    body = await request.body()
    if body:
        frame_store.push(body)
    return Response(status_code=204)
