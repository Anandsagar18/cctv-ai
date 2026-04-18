"""
api/routes/media.py

Serves snapshots and clips by event_id (with or without file extension).
Also serves zones.json for the frontend overlay.
"""
from pathlib import Path
import os
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, JSONResponse

router = APIRouter(prefix="/media", tags=["media"])

_OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", "storage/events"))
_ZONES_PATH = Path(os.getenv("ZONES_PATH", "config/zones.json"))


def _strip_ext(name: str) -> str:
    """Accept '877be388' or '877be388.jpg' — always return the bare ID."""
    return Path(name).stem


@router.get("/snapshots/{filename}")
def get_snapshot(filename: str):
    event_id = _strip_ext(filename)
    path = _OUTPUT_DIR / "snapshots" / f"{event_id}.jpg"
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Snapshot not found: {event_id}")
    return FileResponse(str(path), media_type="image/jpeg",
                        headers={"Cache-Control": "no-cache"})


@router.get("/clips/{filename}")
def get_clip(filename: str):
    event_id = _strip_ext(filename)
    path = _OUTPUT_DIR / "clips" / f"{event_id}.mp4"
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Clip not found: {event_id}")
    return FileResponse(str(path), media_type="video/mp4")


@router.get("/zones")
def get_zones():
    """Returns zones.json so the frontend can draw zone overlays."""
    if not _ZONES_PATH.exists():
        return JSONResponse({"zones": []})
    import json
    with open(_ZONES_PATH) as f:
        return JSONResponse(json.load(f))
