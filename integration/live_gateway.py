"""Live sensor-to-dashboard gateway using the existing C-UAS fusion policy.

Run from project root: python -m uvicorn integration.live_gateway:app --host 127.0.0.1 --port 8000

Producers POST epoch-second timestamps from clocks synchronized to the gateway.
Physical pan/tilt commands and same-target verification are NOT implemented here.
"""

import os
import threading
import time
from typing import Literal

from fastapi import FastAPI, HTTPException, Request, Response
from pydantic import BaseModel, Field

from fusion.timestamped_fusion import TimedObservation, fuse_at

app = FastAPI(title="C-UAS Local Live Gateway", version="0.1")
_lock = threading.RLock()
_latest: dict[str, TimedObservation | None] = {"acoustic": None, "thermal": None}
_latest_thermal_metadata: dict | None = None
_latest_frame: bytes | None = None
_latest_frame_at: float | None = None
_frame_source = "basler_rgb"
_MAX_AGE = float(os.getenv("CUAS_MAX_OBSERVATION_AGE_SEC", "0.5"))


class ObservationPayload(BaseModel):
    timestamp_sec: float = Field(ge=0)
    healthy: bool = True
    detected: bool
    confirmed: bool = False
    azimuth_deg: float | None = Field(default=None, ge=-180, le=180)
    elevation_deg: float | None = Field(default=None, ge=-90, le=90)
    coordinate_frame: str = Field(min_length=1)
    track_id: int | None = Field(default=None, ge=1)
    center_x_px: float | None = Field(default=None, ge=0, lt=160)
    center_y_px: float | None = Field(default=None, ge=0, lt=120)


def _fresh(obs: TimedObservation | None, now: float) -> bool:
    return bool(obs is not None and obs.healthy and 0 <= now - obs.timestamp_sec <= _MAX_AGE)


def _snapshot() -> dict:
    now = time.time()
    with _lock:
        a = _latest["acoustic"]
        t = _latest["thermal"]
        frame_time = _latest_frame_at
        thermal_metadata = _latest_thermal_metadata
    decision = fuse_at(now, a, t, max_age_sec=_MAX_AGE)
    # The existing policy can identify an *eligible* search cue, but neither
    # cross-sensor identity nor physical gimbal authorization is established.
    return {
        "source": "local_live_gateway",
        "timestamp_sec": now,
        "operational_state": decision.mode,
        "fusion_reason": decision.reason,
        "cue_eligible": decision.cue_eligible,
        "search_azimuth_deg": decision.azimuth_deg,
        "search_elevation_deg": decision.elevation_deg,
        "same_target_verified": False,
        "ptz_command_authorized": False,
        "acoustic": {"healthy": _fresh(a, now), "detected": bool(_fresh(a, now) and a.detected) if a else False},
        "thermal": {"healthy": _fresh(t, now), "detected": bool(_fresh(t, now) and t.detected) if t else False},
        "latest_visual_observation": None,
        "thermal_motion": (
            thermal_metadata
            if _fresh(t, now) else None
        ),
        "rgb_frame_recent": frame_time is not None and 0 <= now - frame_time <= 3.0,
    }


@app.get("/health")
def health():
    return {"status": "ok", "source": "local_live_gateway"}


@app.post("/api/v1/observations/{modality}")
def post_observation(modality: Literal["acoustic", "thermal"], payload: ObservationPayload):
    now = time.time()
    # Fail closed on timestamps from a different time origin or badly unsynced clock.
    if abs(payload.timestamp_sec - now) > 5.0:
        raise HTTPException(422, "Sensor timestamp must be synchronized epoch seconds (within 5 s)")
    if modality != "thermal" and any(
        value is not None for value in (
            payload.track_id,
            payload.center_x_px,
            payload.center_y_px,
        )
    ):
        raise HTTPException(422, "Pixel metadata is thermal-only")

    if modality == "thermal" and (
        payload.track_id is not None
        or payload.center_x_px is not None
        or payload.center_y_px is not None
    ):
        if (
            payload.coordinate_frame != "thermal_pixel"
            or payload.confirmed
            or payload.azimuth_deg is not None
            or payload.elevation_deg is not None
        ):
            raise HTTPException(
                422, "Thermal motion metadata cannot assert directional confirmation"
            )
        if (
            payload.track_id is None
            or payload.center_x_px is None
            or payload.center_y_px is None
        ):
            raise HTTPException(422, "Complete track metadata required")

    observation = TimedObservation(**payload.model_dump(
        exclude={"track_id", "center_x_px", "center_y_px"}
    ))
    global _latest_thermal_metadata
    with _lock:
        _latest[modality] = observation
        if modality == "thermal":
            _latest_thermal_metadata = (
                {
                    "track_id": payload.track_id,
                    "center_x_px": payload.center_x_px,
                    "center_y_px": payload.center_y_px,
                    "coordinate_frame": payload.coordinate_frame,
                    "verified_drone": False,
                }
                if payload.track_id is not None else None
            )
    return {"accepted": True, "modality": modality, "timestamp_sec": payload.timestamp_sec}


@app.post("/api/v1/camera/frame")
async def post_frame(request: Request):
    global _latest_frame, _latest_frame_at
    content_type = request.headers.get("content-type", "").split(";")[0].lower().strip()
    if content_type != "image/jpeg":
        raise HTTPException(415, "Send image/jpeg")
    data = await request.body()
    if not 4 <= len(data) <= 10_000_000 or not (data.startswith(b"\xff\xd8") and data.endswith(b"\xff\xd9")):
        raise HTTPException(400, "Invalid JPEG")
    with _lock:
        _latest_frame = bytes(data)
        _latest_frame_at = time.time()
    return {"status": "ok", "bytes": len(data)}


@app.get("/api/v1/camera/frame")
def get_frame():
    with _lock:
        data = _latest_frame
        timestamp = _latest_frame_at
    if data is None or timestamp is None or time.time() - timestamp > 3.0:
        raise HTTPException(404, "No recent Basler RGB frame")
    return Response(data, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.get("/api/v1/dashboard/summary")
def dashboard_summary():
    return _snapshot()


@app.get("/api/v1/system/status")
def system_status():
    state = _snapshot()
    return {"status": "LIVE_LOCAL", "source": "local_live_gateway", "summary": state,
            "camera": "LIVE" if state["rgb_frame_recent"] else "OFFLINE",
            "visual": "LIVE" if state["rgb_frame_recent"] else "OFFLINE",
            "acoustic": "LIVE" if state["acoustic"]["healthy"] else "OFFLINE",
            "fusion": "LIVE" if state["acoustic"]["healthy"] or state["thermal"]["healthy"] else "OFFLINE"}


@app.get("/api/v1/system/sensors")
def sensors():
    state = _snapshot()
    return [{"name": "camera", "status": "LIVE" if state["rgb_frame_recent"] else "OFFLINE"},
            {"name": "visual", "status": "LIVE" if state["rgb_frame_recent"] else "OFFLINE"},
            {"name": "acoustic", "status": "LIVE" if state["acoustic"]["healthy"] else "OFFLINE"},
            {"name": "thermal", "status": "LIVE" if state["thermal"]["healthy"] else "OFFLINE"},
            {"name": "fusion", "status": state["operational_state"]}]


@app.get("/api/v1/alerts/active")
def active_alerts():
    return []
