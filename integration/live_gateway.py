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
from integration.visual_track_history import VisualTrackHistory
from integration.trajectory_contract import (
    PredictedPoint, TrajectoryPrediction,
)

app = FastAPI(title="C-UAS Local Live Gateway", version="0.1")
_lock = threading.RLock()
_latest: dict[str, TimedObservation | None] = {"acoustic": None, "thermal": None}
_visual_history = VisualTrackHistory(max_points=30, stale_after_sec=3.0)
_latest_predictions: dict[int, dict] = {}
_latest_visual: dict | None = None
_latest_thermal_metadata: dict | None = None
_latest_frame: bytes | None = None
_latest_frame_at: float | None = None
_latest_frame_index: int | None = None
_latest_frame_annotations: str = "unknown"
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
    probability: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    track_id: int | None = Field(default=None, ge=1)
    center_x_px: float | None = Field(default=None, ge=0, lt=160)
    center_y_px: float | None = Field(default=None, ge=0, lt=120)


_latest_acoustic_probability = None


def _fresh(obs: TimedObservation | None, now: float) -> bool:
    return bool(obs is not None and obs.healthy and 0 <= now - obs.timestamp_sec <= _MAX_AGE)


def _snapshot() -> dict:
    now = time.time()
    with _lock:
        a = _latest["acoustic"]
        acoustic_probability = _latest_acoustic_probability
        t = _latest["thermal"]
        frame_time = _latest_frame_at
        thermal_metadata = _latest_thermal_metadata
        visual = _latest_visual
        active_visual_tracks = _visual_history.active_tracks(now)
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
        "acoustic": {
            "probability": (
                acoustic_probability if _fresh(a, now) else None
            ),
            "healthy": _fresh(a, now),
            "detected": bool(
                _fresh(a, now) and a.detected
            ) if a else False,
            "confirmed": bool(
                _fresh(a, now) and a.confirmed
            ) if a else False,
            "azimuth_deg": (
                a.azimuth_deg
                if _fresh(a, now) else None
            ),
            "coordinate_frame": (
                a.coordinate_frame
                if _fresh(a, now) else None
            ),
        },
        "thermal": {"healthy": _fresh(t, now), "detected": bool(_fresh(t, now) and t.detected) if t else False},
        "visual_trajectory_predictions": {
            str(track_id): prediction
            for track_id, prediction in _latest_predictions.items()
            if track_id in active_visual_tracks
            and 0 <= now - prediction["generated_at_sec"] <= 3.0
        },
        "visual_track_histories": {
            str(track_id): [
                {
                    "timestamp_sec": point.timestamp_sec,
                    "center_x": point.center_x,
                    "center_y": point.center_y,
                    "confidence": point.confidence,
                }
                for point in points
            ]
            for track_id, points in active_visual_tracks.items()
        },
        "latest_visual_observation": (
            visual if visual is not None
            and 0 <= now - visual["timestamp_sec"] <= 3.0
            else None
        ),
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
        exclude={"track_id", "center_x_px", "center_y_px", "probability"}
    ))
    global _latest_thermal_metadata
    global _latest_acoustic_probability
    with _lock:
        _latest[modality] = observation
        if modality == "acoustic":
            _latest_acoustic_probability = payload.probability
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
    global _latest_frame, _latest_frame_at, _latest_frame_index
    global _latest_frame_annotations
    content_type = request.headers.get("content-type", "").split(";")[0].lower().strip()
    if content_type != "image/jpeg":
        raise HTTPException(415, "Send image/jpeg")
    frame_index_header = request.headers.get('x-frame-index')
    frame_index = None
    if frame_index_header is not None:
        if not frame_index_header.isdecimal():
            raise HTTPException(422, 'Invalid frame index')
        frame_index = int(frame_index_header)
    annotations = request.headers.get(
        'x-frame-annotations', 'unknown'
    ).strip().lower()
    if annotations not in ('raw', 'annotated', 'unknown'):
        raise HTTPException(422, 'Invalid annotation state')
    data = await request.body()
    if not 4 <= len(data) <= 10_000_000 or not (data.startswith(b"\xff\xd8") and data.endswith(b"\xff\xd9")):
        raise HTTPException(400, "Invalid JPEG")
    with _lock:
        _latest_frame = bytes(data)
        _latest_frame_at = time.time()
        _latest_frame_index = frame_index
        _latest_frame_annotations = annotations
    return {"status": "ok", "bytes": len(data)}


@app.get("/api/v1/camera/frame")
def get_frame():
    with _lock:
        data = _latest_frame
        timestamp = _latest_frame_at
        frame_index = _latest_frame_index
        annotations = _latest_frame_annotations
    if data is None or timestamp is None or time.time() - timestamp > 3.0:
        raise HTTPException(404, "No recent Basler RGB frame")
    headers = {
        "Cache-Control": "no-store",
        "X-Frame-Annotations": annotations,
    }
    if frame_index is not None:
        headers["X-Frame-Index"] = str(frame_index)
    return Response(data, media_type="image/jpeg", headers=headers)


@app.get("/api/v1/dashboard/summary")
def dashboard_summary():
    return _snapshot()


@app.get("/api/v1/system/status")
def system_status():
    state = _snapshot()
    return {"status": "LIVE_LOCAL", "source": "local_live_gateway", "summary": state,
            "camera": "LIVE" if state["rgb_frame_recent"] else "OFFLINE",
            "visual": "LIVE" if state["latest_visual_observation"] is not None else "OFFLINE",
            "acoustic": "LIVE" if state["acoustic"]["healthy"] else "OFFLINE",
            "fusion": "LIVE" if state["acoustic"]["healthy"] or state["thermal"]["healthy"] else "OFFLINE"}


@app.get("/api/v1/system/sensors")
def sensors():
    state = _snapshot()
    return [{"name": "camera", "status": "LIVE" if state["rgb_frame_recent"] else "OFFLINE"},
            {"name": "visual", "status": "LIVE" if state["latest_visual_observation"] is not None else "OFFLINE"},
            {"name": "acoustic", "status": "LIVE" if state["acoustic"]["healthy"] else "OFFLINE"},
            {"name": "thermal", "status": "LIVE" if state["thermal"]["healthy"] else "OFFLINE"},
            {"name": "fusion", "status": state["operational_state"]}]


@app.get("/api/v1/alerts/active")
def active_alerts():
    return []


class VisualPayload(BaseModel):
    timestamp_sec: float = Field(ge=0, allow_inf_nan=False)
    frame_index: int = Field(ge=0)
    class_name: str = Field(min_length=1)
    confidence: float = Field(ge=0, le=1, allow_inf_nan=False)
    track_id: int | None = Field(default=None, ge=0)
    bbox_x: float = Field(ge=0, le=1, allow_inf_nan=False)
    bbox_y: float = Field(ge=0, le=1, allow_inf_nan=False)
    bbox_width: float = Field(gt=0, le=1, allow_inf_nan=False)
    bbox_height: float = Field(gt=0, le=1, allow_inf_nan=False)
    center_x: float = Field(ge=0, le=1, allow_inf_nan=False)
    center_y: float = Field(ge=0, le=1, allow_inf_nan=False)
    frame_width: int = Field(gt=0)
    frame_height: int = Field(gt=0)
    coordinate_frame: Literal["basler_rgb_pixel_normalized"]


@app.post("/api/v1/visual-observations")
def post_visual_observation(payload: VisualPayload):
    global _latest_visual

    now = time.time()
    if abs(payload.timestamp_sec - now) > 5.0:
        raise HTTPException(422, "Visual timestamp outside sync window")

    if (
        payload.bbox_x + payload.bbox_width > 1.000001
        or payload.bbox_y + payload.bbox_height > 1.000001
    ):
        raise HTTPException(422, "Bounding box outside image")

    expected_x = payload.bbox_x + payload.bbox_width / 2
    expected_y = payload.bbox_y + payload.bbox_height / 2

    if (
        abs(payload.center_x - expected_x) > 1e-5
        or abs(payload.center_y - expected_y) > 1e-5
    ):
        raise HTTPException(422, "Bounding box center mismatch")

    with _lock:
        if payload.track_id is not None:
            try:
                _visual_history.update(
                    payload.track_id,
                    payload.timestamp_sec,
                    payload.center_x,
                    payload.center_y,
                    payload.confidence,
                )
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
        _latest_visual = payload.model_dump()

    return {"accepted": True, "track_id": payload.track_id}



class PredictedPointPayload(BaseModel):
    timestamp_sec: float = Field(ge=0, allow_inf_nan=False)
    center_x: float = Field(ge=0, le=1, allow_inf_nan=False)
    center_y: float = Field(ge=0, le=1, allow_inf_nan=False)
    uncertainty_radius: float | None = Field(
        default=None, ge=0, allow_inf_nan=False
    )


class TrajectoryPayload(BaseModel):
    track_id: int = Field(ge=0)
    generated_at_sec: float = Field(ge=0, allow_inf_nan=False)
    model_name: str = Field(min_length=1)
    points: list[PredictedPointPayload] = Field(min_length=1)
    coordinate_frame: Literal["basler_rgb_pixel_normalized"]


@app.post("/api/v1/trajectory-predictions")
def post_trajectory_prediction(payload: TrajectoryPayload):
    now = time.time()

    if abs(payload.generated_at_sec - now) > 5.0:
        raise HTTPException(422, "Prediction timestamp outside sync window")

    try:
        prediction = TrajectoryPrediction(
            track_id=payload.track_id,
            generated_at_sec=payload.generated_at_sec,
            model_name=payload.model_name,
            points=tuple(
                PredictedPoint(
                    timestamp_sec=point.timestamp_sec,
                    center_x=point.center_x,
                    center_y=point.center_y,
                    uncertainty_radius=point.uncertainty_radius,
                )
                for point in payload.points
            ),
            coordinate_frame=payload.coordinate_frame,
        )
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc

    with _lock:
        active = _visual_history.active_tracks(now)

        if prediction.track_id not in active:
            raise HTTPException(422, "Prediction requires an active RGB track")

        latest_observation_time = active[prediction.track_id][-1].timestamp_sec

        if prediction.generated_at_sec < latest_observation_time:
            raise HTTPException(
                422, "Prediction predates the latest track observation"
            )

        existing = _latest_predictions.get(prediction.track_id)

        if (
            existing is not None
            and prediction.generated_at_sec <= existing["generated_at_sec"]
        ):
            raise HTTPException(422, "Prediction timestamp must increase")

        _latest_predictions[prediction.track_id] = prediction.as_payload()

    return {"accepted": True, "track_id": prediction.track_id}

_diagnostic_data = {}

@app.post("/api/v1/diagnostics/{sensor}")
def post_diagnostics(sensor: str, payload: dict):
    _diagnostic_data[sensor] = {
        **payload,
        "received_at": time.time()
    }
    return {"accepted": True}

@app.get("/api/v1/diagnostics")
def get_diagnostics():
    return {
        sensor: data
        for sensor, data in _diagnostic_data.items()
        if time.time() - data["received_at"] < 5
    }
