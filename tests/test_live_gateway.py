"""Run: python -m pytest -q tests/test_live_gateway.py"""
import time

from fastapi.testclient import TestClient
from integration import live_gateway as gateway


def test_live_pipeline_no_physical_commands():
    client = TestClient(gateway.app)
    now = time.time()
    obs = {"timestamp_sec": now, "healthy": True, "detected": True,
           "confirmed": True, "azimuth_deg": 8.0, "coordinate_frame": "gimbal_centered"}
    assert client.post("/api/v1/observations/acoustic", json=obs).status_code == 200
    obs["azimuth_deg"] = 10.0
    obs["elevation_deg"] = 2.0
    assert client.post("/api/v1/observations/thermal", json=obs).status_code == 200
    status = client.get("/api/v1/dashboard/summary").json()
    assert status["operational_state"] == "COOPERATIVE"
    assert status["ptz_command_authorized"] is False
    assert status["same_target_verified"] is False


def test_timestamp_and_frame_validation():
    client = TestClient(gateway.app)
    bad = {"timestamp_sec": time.time() - 200, "detected": True,
           "coordinate_frame": "gimbal_centered"}
    assert client.post("/api/v1/observations/acoustic", json=bad).status_code == 422
    assert client.post("/api/v1/camera/frame", content=b"notjpeg",
                       headers={"content-type": "image/jpeg"}).status_code == 400
    jpeg = b"\xff\xd8hello\xff\xd9"
    assert client.post("/api/v1/camera/frame", content=jpeg,
                       headers={"content-type": "image/jpeg"}).status_code == 200
    assert client.get("/api/v1/camera/frame").content == jpeg
