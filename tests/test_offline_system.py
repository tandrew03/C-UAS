"""Offline gateway integration test. No hardware required."""

import io
import time

from fastapi.testclient import TestClient
from PIL import Image

from integration import live_gateway as gateway


def test_offline_sensor_fusion_and_rgb():
    client = TestClient(gateway.app)

    # Synthetic observations expressed in the same test frame.
    now = time.time()

    acoustic = {
        "timestamp_sec": now,
        "healthy": True,
        "detected": True,
        "confirmed": True,
        "azimuth_deg": 15.0,
        "coordinate_frame": "gimbal_centered",
    }

    thermal = {
        **acoustic,
        "azimuth_deg": 17.0,
        "elevation_deg": 4.0,
    }

    assert client.post(
        "/api/v1/observations/acoustic",
        json=acoustic,
    ).status_code == 200

    assert client.post(
        "/api/v1/observations/thermal",
        json=thermal,
    ).status_code == 200

    result = client.get(
        "/api/v1/dashboard/summary"
    ).json()

    assert result["operational_state"] == "COOPERATIVE"
    assert result["search_azimuth_deg"] == 17.0
    assert result["search_elevation_deg"] == 4.0
    assert result["ptz_command_authorized"] is False
    assert result["same_target_verified"] is False

    # Simulate a Basler RGB frame.
    frame = Image.new("RGB", (640, 480), (30, 40, 55))
    buffer = io.BytesIO()
    frame.save(buffer, format="JPEG")
    jpeg = buffer.getvalue()

    response = client.post(
        "/api/v1/camera/frame",
        content=jpeg,
        headers={"Content-Type": "image/jpeg"},
    )
    assert response.status_code == 200

    assert client.get(
        "/api/v1/camera/frame"
    ).content == jpeg

    status = client.get(
        "/api/v1/system/status"
    ).json()

    assert status["camera"] == "LIVE"
    assert status["acoustic"] == "LIVE"

    print("PASS: Acoustic + thermal fusion")
    print("PASS: Fusion search direction")
    print("PASS: Synthetic RGB image delivery")
    print("PASS: No physical gimbal commands")


def test_expired_observations_return_hold():
    client = TestClient(gateway.app)

    # Allow the same in-memory gateway state to age naturally,
    # without real sensor publishers refreshing observations.
    time.sleep(0.6)

    result = client.get(
        "/api/v1/dashboard/summary"
    ).json()

    assert result["operational_state"] == "HOLD"
    assert result["cue_eligible"] is False

    print("PASS: Expired observations return HOLD")
