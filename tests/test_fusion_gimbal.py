"""Verify gateway decisions cannot bypass gimbal authorization."""

import time

import pytest
from fastapi.testclient import TestClient

from integration.live_gateway import app
from integration.simulated_gimbal import SimulatedGimbal


def apply_gateway_decision(gimbal, summary):
    """Pass only gateway-authorized, calibrated directions."""
    if (
        not summary["ptz_command_authorized"]
        or not summary["same_target_verified"]
        or summary["search_azimuth_deg"] is None
        or summary["search_elevation_deg"] is None
    ):
        gimbal.hold()
        return False

    return gimbal.cue(
        summary["search_azimuth_deg"],
        summary["search_elevation_deg"],
        calibrated=True,
        authorized=True,
    )


def test_real_gateway_cannot_move_gimbal():
    client = TestClient(app)
    gimbal = SimulatedGimbal()

    acoustic = {
        "timestamp_sec": time.time(),
        "healthy": True,
        "detected": True,
        "confirmed": True,
        "azimuth_deg": 15.223,
        "coordinate_frame": "uma16_array_local",
    }

    response = client.post(
        "/api/v1/observations/acoustic",
        json=acoustic,
    )
    assert response.status_code == 200

    summary = client.get(
        "/api/v1/dashboard/summary"
    ).json()

    assert summary["operational_state"] == "ACOUSTIC_ONLY"

    moved = apply_gateway_decision(gimbal, summary)

    assert moved is False
    assert gimbal.state().pan_deg == 0
    assert gimbal.state().tilt_deg == 0
    assert gimbal.state().mode == "HOLD"

    print("PASS: Acoustic cue cannot bypass authorization")


def test_thermal_motion_cannot_move_gimbal():
    client = TestClient(app)
    gimbal = SimulatedGimbal()

    thermal = {
        "timestamp_sec": time.time(),
        "healthy": True,
        "detected": True,
        "confirmed": False,
        "coordinate_frame": "thermal_pixel",
        "track_id": 1,
        "center_x_px": 22.2857,
        "center_y_px": 67.5714,
    }

    response = client.post(
        "/api/v1/observations/thermal",
        json=thermal,
    )
    assert response.status_code == 200

    summary = client.get(
        "/api/v1/dashboard/summary"
    ).json()

    moved = apply_gateway_decision(gimbal, summary)

    assert moved is False
    assert gimbal.state().mode == "HOLD"

    print("PASS: Thermal motion cannot bypass authorization")


def test_explicit_synthetic_calibrated_cue():
    gimbal = SimulatedGimbal()

    # Synthetic laboratory geometry, NOT a live gateway decision.
    accepted = gimbal.cue(
        pan_deg=15.0,
        tilt_deg=8.0,
        calibrated=True,
        authorized=True,
    )

    assert accepted
    assert gimbal.state().pan_deg == pytest.approx(15.0)
    assert gimbal.state().tilt_deg == pytest.approx(8.0)
    assert gimbal.state().mode == "SIMULATED_CUE"

    print("PASS: Authorized synthetic cue changes simulated pose")


def test_out_of_range_synthetic_cue():
    gimbal = SimulatedGimbal()

    assert not gimbal.cue(
        150.0, 8.0,
        calibrated=True,
        authorized=True,
    )

    assert gimbal.state().pan_deg == 0

    print("PASS: Mechanical limits enforced")
