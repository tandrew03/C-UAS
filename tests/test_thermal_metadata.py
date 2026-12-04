import time

from fastapi.testclient import TestClient
from integration import live_gateway


def test_thermal_motion_metadata():
    client = TestClient(live_gateway.app)

    payload = {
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
        json=payload,
    )
    assert response.status_code == 200, response.text

    summary = client.get(
        "/api/v1/dashboard/summary"
    ).json()

    motion = summary["thermal_motion"]

    assert motion["track_id"] == 1
    assert abs(motion["center_x_px"] - 22.2857) < 0.001
    assert abs(motion["center_y_px"] - 67.5714) < 0.001
    assert motion["coordinate_frame"] == "thermal_pixel"
    assert motion["verified_drone"] is False

    assert summary["ptz_command_authorized"] is False
    assert summary["same_target_verified"] is False
    assert summary["cue_eligible"] is False

    # A motion track cannot claim a verified direction.
    unsafe = {**payload, "confirmed": True}
    rejected = client.post(
        "/api/v1/observations/thermal",
        json=unsafe,
    )
    assert rejected.status_code == 422

    print("PASS: Track ID and pixel coordinates preserved")
    print("PASS: Unverified motion cannot authorize steering")


if __name__ == "__main__":
    test_thermal_motion_metadata()
