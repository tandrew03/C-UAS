"""Recorded thermal motion -> existing live gateway."""

import time
from pathlib import Path

from fastapi.testclient import TestClient

from thermal.causal_motion import CausalThermalTracker
from thermal.temporal_tracker import load_frames
from integration import live_gateway


def test_recorded_thermal_to_gateway():
    video = Path(
        "data/raw/Nov19_Multimodal/"
        "20261119_135543_drone_retreating/thermal.mkv"
    )

    frames = load_frames(video)
    tracker = CausalThermalTracker()

    first_motion = None
    motion_frames = 0

    for frame in frames:
        result = tracker.update(frame)

        if result["motion_detected"]:
            motion_frames += 1
            if first_motion is None:
                first_motion = result

    assert first_motion is not None
    assert motion_frames == 163

    # The current gateway does not yet accept pixel
    # coordinates or track identifiers. Preserve the
    # original frame and do not fabricate an azimuth.
    payload = {
        "timestamp_sec": time.time(),
        "healthy": True,
        "detected": True,
        "confirmed": False,
        "azimuth_deg": None,
        "elevation_deg": None,
        "coordinate_frame": "thermal_pixel",
    }

    client = TestClient(live_gateway.app)

    response = client.post(
        "/api/v1/observations/thermal",
        json=payload,
    )

    assert response.status_code == 200, response.text

    summary = client.get(
        "/api/v1/dashboard/summary"
    ).json()

    # Motion activity is visible to the gateway, but
    # cannot become an authorized directional cue.
    assert summary["thermal"]["healthy"]
    assert summary["thermal"]["detected"]
    assert summary["operational_state"] == "HOLD"
    assert summary["cue_eligible"] is False
    assert summary["same_target_verified"] is False
    assert summary["ptz_command_authorized"] is False

    print("\n===== CHECKPOINT 23.7 =====")
    print("Video:", video.name)
    print("Motion frames:", motion_frames)
    print("First motion frame:", first_motion["frame_index"])
    print("First motion tracks:", first_motion["tracks"])
    print("Gateway thermal detected:", summary["thermal"]["detected"])
    print("Gateway state:", summary["operational_state"])
    print("Cue eligible:", summary["cue_eligible"])
    print("PTZ authorized:", summary["ptz_command_authorized"])

    print("\nPASS: Real thermal motion reached gateway")
    print("PASS: Unverified motion cannot authorize steering")
    print("NOTE: Thermal pixel coordinates not yet ingested")
    print("NOTE: No drone classification established")


if __name__ == "__main__":
    test_recorded_thermal_to_gateway()
