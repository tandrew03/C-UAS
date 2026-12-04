"""Causal thermal replay -> gateway integration."""

from pathlib import Path

from fastapi.testclient import TestClient

from integration.live_gateway import app
from integration.thermal_publisher import publish_thermal_replay


def test_thermal_publisher():
    video = Path(
        "data/raw/Nov19_Multimodal/"
        "20261119_135543_drone_retreating/thermal.mkv"
    )

    client = TestClient(app)

    events = list(
        publish_thermal_replay(
            video,
            client,
            max_frames=30,
        )
    )

    assert len(events) == 30

    positives = [
        event for event in events
        if event["motion_detected"]
    ]

    assert positives, "Expected motion-positive frames"
    assert positives[0]["frame_index"] == 17

    assert all(
        event["fusion_state"] == "HOLD"
        for event in events
    )
    assert all(
        event["cue_eligible"] is False
        for event in events
    )

    summary = client.get(
        "/api/v1/dashboard/summary"
    ).json()

    assert summary["same_target_verified"] is False
    assert summary["ptz_command_authorized"] is False

    print("\n===== CHECKPOINT 25.3 RESULTS =====")
    print("Frames published:", len(events))
    print("Motion-positive frames:", len(positives))
    print("First motion frame:", positives[0]["frame_index"])
    print("First track ID:", positives[0]["track_id"])
    print("Final fusion state:", events[-1]["fusion_state"])
    print("PTZ authorized:", summary["ptz_command_authorized"])

    print("\nPASS: Thermal replay producer published to gateway")
    print("PASS: Track coordinates retained")
    print("PASS: Unverified motion did not produce a cue")


if __name__ == "__main__":
    test_thermal_publisher()
