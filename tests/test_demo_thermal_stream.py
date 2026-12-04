"""Recorded thermal gateway tests."""

from fastapi.testclient import TestClient

from integration.live_gateway import app
from integration.thermal_replay import replay
from integration.demo_thermal_stream import (
    DEFAULT_VIDEO,
    publish_event,
)


def test_recorded_thermal_gateway():
    assert DEFAULT_VIDEO.is_file()

    client = TestClient(app)
    events = replay(DEFAULT_VIDEO)

    published = 0
    motion_frames = 0

    for event in events:
        if published >= 30:
            break

        observation = publish_event(client, event)
        published += 1

        if event["motion_detected"]:
            motion_frames += 1

        summary = client.get(
            "/api/v1/dashboard/summary"
        ).json()

        assert summary["thermal"]["healthy"] == bool(
            event["ready"]
        )
        assert summary["thermal"]["detected"] == bool(
            event["ready"] and event["motion_detected"]
        )
        assert summary["same_target_verified"] is False
        assert summary["ptz_command_authorized"] is False

        if event["ready"] and event["motion_detected"]:
            metadata = summary["thermal_motion"]
            assert metadata is not None
            assert metadata["verified_drone"] is False
            assert metadata["track_id"] == observation["track_id"]

    assert published == 30
    assert motion_frames > 0

    print(
        f"\nRecorded frames: {published}, "
        f"motion frames: {motion_frames}"
    )
    print("PASS: Thermal motion reached dashboard API")
