"""Publish causal thermal replay observations to a gateway client.

Supports FastAPI TestClient or an HTTP requests.Session.
Recorded frames are replayed as current observations, not
as synchronized real-time sensor measurements.
"""

import time

from integration.thermal_replay import replay


def publish_thermal_replay(video, client, max_frames=None):
    if max_frames is not None and max_frames < 1:
        raise ValueError("max_frames must be positive")

    published = 0
    motion_frames = 0
    observed_track_ids = set()

    for event in replay(video):
        if max_frames is not None and published >= max_frames:
            break

        observation = dict(event["observation"])
        observation["timestamp_sec"] = time.time()

        # A warming-up tracker is not yet an active sensor.
        observation["healthy"] = bool(event["ready"])

        response = client.post(
            "/api/v1/observations/thermal",
            json=observation,
        )
        response.raise_for_status()

        summary = client.get(
            "/api/v1/dashboard/summary"
        ).json()

        assert summary["ptz_command_authorized"] is False
        assert summary["same_target_verified"] is False

        if event["motion_detected"]:
            motion_frames += 1
            observed_track_ids.update(
                track["track_id"]
                for track in event["tracks"]
            )

            metadata = summary["thermal_motion"]
            assert metadata is not None
            assert metadata["track_id"] == observation["track_id"]
            assert metadata["center_x_px"] == observation["center_x_px"]
            assert metadata["center_y_px"] == observation["center_y_px"]
            assert metadata["verified_drone"] is False

        published += 1

        yield {
            "frame_index": event["frame_index"],
            "motion_detected": event["motion_detected"],
            "track_id": observation.get("track_id"),
            "fusion_state": summary["operational_state"],
            "cue_eligible": summary["cue_eligible"],
            "published_count": published,
        }
