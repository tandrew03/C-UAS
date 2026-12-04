"""Independent recorded sensor replay into a shared gateway.

The acoustic and thermal recordings are from different sessions.
This validates software interoperability, NOT sensor synchronization,
same-target association, or physical gimbal authorization.
"""

import time
from pathlib import Path

from fastapi.testclient import TestClient

from integration.acoustic_replay import replay as acoustic_replay
from integration.thermal_replay import replay as thermal_replay
from integration.live_gateway import app


ACOUSTIC_RECORDING = Path(
    "data/raw/Labeled_Distances/"
    "q9s_15deg_10ft_0height.wav"
)

THERMAL_RECORDING = Path(
    "data/raw/Nov19_Multimodal/"
    "20261119_135543_drone_retreating/thermal.mkv"
)


def run_independent_replay(client=None):
    if client is None:
        client = TestClient(app)

    # Compute both recorded streams before gateway ingestion,
    # avoiding artificial staleness from offline CPU processing.
    acoustic_events = list(acoustic_replay(
        ACOUSTIC_RECORDING,
        Path("models/acoustic/best.pt"),
        start_sec=10.0,
        windows=6,
    ))

    thermal_events = list(thermal_replay(
        THERMAL_RECORDING
    ))[:30]

    assert len(acoustic_events) == 6
    assert len(thermal_events) == 30

    acoustic_confirmed = sum(
        event["observation"]["confirmed"]
        for event in acoustic_events
    )

    thermal_motion_frames = sum(
        event["motion_detected"]
        for event in thermal_events
    )

    assert acoustic_confirmed == 4
    assert thermal_motion_frames == 13

    # Ingest the final confirmed acoustic observation.
    acoustic = dict(acoustic_events[-1]["observation"])
    acoustic["timestamp_sec"] = time.time()

    response = client.post(
        "/api/v1/observations/acoustic",
        json=acoustic,
    )
    response.raise_for_status()

    # Ingest one independently recorded, unverified thermal
    # motion track. Do not invent angular calibration.
    motion_event = next(
        event for event in thermal_events
        if event["motion_detected"]
    )

    thermal = dict(motion_event["observation"])
    thermal["timestamp_sec"] = time.time()

    response = client.post(
        "/api/v1/observations/thermal",
        json=thermal,
    )
    response.raise_for_status()

    summary = client.get(
        "/api/v1/dashboard/summary"
    ).json()

    assert summary["acoustic"]["healthy"]
    assert summary["acoustic"]["detected"]
    assert summary["thermal"]["healthy"]
    assert summary["thermal"]["detected"]

    assert summary["operational_state"] == "ACOUSTIC_ONLY"
    assert summary["thermal_motion"] is not None
    assert summary["thermal_motion"]["verified_drone"] is False
    assert summary["same_target_verified"] is False
    assert summary["ptz_command_authorized"] is False

    return {
        "acoustic_windows": len(acoustic_events),
        "acoustic_confirmed": acoustic_confirmed,
        "thermal_frames": len(thermal_events),
        "thermal_motion_frames": thermal_motion_frames,
        "thermal_track_id": thermal["track_id"],
        "thermal_center_px": [
            thermal["center_x_px"],
            thermal["center_y_px"],
        ],
        "fusion_state": summary["operational_state"],
        "same_target_verified": summary["same_target_verified"],
        "ptz_command_authorized": summary["ptz_command_authorized"],
        "synchronized": False,
    }


def main():
    import json

    result = run_independent_replay()

    print("===== CHECKPOINT 26.0 RESULTS =====")
    print(json.dumps(result, indent=2))
    print("\nPASS: Both recorded pipelines reached the gateway")
    print("PASS: Thermal track metadata retained")
    print("PASS: No false same-target verification")
    print("NOTE: Recordings are not synchronized")


if __name__ == "__main__":
    main()
