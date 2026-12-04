"""Verify reusable acoustic replay publishes to the gateway."""

import time
from pathlib import Path

from fastapi.testclient import TestClient

from integration.acoustic_replay import replay
from integration.live_gateway import app


def test_acoustic_replay_gateway():
    client = TestClient(app)

    events = replay(
        Path(
            "data/raw/Labeled_Distances/"
            "q9s_15deg_10ft_0height.wav"
        ),
        Path("models/acoustic/best.pt"),
        start_sec=10.0,
        windows=6,
    )

    states = []
    confirmed = 0

    print("\n===== CHECKPOINT 25.1 =====")

    for index, event in enumerate(events):
        observation = event["observation"].copy()

        # Replay timestamps are recording-relative;
        # gateway ingestion uses current wall-clock time.
        observation["timestamp_sec"] = time.time()

        response = client.post(
            "/api/v1/observations/acoustic",
            json=observation,
        )

        assert response.status_code == 200, response.text

        summary = client.get(
            "/api/v1/dashboard/summary"
        ).json()

        states.append(summary["operational_state"])
        confirmed += int(observation["confirmed"])

        print(
            f"Window {index + 1} | "
            f"tracker={event['track_state']:10s} | "
            f"fusion={summary['operational_state']:15s} | "
            f"confirmed={observation['confirmed']}"
        )

        assert summary["ptz_command_authorized"] is False
        assert summary["same_target_verified"] is False

    assert confirmed == 4
    assert states[-1] == "ACOUSTIC_ONLY"

    final = client.get(
        "/api/v1/dashboard/summary"
    ).json()

    assert final["acoustic"]["healthy"]
    assert final["acoustic"]["detected"]

    print("\nConfirmed windows:", confirmed, "/ 6")
    print("Final fusion state:", states[-1])
    print("PASS: Reusable acoustic producer connected to gateway")
    print("PASS: Confirmed tracking produces acoustic-only cue")
    print("PASS: Physical gimbal commands remain disabled")


if __name__ == "__main__":
    test_acoustic_replay_gateway()
