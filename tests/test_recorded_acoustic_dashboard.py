"""Recorded acoustic model -> gateway -> dashboard API."""

import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from integration.acoustic_replay import replay
from integration.live_gateway import app


RECORDING = Path(
    "data/raw/Labeled_Distances/"
    "q9s_15deg_10ft_0height.wav"
)

CHECKPOINT = Path("models/acoustic/best.pt")


def test_recorded_acoustic_dashboard_integration():
    assert RECORDING.exists(), f"Missing {RECORDING}"
    assert CHECKPOINT.exists(), f"Missing {CHECKPOINT}"

    # Real recorded audio, real CNN-Conformer inference,
    # real GCC-PHAT DOA and detection-aware tracking.
    events = list(
        replay(
            RECORDING,
            CHECKPOINT,
            start_sec=10.0,
            windows=6,
        )
    )

    assert len(events) == 6

    client = TestClient(app)

    confirmed = 0
    final_summary = None

    for event in events:
        observation = dict(event["observation"])

        # Recording time and gateway arrival time have
        # different origins. Preserve recording_time_sec
        # in the event; stamp API ingestion time separately.
        observation["timestamp_sec"] = time.time()

        response = client.post(
            "/api/v1/observations/acoustic",
            json=observation,
        )

        assert response.status_code == 200, response.text

        summary = client.get(
            "/api/v1/dashboard/summary"
        ).json()

        acoustic = summary["acoustic"]

        assert acoustic["healthy"] is True
        assert acoustic["coordinate_frame"] == (
            "uma16_array_local"
        )

        if observation["confirmed"]:
            confirmed += 1

            assert acoustic["confirmed"] is True
            assert acoustic["azimuth_deg"] == pytest.approx(
                observation["azimuth_deg"]
            )

            assert summary["operational_state"] == (
                "ACOUSTIC_ONLY"
            )

        else:
            assert acoustic["confirmed"] is False
            assert acoustic["azimuth_deg"] is None

        assert summary["same_target_verified"] is False
        assert summary["ptz_command_authorized"] is False

        final_summary = summary

    assert confirmed == 4

    acoustic = final_summary["acoustic"]

    print("\n===== CHECKPOINT 31.2 RESULTS =====")
    print(f"Recorded windows: {len(events)}")
    print(f"Confirmed windows: {confirmed}")
    print(
        "Final acoustic bearing: "
        f'{acoustic["azimuth_deg"]:.3f} degrees '
        "(UMA-16 array-local)"
    )
    print(
        "Fusion state: "
        f'{final_summary["operational_state"]}'
    )
    print(
        "PTZ authorized: "
        f'{final_summary["ptz_command_authorized"]}'
    )

    print("PASS: Real acoustic model output reached dashboard API")
    print("PASS: Array-local bearing retained")
    print("PASS: No unauthorized gimbal command")
