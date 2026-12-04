"""Prediction ingestion and track-lifetime integration."""

import time
from unittest.mock import patch

from fastapi.testclient import TestClient

import integration.live_gateway as gateway
from integration.visual_adapter import normalize_detection


def submit_track(client, track_id, timestamp):
    observation = normalize_detection(
        timestamp_sec=timestamp,
        frame_index=10,
        class_name="drone",
        confidence=0.9,
        track_id=track_id,
        xyxy=(480, 280, 800, 440),
        frame_width=1280,
        frame_height=720,
    )

    return client.post(
        "/api/v1/visual-observations",
        json=observation.as_payload(),
    )


def prediction(track_id, generated_at_sec):
    return {
        "track_id": track_id,
        "generated_at_sec": generated_at_sec,
        "model_name": "synthetic_test_fixture",
        "coordinate_frame": "basler_rgb_pixel_normalized",
        "points": [
            {
                "timestamp_sec": generated_at_sec + 0.1,
                "center_x": 0.51,
                "center_y": 0.50,
                "uncertainty_radius": None,
            },
            {
                "timestamp_sec": generated_at_sec + 0.2,
                "center_x": 0.53,
                "center_y": 0.51,
                "uncertainty_radius": None,
            },
        ],
    }


def test_prediction_for_active_track():
    client = TestClient(gateway.app)
    now = time.time()

    assert submit_track(client, 7, now).status_code == 200

    response = client.post(
        "/api/v1/trajectory-predictions",
        json=prediction(7, now + 0.01),
    )
    assert response.status_code == 200, response.text

    summary = client.get("/api/v1/dashboard/summary").json()

    assert "7" in summary["visual_track_histories"]
    assert "7" in summary["visual_trajectory_predictions"]

    future = summary["visual_trajectory_predictions"]["7"]

    assert future["model_name"] == "synthetic_test_fixture"
    assert len(future["points"]) == 2
    assert summary["ptz_command_authorized"] is False

    print("PASS: Prediction attached to active ByteTrack ID")


def test_prediction_without_track_rejected():
    client = TestClient(gateway.app)

    response = client.post(
        "/api/v1/trajectory-predictions",
        json=prediction(999, time.time()),
    )

    assert response.status_code == 422

    print("PASS: Prediction without an active track rejected")


def test_invalid_prediction_rejected():
    client = TestClient(gateway.app)
    now = time.time()

    assert submit_track(client, 7, now).status_code == 200

    payload = prediction(7, now + 0.01)
    payload["points"][0]["center_x"] = 1.5

    response = client.post(
        "/api/v1/trajectory-predictions",
        json=payload,
    )

    assert response.status_code == 422

    print("PASS: Invalid predicted coordinates rejected")


def test_prediction_disappears_when_track_stale():
    client = TestClient(gateway.app)
    now = time.time()

    assert submit_track(client, 7, now).status_code == 200

    response = client.post(
        "/api/v1/trajectory-predictions",
        json=prediction(7, now + 0.01),
    )

    assert response.status_code == 200, response.text

    with patch.object(gateway.time, "time", return_value=now + 4.0):
        summary = client.get("/api/v1/dashboard/summary").json()

    assert summary["visual_track_histories"] == {}
    assert summary["visual_trajectory_predictions"] == {}

    print("PASS: Stale track and prediction hidden")


def test_prediction_cannot_precede_latest_track_observation():
    client = TestClient(gateway.app)
    now = time.time()

    assert submit_track(client, 7, now).status_code == 200

    response = client.post(
        "/api/v1/trajectory-predictions",
        json=prediction(7, now - 0.01),
    )

    assert response.status_code == 422

    print("PASS: Outdated prediction rejected")
