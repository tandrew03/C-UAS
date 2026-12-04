"""Gateway integration for multiple RGB track histories."""

import time

from fastapi.testclient import TestClient

from integration.live_gateway import app
from integration.visual_adapter import normalize_detection


def submit(client, track_id, timestamp, center_x):
    width, height = 1280, 720
    x = center_x * width

    detection = normalize_detection(
        timestamp_sec=timestamp,
        frame_index=10,
        class_name="drone",
        confidence=0.9,
        track_id=track_id,
        xyxy=(x - 20, 300, x + 20, 340),
        frame_width=width,
        frame_height=height,
    )

    return client.post(
        "/api/v1/visual-observations",
        json=detection.as_payload(),
    )


def test_multiple_rgb_tracks():
    client = TestClient(app)
    now = time.time() - 0.1

    assert submit(client, 7, now, 0.40).status_code == 200
    assert submit(client, 7, now + 0.01, 0.45).status_code == 200
    assert submit(client, 7, now + 0.02, 0.50).status_code == 200
    assert submit(client, 8, now + 0.03, 0.75).status_code == 200

    summary = client.get(
        "/api/v1/dashboard/summary"
    ).json()

    tracks = summary["visual_track_histories"]

    assert len(tracks["7"]) == 3
    assert len(tracks["8"]) == 1
    assert tracks["7"][-1]["center_x"] == 0.5
    assert tracks["8"][0]["center_x"] == 0.75

    assert summary["ptz_command_authorized"] is False

    print("PASS: Multiple ByteTrack histories remain separate")


def test_out_of_order_rgb_rejected():
    client = TestClient(app)
    now = time.time()

    assert submit(client, 7, now, 0.4).status_code == 200

    response = submit(client, 7, now - 0.01, 0.5)

    assert response.status_code == 422

    tracks = client.get(
        "/api/v1/dashboard/summary"
    ).json()["visual_track_histories"]

    assert len(tracks["7"]) == 1

    print("PASS: Out-of-order tracking observation rejected")


def test_detection_without_track_id():
    client = TestClient(app)
    now = time.time()

    assert submit(client, None, now, 0.5).status_code == 200

    summary = client.get(
        "/api/v1/dashboard/summary"
    ).json()

    assert summary["latest_visual_observation"] is not None
    assert summary["visual_track_histories"] == {}

    print("PASS: Untracked detection accepted without history")
