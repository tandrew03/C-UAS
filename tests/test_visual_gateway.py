"""RGB visual observations -> local gateway."""

import time

from fastapi.testclient import TestClient

from integration.live_gateway import app
from integration.visual_adapter import normalize_detection


def test_rgb_observation():
    client = TestClient(app)

    detection = normalize_detection(
        timestamp_sec=time.time(),
        frame_index=15,
        class_name="drone",
        confidence=0.92,
        track_id=7,
        xyxy=(480, 280, 800, 440),
        frame_width=1280,
        frame_height=720,
    )

    payload = detection.as_payload()

    response = client.post(
        "/api/v1/visual-observations",
        json=payload,
    )

    assert response.status_code == 200, response.text

    visual = client.get(
        "/api/v1/dashboard/summary"
    ).json()["latest_visual_observation"]

    assert visual is not None
    assert visual["class_name"] == "drone"
    assert visual["track_id"] == 7
    assert visual["confidence"] == 0.92
    assert visual["center_x"] == 0.5
    assert visual["center_y"] == 0.5

    print("PASS: RGB detection available to dashboard")


def test_invalid_rgb_observation_rejected():
    client = TestClient(app)

    detection = normalize_detection(
        timestamp_sec=time.time(),
        frame_index=1,
        class_name="drone",
        confidence=0.8,
        track_id=2,
        xyxy=(100, 100, 200, 200),
        frame_width=640,
        frame_height=480,
    )

    payload = detection.as_payload()
    payload["bbox_x"] = 0.95

    response = client.post(
        "/api/v1/visual-observations",
        json=payload,
    )

    assert response.status_code == 422
    print("PASS: Invalid bounding box rejected")


def test_stale_rgb_observation_rejected():
    client = TestClient(app)

    detection = normalize_detection(
        timestamp_sec=time.time() - 60,
        frame_index=1,
        class_name="drone",
        confidence=0.8,
        track_id=2,
        xyxy=(100, 100, 200, 200),
        frame_width=640,
        frame_height=480,
    )

    response = client.post(
        "/api/v1/visual-observations",
        json=detection.as_payload(),
    )

    assert response.status_code == 422
    print("PASS: Stale visual observation rejected")
