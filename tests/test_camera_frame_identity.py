"""Camera frame identity regression tests."""

import cv2
import numpy as np
from fastapi.testclient import TestClient

from integration.live_gateway import app


def jpeg():
    image = np.zeros((120, 160, 3), dtype=np.uint8)
    ok, encoded = cv2.imencode(".jpg", image)
    assert ok
    return encoded.tobytes()


def test_camera_frame_index_round_trip():
    client = TestClient(app)
    data = jpeg()

    response = client.post(
        "/api/v1/camera/frame",
        content=data,
        headers={
            "Content-Type": "image/jpeg",
            "X-Frame-Index": "125",
        },
    )

    assert response.status_code == 200, response.text

    frame = client.get("/api/v1/camera/frame")

    assert frame.status_code == 200
    assert frame.content == data
    assert frame.headers["x-frame-index"] == "125"

    print("PASS: Frame identity preserved")


def test_legacy_camera_upload_still_works():
    client = TestClient(app)

    response = client.post(
        "/api/v1/camera/frame",
        content=jpeg(),
        headers={"Content-Type": "image/jpeg"},
    )

    assert response.status_code == 200

    frame = client.get("/api/v1/camera/frame")

    assert frame.status_code == 200
    assert "x-frame-index" not in frame.headers

    print("PASS: Existing JPEG producers remain compatible")


def test_invalid_frame_index_rejected():
    client = TestClient(app)

    for invalid in ("-1", "invalid", "1.5"):
        response = client.post(
            "/api/v1/camera/frame",
            content=jpeg(),
            headers={
                "Content-Type": "image/jpeg",
                "X-Frame-Index": invalid,
            },
        )

        assert response.status_code == 422

    print("PASS: Invalid frame identifiers rejected")


def test_new_upload_replaces_previous_frame_identity():
    client = TestClient(app)

    for index in (20, 21):
        response = client.post(
            "/api/v1/camera/frame",
            content=jpeg(),
            headers={
                "Content-Type": "image/jpeg",
                "X-Frame-Index": str(index),
            },
        )
        assert response.status_code == 200

    frame = client.get("/api/v1/camera/frame")

    assert frame.headers["x-frame-index"] == "21"

    print("PASS: Latest frame identity replaces previous identity")
