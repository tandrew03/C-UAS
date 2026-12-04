"""Camera annotation metadata transport and compatibility."""

import cv2
import numpy as np
from fastapi.testclient import TestClient

from integration.live_gateway import app


def jpeg():
    image = np.zeros((120, 160, 3), dtype=np.uint8)
    ok, encoded = cv2.imencode(".jpg", image)
    assert ok
    return encoded.tobytes()


def upload(client, annotations=None, index=125):
    headers = {
        "Content-Type": "image/jpeg",
        "X-Frame-Index": str(index),
    }
    if annotations is not None:
        headers["X-Frame-Annotations"] = annotations

    return client.post(
        "/api/v1/camera/frame",
        content=jpeg(),
        headers=headers,
    )


def test_raw_frame_metadata():
    client = TestClient(app)

    assert upload(client, "raw").status_code == 200

    response = client.get("/api/v1/camera/frame")

    assert response.status_code == 200
    assert response.headers["x-frame-index"] == "125"
    assert response.headers["x-frame-annotations"] == "raw"

    print("PASS: Raw frame metadata preserved")


def test_annotated_frame_metadata():
    client = TestClient(app)

    assert upload(client, "annotated").status_code == 200

    response = client.get("/api/v1/camera/frame")

    assert response.status_code == 200
    assert response.headers["x-frame-annotations"] == "annotated"

    print("PASS: Annotated frame metadata preserved")


def test_legacy_upload_defaults_to_unknown():
    client = TestClient(app)

    assert upload(client).status_code == 200

    response = client.get("/api/v1/camera/frame")

    assert response.status_code == 200
    assert response.headers["x-frame-annotations"] == "unknown"

    print("PASS: Legacy upload safely defaults to unknown")


def test_invalid_annotation_state_rejected():
    client = TestClient(app)

    for invalid in ("detected", "processed", "maybe"):
        response = upload(client, invalid)
        assert response.status_code == 422

    print("PASS: Invalid annotation metadata rejected")


def test_new_upload_replaces_previous_annotation_state():
    client = TestClient(app)

    assert upload(client, "annotated", 125).status_code == 200
    assert upload(client, "raw", 126).status_code == 200

    response = client.get("/api/v1/camera/frame")

    assert response.headers["x-frame-index"] == "126"
    assert response.headers["x-frame-annotations"] == "raw"

    print("PASS: Annotation state updates with each JPEG")
