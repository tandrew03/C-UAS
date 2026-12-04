"""End-to-end gateway to dashboard RGB rendering tests.

Synthetic frames and detections only; no camera or ML inference.
"""

import time

import cv2
import numpy as np
from fastapi.testclient import TestClient

from dashboard.rgb_frame_view import (
    compose_rgb_frame,
    parse_frame_headers,
)
from integration.live_gateway import app
from integration.visual_adapter import normalize_detection


def make_jpeg():
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    success, data = cv2.imencode(".jpg", frame)
    assert success
    return data.tobytes()


def upload_frame(client, index, annotations):
    response = client.post(
        "/api/v1/camera/frame",
        content=make_jpeg(),
        headers={
            "Content-Type": "image/jpeg",
            "X-Frame-Index": str(index),
            "X-Frame-Annotations": annotations,
        },
    )
    assert response.status_code == 200, response.text


def submit_detection(client, index):
    detection = normalize_detection(
        timestamp_sec=time.time(),
        frame_index=index,
        class_name="drone",
        confidence=0.92,
        track_id=7,
        xyxy=(120, 90, 200, 150),
        frame_width=320,
        frame_height=240,
    )

    response = client.post(
        "/api/v1/visual-observations",
        json=detection.as_payload(),
    )
    assert response.status_code == 200, response.text


def render_from_gateway(client):
    frame_response = client.get("/api/v1/camera/frame")
    assert frame_response.status_code == 200

    encoded = np.frombuffer(
        frame_response.content, dtype=np.uint8
    )
    frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    assert frame is not None

    metadata = parse_frame_headers(
        frame_response.headers
    )

    summary_response = client.get(
        "/api/v1/dashboard/summary"
    )
    assert summary_response.status_code == 200

    summary = summary_response.json()

    rendered = compose_rgb_frame(
        frame, metadata, summary
    )

    return frame, rendered, metadata, summary


def test_matching_frame_end_to_end():
    client = TestClient(app)

    upload_frame(client, 125, "raw")
    submit_detection(client, 125)

    original, rendered, metadata, summary = (
        render_from_gateway(client)
    )

    assert metadata["frame_index"] == 125
    assert metadata["annotations"] == "raw"
    assert summary["latest_visual_observation"][
        "track_id"
    ] == 7
    assert "7" in summary["visual_track_histories"]

    assert np.count_nonzero(rendered) > 0
    assert np.count_nonzero(original) == 0
    assert summary["ptz_command_authorized"] is False

    print("PASS: Matching RGB detection rendered")


def test_mismatched_frame_end_to_end():
    client = TestClient(app)

    upload_frame(client, 126, "raw")
    submit_detection(client, 125)

    original, rendered, metadata, summary = (
        render_from_gateway(client)
    )

    assert metadata["frame_index"] == 126
    assert summary["latest_visual_observation"][
        "frame_index"
    ] == 125
    assert np.array_equal(original, rendered)

    print("PASS: Mismatched detection not rendered")


def test_annotated_frame_not_duplicated():
    client = TestClient(app)

    upload_frame(client, 125, "annotated")
    submit_detection(client, 125)

    original, rendered, metadata, summary = (
        render_from_gateway(client)
    )

    assert metadata["annotations"] == "annotated"
    assert np.array_equal(original, rendered)

    print("PASS: Annotated JPEG left unchanged")


def test_legacy_frame_not_overlaid():
    client = TestClient(app)

    response = client.post(
        "/api/v1/camera/frame",
        content=make_jpeg(),
        headers={"Content-Type": "image/jpeg"},
    )
    assert response.status_code == 200

    submit_detection(client, 125)

    original, rendered, metadata, summary = (
        render_from_gateway(client)
    )

    assert metadata["frame_index"] is None
    assert metadata["annotations"] == "unknown"
    assert np.array_equal(original, rendered)

    print("PASS: Legacy JPEG safely handled")
