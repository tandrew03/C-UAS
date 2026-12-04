"""RGB publishing adapter to gateway integration tests."""

import cv2
import numpy as np
from fastapi.testclient import TestClient

from integration.live_gateway import app
from dashboard.rgb_frame_view import (
    compose_rgb_frame,
    parse_frame_headers,
)
from visual.rgb_gateway_publish import publish_rgb_result


class LocalGatewayClient:
    """requests-compatible test adapter without network access."""

    def __init__(self):
        self.client = TestClient(app)

    def post(self, path, **kwargs):
        return self.client.post(path, **kwargs)


def frame():
    return np.zeros((240, 320, 3), dtype=np.uint8)


def test_publish_detection_and_matching_raw_frame():
    transport = LocalGatewayClient()

    result = publish_rgb_result(
        transport,
        frame(),
        frame_index=125,
        class_name="drone",
        confidence=0.92,
        track_id=7,
        xyxy=(120, 90, 200, 150),
    )

    assert result["observation_published"]
    assert result["frame_published"]

    response = transport.client.get("/api/v1/camera/frame")
    assert response.status_code == 200

    metadata = parse_frame_headers(response.headers)
    assert metadata["frame_index"] == 125
    assert metadata["annotations"] == "raw"

    summary = transport.client.get(
        "/api/v1/dashboard/summary"
    ).json()

    assert summary["latest_visual_observation"]["frame_index"] == 125
    assert summary["latest_visual_observation"]["track_id"] == 7

    image = cv2.imdecode(
        np.frombuffer(response.content, dtype=np.uint8),
        cv2.IMREAD_COLOR,
    )

    rendered = compose_rgb_frame(image, metadata, summary)

    assert np.count_nonzero(image) == 0
    assert np.count_nonzero(rendered) > 0
    assert summary["ptz_command_authorized"] is False

    print("PASS: One frame, one matched observation")


def test_publish_frame_without_detection():
    transport = LocalGatewayClient()

    result = publish_rgb_result(
        transport,
        frame(),
        frame_index=126,
    )

    assert not result["observation_published"]

    response = transport.client.get("/api/v1/camera/frame")
    metadata = parse_frame_headers(response.headers)

    assert metadata["frame_index"] == 126

    image = cv2.imdecode(
        np.frombuffer(response.content, dtype=np.uint8),
        cv2.IMREAD_COLOR,
    )

    summary = transport.client.get(
        "/api/v1/dashboard/summary"
    ).json()

    rendered = compose_rgb_frame(image, metadata, summary)

    assert np.array_equal(image, rendered)

    print("PASS: No detection produces no false overlay")


def test_invalid_detection_prevents_frame_publication():
    transport = LocalGatewayClient()

    try:
        publish_rgb_result(
            transport,
            frame(),
            frame_index=127,
            class_name="drone",
            confidence=1.5,
            track_id=7,
            xyxy=(120, 90, 200, 150),
        )
    except ValueError:
        pass
    else:
        raise AssertionError("Invalid confidence was accepted")

    assert transport.client.get(
        "/api/v1/camera/frame"
    ).status_code == 404

    print("PASS: Invalid detection rejected before publication")
