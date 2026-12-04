"""Webcam publishing tests without camera hardware."""

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from integration.live_gateway import app
from dashboard.rgb_frame_view import parse_frame_headers
from visual.webcam_preview import (
    encode_frame,
    publish_frame,
)


class LocalClient:
    def __init__(self):
        self.client = TestClient(app)

    def post(self, path, **kwargs):
        if "content" in kwargs:
            kwargs["content"] = kwargs["content"]

        return self.client.post(path, **kwargs)


def test_webcam_frame_upload():
    transport = LocalClient()
    image = np.full(
        (240, 320, 3), 128, dtype=np.uint8
    )

    assert publish_frame(
        transport, image, 42
    ) == 42

    response = transport.client.get(
        "/api/v1/camera/frame"
    )

    assert response.status_code == 200

    metadata = parse_frame_headers(
        response.headers
    )

    assert metadata == {
        "frame_index": 42,
        "annotations": "raw",
    }

    decoded = cv2.imdecode(
        np.frombuffer(
            response.content, dtype=np.uint8
        ),
        cv2.IMREAD_COLOR,
    )

    assert decoded.shape == image.shape


def test_webcam_does_not_create_detection():
    transport = LocalClient()

    publish_frame(
        transport,
        np.zeros(
            (120, 160, 3), dtype=np.uint8
        ),
        1,
    )

    summary = transport.client.get(
        "/api/v1/dashboard/summary"
    ).json()

    assert summary["latest_visual_observation"] is None
    assert summary["visual_track_histories"] == {}
    assert summary["ptz_command_authorized"] is False


def test_empty_frame_rejected():
    with pytest.raises(ValueError):
        encode_frame(
            np.zeros(
                (0, 0, 3), dtype=np.uint8
            )
        )


@pytest.mark.parametrize(
    "index",
    [-1, True, 1.5],
)
def test_invalid_frame_index(index):
    transport = LocalClient()

    with pytest.raises(ValueError):
        publish_frame(
            transport,
            np.zeros(
                (120, 160, 3), dtype=np.uint8
            ),
            index,
        )
