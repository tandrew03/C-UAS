"""Publish matched raw RGB frames and visual observations.

Transport only. No camera acquisition, model inference, or PTZ control.
"""

import time

import cv2

from integration.visual_adapter import normalize_detection


def publish_rgb_result(
    client,
    frame,
    *,
    frame_index,
    class_name=None,
    confidence=None,
    track_id=None,
    xyxy=None,
):
    """Publish a raw frame and optional single YOLO detection.

    client supports requests.Session-style post(url, ...).
    All values come from the same captured/inferred frame.
    """
    height, width = frame.shape[:2]
    timestamp_sec = time.time()

    if xyxy is not None:
        observation = normalize_detection(
            timestamp_sec=timestamp_sec,
            frame_index=frame_index,
            class_name=class_name,
            confidence=confidence,
            track_id=track_id,
            xyxy=xyxy,
            frame_width=width,
            frame_height=height,
        )

        response = client.post(
            "/api/v1/visual-observations",
            json=observation.as_payload(),
        )
        response.raise_for_status()

    ok, encoded = cv2.imencode(
        ".jpg",
        frame,
        [cv2.IMWRITE_JPEG_QUALITY, 85],
    )
    if not ok:
        raise ValueError("JPEG encoding failed")

    response = client.post(
        "/api/v1/camera/frame",
        content=encoded.tobytes(),
        headers={
            "Content-Type": "image/jpeg",
            "X-Frame-Index": str(frame_index),
            "X-Frame-Annotations": "raw",
        },
    )
    response.raise_for_status()

    return {
        "frame_index": frame_index,
        "observation_published": xyxy is not None,
        "frame_published": True,
    }
