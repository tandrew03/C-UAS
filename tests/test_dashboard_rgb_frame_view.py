"""Headless dashboard overlay regression tests."""

import cv2
import numpy as np

from dashboard.rgb_frame_view import (
    compose_rgb_frame,
    parse_frame_headers,
)


def image():
    return np.zeros((240, 320, 3), dtype=np.uint8)


def summary(frame_index=125):
    return {
        "latest_visual_observation": {
            "frame_index": frame_index,
            "timestamp_sec": 100.0,
            "coordinate_frame": "basler_rgb_pixel_normalized",
            "class_name": "drone",
            "confidence": 0.9,
            "track_id": 7,
            "bbox_x": 0.4,
            "bbox_y": 0.4,
            "bbox_width": 0.2,
            "bbox_height": 0.2,
        },
        "visual_track_histories": {
            "7": [
                {"center_x": 0.45, "center_y": 0.5},
                {"center_x": 0.50, "center_y": 0.5},
            ]
        },
        "visual_trajectory_predictions": {
            "7": {
                "model_name": "synthetic_test_fixture",
                "generated_at_sec": 100.01,
                "points": [
                    {"center_x": 0.55, "center_y": 0.5},
                    {"center_x": 0.60, "center_y": 0.5},
                ],
            }
        },
    }


def test_matching_raw_frame_has_overlay():
    frame = image()

    output = compose_rgb_frame(
        frame,
        {"frame_index": 125, "annotations": "raw"},
        summary(),
    )

    assert np.count_nonzero(output) > 0
    assert np.count_nonzero(frame) == 0


def test_mismatched_frame_remains_unchanged():
    frame = image()

    output = compose_rgb_frame(
        frame,
        {"frame_index": 126, "annotations": "raw"},
        summary(),
    )

    assert np.array_equal(output, frame)


def test_annotated_frame_not_drawn_twice():
    frame = image()

    output = compose_rgb_frame(
        frame,
        {"frame_index": 125, "annotations": "annotated"},
        summary(),
    )

    assert np.array_equal(output, frame)


def test_legacy_frame_not_overlaid():
    frame = image()

    output = compose_rgb_frame(
        frame,
        {"frame_index": None, "annotations": "unknown"},
        summary(),
    )

    assert np.array_equal(output, frame)


def test_camera_metadata_headers():
    metadata = parse_frame_headers({
        "x-frame-index": "125",
        "x-frame-annotations": "raw",
    })

    assert metadata == {
        "frame_index": 125,
        "annotations": "raw",
    }


def test_unrecognized_metadata_fails_closed():
    metadata = parse_frame_headers({
        "x-frame-index": "invalid",
        "x-frame-annotations": "processed",
    })

    assert metadata == {
        "frame_index": None,
        "annotations": "unknown",
    }


def test_composed_frame_can_be_encoded():
    output = compose_rgb_frame(
        image(),
        {"frame_index": 125, "annotations": "raw"},
        summary(),
    )

    success, encoded = cv2.imencode(".jpg", output)

    assert success
    assert len(encoded) > 0
