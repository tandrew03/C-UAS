"""RGB overlay rendering regression tests."""

import cv2
import numpy as np
import pytest

from visual.rgb_overlay import render_rgb_overlay


def test_empty_overlay_preserves_frame():
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    output = render_rgb_overlay(frame)

    assert output.shape == frame.shape
    assert output.dtype == np.uint8
    assert np.array_equal(output, frame)
    assert output is not frame


def test_detection_box_rendered():
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    observation = {
        "class_name": "drone",
        "confidence": 0.92,
        "track_id": 7,
        "bbox_x": 0.375,
        "bbox_y": 0.389,
        "bbox_width": 0.25,
        "bbox_height": 0.222,
    }

    output = render_rgb_overlay(
        frame, observations=[observation]
    )

    assert np.count_nonzero(output) > 0
    assert np.count_nonzero(frame) == 0


def test_history_and_prediction_rendered():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    histories = {
        "7": [
            {"center_x": 0.40, "center_y": 0.50},
            {"center_x": 0.45, "center_y": 0.52},
            {"center_x": 0.50, "center_y": 0.54},
        ]
    }

    predictions = {
        "7": {
            "model_name": "synthetic_test_fixture",
            "points": [
                {"center_x": 0.55, "center_y": 0.56},
                {"center_x": 0.60, "center_y": 0.58},
            ],
        }
    }

    output = render_rgb_overlay(
        frame,
        histories=histories,
        predictions=predictions,
    )

    assert np.count_nonzero(output) > 0


def test_overlay_does_not_mutate_input():
    frame = np.full((240, 320, 3), 128, dtype=np.uint8)
    original = frame.copy()

    render_rgb_overlay(
        frame,
        histories={
            "1": [
                {"center_x": 0.2, "center_y": 0.3},
                {"center_x": 0.4, "center_y": 0.5},
            ]
        },
    )

    assert np.array_equal(frame, original)


@pytest.mark.parametrize(
    "shape",
    [(100, 100), (100, 100, 4)],
)
def test_invalid_image_shape(shape):
    frame = np.zeros(shape, dtype=np.uint8)

    with pytest.raises(ValueError):
        render_rgb_overlay(frame)


def test_wrong_image_dtype():
    frame = np.zeros((100, 100, 3), dtype=np.float32)

    with pytest.raises(ValueError):
        render_rgb_overlay(frame)


def test_render_can_be_encoded():
    frame = np.zeros((240, 320, 3), dtype=np.uint8)

    output = render_rgb_overlay(frame)

    ok, encoded = cv2.imencode(".jpg", output)

    assert ok
    assert len(encoded) > 0
