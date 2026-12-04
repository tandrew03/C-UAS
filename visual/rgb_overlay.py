"""RGB visualization of measured tracks and predicted positions.

Rendering only. No detection, forecasting, or gimbal commands.
Input coordinates are normalized to the RGB image dimensions.
"""

import cv2
import numpy as np


GREEN = (90, 181, 35)
BLUE = (246, 130, 59)
ORANGE = (11, 158, 245)


def pixel(center_x, center_y, width, height):
    return (
        int(round(center_x * (width - 1))),
        int(round(center_y * (height - 1))),
    )


def render_rgb_overlay(
    frame,
    observations=None,
    histories=None,
    predictions=None,
):
    if (
        not isinstance(frame, np.ndarray)
        or frame.ndim != 3
        or frame.shape[2] != 3
        or frame.dtype != np.uint8
        or frame.size == 0
    ):
        raise ValueError("Expected nonempty uint8 BGR image")

    output = frame.copy()
    height, width = output.shape[:2]

    observations = observations or []
    histories = histories or {}
    predictions = predictions or {}

    for obs in observations:
        if obs is None:
            continue

        x1 = int(round(obs["bbox_x"] * width))
        y1 = int(round(obs["bbox_y"] * height))
        x2 = int(round(
            (obs["bbox_x"] + obs["bbox_width"]) * width
        ))
        y2 = int(round(
            (obs["bbox_y"] + obs["bbox_height"]) * height
        ))

        cv2.rectangle(
            output,
            (x1, y1),
            (x2, y2),
            GREEN,
            2,
        )

        track_id = obs.get("track_id")
        label = (
            f'{obs["class_name"]} '
            f'{obs["confidence"]:.2f} '
            f'ID:{track_id if track_id is not None else "-"}'
        )

        cv2.putText(
            output,
            label,
            (max(0, x1), max(15, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            GREEN,
            1,
            cv2.LINE_AA,
        )

    for points in histories.values():
        coords = [
            pixel(p["center_x"], p["center_y"], width, height)
            for p in points
        ]

        if len(coords) >= 2:
            cv2.polylines(
                output,
                [np.asarray(coords, dtype=np.int32)],
                False,
                BLUE,
                2,
                cv2.LINE_AA,
            )

        for center in coords:
            cv2.circle(output, center, 2, BLUE, -1)

    for prediction in predictions.values():
        points = prediction.get("points", [])
        coords = [
            pixel(p["center_x"], p["center_y"], width, height)
            for p in points
        ]

        for i in range(1, len(coords)):
            cv2.line(
                output,
                coords[i - 1],
                coords[i],
                ORANGE,
                2,
                cv2.LINE_AA,
            )

        for center in coords:
            cv2.circle(output, center, 4, ORANGE, 1)

        if coords:
            cv2.putText(
                output,
                "PREDICTED",
                coords[-1],
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                ORANGE,
                1,
                cv2.LINE_AA,
            )

    return output
