
"""Track-specific Kalman prediction and RGB visualization."""

import cv2
from visual.path_predictor import PathPredictor


def draw_predictions(frame, result, predictors, now, horizon=0.2):
    """Update predictors by ByteTrack ID and draw future image paths."""

    # Remove stale tracks so IDs don't accumulate indefinitely.
    for track_id, (_, last_seen) in list(predictors.items()):
        if now - last_seen > 2.0:
            del predictors[track_id]

    if result.boxes is None:
        return frame

    for box in result.boxes:
        if box.id is None:
            continue

        track_id = int(box.id[0].item())
        x1, y1, x2, y2 = (
            float(v) for v in box.xyxy[0].tolist()
        )

        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2

        if track_id not in predictors:
            predictors[track_id] = (PathPredictor(), now)

        predictor, _ = predictors[track_id]
        predictor.update(cx, cy, now)
        predictors[track_id] = (predictor, now)

        color = (0, 255, 255)

        cv2.rectangle(
            frame, (int(x1), int(y1)),
            (int(x2), int(y2)), color, 2
        )

        cv2.putText(
            frame, f"Track {track_id}",
            (int(x1), max(20, int(y1) - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65, color, 2
        )

        path = [
            (int(x), int(y))
            for x, y in predictor.future_path(
                now, horizon, n=10
            )
        ]

        previous = (int(cx), int(cy))

        for point in path:
            cv2.line(frame, previous, point, (0, 200, 255), 2)
            previous = point

        if path:
            cv2.circle(frame, path[-1], 7, (0, 0, 255), -1)
            cv2.putText(
                frame, f"+{horizon:.1f}s",
                (path[-1][0] + 8, path[-1][1]),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (0, 0, 255), 2
            )

    return frame
