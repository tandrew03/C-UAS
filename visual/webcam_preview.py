"""Publish actual webcam video to the C-UAS gateway.

Camera preview only. No YOLO inference, synthetic detections,
trajectory predictions, or physical gimbal commands.

Usage:
    python -m visual.webcam_preview --camera 0
"""

import argparse
import time

import cv2
import requests


def encode_frame(frame):
    """Encode a BGR camera frame as a JPEG."""
    if frame is None or frame.size == 0:
        raise ValueError("Empty camera frame")

    success, encoded = cv2.imencode(
        ".jpg",
        frame,
        [cv2.IMWRITE_JPEG_QUALITY, 85],
    )

    if not success:
        raise ValueError("JPEG encoding failed")

    return encoded.tobytes()


def publish_frame(client, frame, frame_index):
    """Publish an unannotated camera frame."""

    if (
        not isinstance(frame_index, int)
        or isinstance(frame_index, bool)
        or frame_index < 0
    ):
        raise ValueError("Invalid frame index")

    response = client.post(
        "/api/v1/camera/frame",
        content=encode_frame(frame),
        headers={
            "Content-Type": "image/jpeg",
            "X-Frame-Index": str(frame_index),
            "X-Frame-Annotations": "raw",
        },
    )

    response.raise_for_status()
    return frame_index


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument(
        "--gateway",
        default="http://127.0.0.1:8000",
    )
    parser.add_argument(
        "--fps", type=float, default=10.0
    )

    args = parser.parse_args()

    if args.camera < 0:
        parser.error("--camera must be nonnegative")

    if args.fps <= 0:
        parser.error("--fps must be positive")

    from visual.basler_rgb_live import GatewayHTTPClient

    camera = cv2.VideoCapture(args.camera)

    if not camera.isOpened():
        camera.release()
        raise SystemExit(
            f"Cannot open webcam index {args.camera}"
        )

    session = requests.Session()
    client = GatewayHTTPClient(
        session, args.gateway
    )

    frame_index = 0
    failures = 0

    print(
        f"Webcam {args.camera} connected. "
        "Publishing real, unannotated frames.",
        flush=True,
    )

    try:
        while True:
            started = time.monotonic()

            success, frame = camera.read()

            if not success or frame is None:
                failures += 1

                if failures >= 10:
                    raise RuntimeError(
                        "Camera stopped providing frames"
                    )

                time.sleep(0.1)
                continue

            failures = 0

            try:
                publish_frame(
                    client,
                    frame,
                    frame_index,
                )

            except requests.RequestException as exc:
                print(
                    f"Webcam publish error: {exc}",
                    flush=True,
                )

            frame_index += 1

            remaining = (
                1.0 / args.fps
                - (time.monotonic() - started)
            )

            if remaining > 0:
                time.sleep(remaining)

    except KeyboardInterrupt:
        print("Webcam preview stopped", flush=True)

    finally:
        camera.release()
        session.close()


if __name__ == "__main__":
    main()
