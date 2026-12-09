"""Basler RGB capture, YOLO tracking, and local gateway publishing.

Run from the repository root:
python -m visual.basler_rgb_live --weights path/to/rgb_best.pt

Publishes raw JPEGs with matching structured visual observations.
No physical gimbal commands or trajectory inference.
"""

import argparse
import time

import cv2
import requests

from visual.rgb_gateway_publish import publish_rgb_result
from visual.rgb_prediction_overlay import draw_predictions


class GatewayHTTPClient:
    """Adapt requests.Session to the local publishing interface."""

    def __init__(self, session, base_url):
        self.session = session
        self.base_url = base_url.rstrip("/")

    def post(self, path, **kwargs):
        if "content" in kwargs:
            kwargs["data"] = kwargs.pop("content")

        return self.session.post(
            f"{self.base_url}{path}",
            timeout=2,
            **kwargs,
        )


def extract_best_detection(result, names):
    """Select one highest-confidence YOLO box, retaining track ID."""

    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return None

    best = None

    for box in boxes:
        confidence = float(box.conf[0].item())
        class_id = int(box.cls[0].item())
        class_name = str(names[class_id])

        track_id = None
        if box.id is not None:
            track_id = int(box.id[0].item())

        candidate = {
            "class_name": class_name,
            "confidence": confidence,
            "track_id": track_id,
            "xyxy": tuple(
                float(value)
                for value in box.xyxy[0].tolist()
            ),
        }

        if best is None or confidence > best["confidence"]:
            best = candidate

    return best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument(
        "--gateway", default="http://127.0.0.1:8000"
    )
    parser.add_argument(
        "--confidence", type=float, default=0.35
    )
    parser.add_argument(
        "--publish-fps", type=float, default=10.0
    )
    parser.add_argument("--device", default=None)

    args = parser.parse_args()

    if args.publish_fps <= 0:
        parser.error("--publish-fps must be positive")

    if not 0 <= args.confidence <= 1:
        parser.error("--confidence must be between 0 and 1")

    try:
        from pypylon import pylon
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit(
            f"Missing Basler/YOLO dependency: {exc}"
        ) from exc

    model = YOLO(args.weights)

    camera = pylon.InstantCamera(
        pylon.TlFactory.GetInstance().CreateFirstDevice()
    )

    converter = pylon.ImageFormatConverter()
    converter.OutputPixelFormat = pylon.PixelType_BGR8packed
    converter.OutputBitAlignment = (
        pylon.OutputBitAlignment_MsbAligned
    )

    session = requests.Session()
    client = GatewayHTTPClient(session, args.gateway)

    predictors = {}
    frame_index = 0
    last_sent = 0.0

    try:
        camera.Open()
        camera.StartGrabbing(
            pylon.GrabStrategy_LatestImageOnly
        )

        print("Basler capture started", flush=True)

        while camera.IsGrabbing():
            result = camera.RetrieveResult(
                2000,
                pylon.TimeoutHandling_ThrowException,
            )

            try:
                if not result.GrabSucceeded():
                    continue

                frame = converter.Convert(
                    result
                ).GetArray().copy()

            finally:
                result.Release()

            frame_index += 1

            detection = model.track(
                frame,
                conf=args.confidence,
                persist=True,
                tracker="bytetrack.yaml",
                device=args.device,
                verbose=False,
            )[0]

            now = time.monotonic()
            frame = draw_predictions(
                frame, detection, predictors, now
            )

            if now - last_sent < 1.0 / args.publish_fps:
                continue

            best = extract_best_detection(
                detection, model.names
            )

            publish_args = best or {}

            try:
                published = publish_rgb_result(
                    client,
                    frame,
                    frame_index=frame_index,
                    **publish_args,
                )

                last_sent = now

                if published["observation_published"]:
                    print(
                        f"Frame {frame_index}: "
                        f"{best['class_name']} "
                        f"{best['confidence']:.3f} "
                        f"track={best['track_id']}",
                        flush=True,
                    )

            except (
                requests.RequestException,
                ValueError,
            ) as exc:
                print(
                    f"RGB gateway publish failed: {exc}",
                    flush=True,
                )

    finally:
        if camera.IsGrabbing():
            camera.StopGrabbing()

        if camera.IsOpen():
            camera.Close()

        session.close()


if __name__ == "__main__":
    main()
