"""Basler pylon -> RGB YOLO -> annotated JPEG -> C-UAS dashboard gateway.

Install pypylon, ultralytics, opencv-python and requests in your active env.
Run from repository root with --weights pointing to a VERIFIED RGB checkpoint.
This displays detections only; it never sends physical gimbal commands.
"""

import argparse
import time

import cv2
import requests


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True, help="Path to trained RGB YOLO checkpoint")
    parser.add_argument("--gateway", default="http://127.0.0.1:8000")
    parser.add_argument("--confidence", type=float, default=0.35)
    parser.add_argument("--publish-fps", type=float, default=10.0)
    parser.add_argument("--device", default=None, help="YOLO accelerator setting, e.g. '0' or 'cpu'")
    args = parser.parse_args()
    if args.publish_fps <= 0:
        parser.error("--publish-fps must be > 0")

    try:
        from pypylon import pylon
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit(f"Missing Basler/YOLO dependency: {exc}") from exc

    model = YOLO(args.weights)
    camera = pylon.InstantCamera(pylon.TlFactory.GetInstance().CreateFirstDevice())
    camera.Open()
    converter = pylon.ImageFormatConverter()
    converter.OutputPixelFormat = pylon.PixelType_BGR8packed
    converter.OutputBitAlignment = pylon.OutputBitAlignment_MsbAligned
    session = requests.Session()
    last_sent = 0.0
    try:
        camera.StartGrabbing(pylon.GrabStrategy_LatestImageOnly)
        while camera.IsGrabbing():
            result = camera.RetrieveResult(2000, pylon.TimeoutHandling_ThrowException)
            try:
                if not result.GrabSucceeded():
                    continue
                frame = converter.Convert(result).GetArray().copy()
            finally:
                result.Release()
            detection = model.track(frame, conf=args.confidence, persist=True,
                                    device=args.device, verbose=False)[0]
            annotated = detection.plot()
            now = time.monotonic()
            if now - last_sent < 1.0 / args.publish_fps:
                continue
            ok, encoded = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if not ok:
                continue
            try:
                response = session.post(f"{args.gateway.rstrip('/')}/api/v1/camera/frame",
                                        data=encoded.tobytes(),
                                        headers={"Content-Type": "image/jpeg"}, timeout=2)
                response.raise_for_status()
                last_sent = now
            except requests.RequestException as exc:
                print(f"Dashboard frame publish failed: {exc}", flush=True)
                time.sleep(0.3)
    finally:
        camera.StopGrabbing()
        camera.Close()
        session.close()


if __name__ == "__main__":
    main()
