# This is an attempt at merging the files
import argparse
import csv
import os
import queue
import threading
import time
from collections import Counter, deque
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import requests
from ultralytics import YOLO

COLORS = {
    "airplane": (255, 0, 0),
    "bird": (0, 160, 255),
    "drone": (255, 0, 255),
    "helicopter": (0, 200, 0),
}
TRAIL_COLOR = (0, 255, 255)
PRED_COLOR = (255, 255, 0)
AIM_COLOR = (255, 255, 255)


class PathPredictor:
    """Constant-velocity Kalman predictor in image-pixel coordinates."""

    def __init__(self, accel_noise=300.0):
        self.q = accel_noise
        self.x = None
        self.P = None
        self.t = None

    @property
    def active(self):
        return self.x is not None

    def reset(self):
        self.x = self.P = self.t = None

    def _propagate(self, dt):
        F = np.array(
            [[1, 0, dt, 0], [0, 1, 0, dt],
             [0, 0, 1, 0], [0, 0, 0, 1]], dtype=float
        )
        G = np.array(
            [[dt * dt / 2, 0], [0, dt * dt / 2],
             [dt, 0], [0, dt]], dtype=float
        )
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + (G @ G.T) * self.q**2

    def update(self, cx, cy, timestamp, measurement_std=4.0):
        z = np.array([cx, cy], dtype=float)
        R = np.eye(2) * measurement_std**2

        if self.x is None:
            self.x = np.array([cx, cy, 0.0, 0.0])
            self.P = np.diag([
                measurement_std**2, measurement_std**2,
                200.0**2, 200.0**2,
            ])
            self.t = timestamp
            return

        self._propagate(max(timestamp - self.t, 1e-3))
        self.t = timestamp

        H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=float)
        K = self.P @ H.T @ np.linalg.inv(H @ self.P @ H.T + R)
        self.x = self.x + K @ (z - H @ self.x)
        self.P = (np.eye(4) - K @ H) @ self.P

    def position_at(self, timestamp):
        dt = timestamp - self.t
        return (
            self.x[0] + self.x[2] * dt,
            self.x[1] + self.x[3] * dt,
        )

    def future_path(self, timestamp, horizon, points=10):
        return [
            self.position_at(timestamp + horizon * i / points)
            for i in range(1, points + 1)
        ]

    @property
    def velocity(self):
        return float(self.x[2]), float(self.x[3])


class BackendObservationSender:
    """Sends structured visual observations without blocking YOLO inference."""

    def __init__(self, backend_url, sensor_id, interval):
        self.endpoint = (
            f"{backend_url.rstrip('/')}/api/v1/visual-observations"
        )
        self.sensor_id = sensor_id
        self.interval = interval
        self.items = queue.Queue(maxsize=200)
        self.stop_event = threading.Event()
        self.last_post = 0.0
        self.connected = None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def submit(self, item):
        try:
            self.items.put_nowait(item)
        except queue.Full:
            print("Observation queue full; dropping observation")

    def _run(self):
        session = requests.Session()
        try:
            while not self.stop_event.is_set() or not self.items.empty():
                try:
                    item = self.items.get(timeout=0.25)
                except queue.Empty:
                    continue

                try:
                    wait = self.interval - (time.time() - self.last_post)
                    if wait > 0:
                        time.sleep(wait)

                    response = session.post(
                        self.endpoint, json=item, timeout=3
                    )
                    response.raise_for_status()
                    self.last_post = time.time()

                    if self.connected is not True:
                        print("Backend connected; visual observations are being sent")
                    self.connected = True

                except requests.RequestException as exc:
                    if self.connected is not False:
                        print(f"Backend unavailable: {exc}")
                    self.connected = False
                finally:
                    self.items.task_done()
        finally:
            session.close()

    def close(self):
        self.stop_event.set()
        self.thread.join(timeout=5)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default="best.pt")
    p.add_argument("--source", default="0")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf", type=float, default=0.35)
    p.add_argument("--classes", default="")
    p.add_argument("--alert", default="drone")
    p.add_argument("--min-frames", type=int, default=3)
    p.add_argument("--device", default=None)
    p.add_argument("--no-track", action="store_true")
    p.add_argument("--no-predict", action="store_true")
    p.add_argument("--horizon", type=float, default=1.0)
    p.add_argument("--lead", type=float, default=0.3)
    p.add_argument("--coast", type=float, default=1.0)
    p.add_argument("--accel", type=float, default=300.0)
    p.add_argument("--deadzone", type=float, default=0.05)
    p.add_argument("--save", default="")
    p.add_argument("--log", default="")
    p.add_argument("--no-show", action="store_true")
    p.add_argument("--max-frames", type=int, default=0)

    p.add_argument(
        "--backend-url",
        default=os.getenv("BACKEND_URL", "http://127.0.0.1:8000"),
    )
    p.add_argument(
        "--sensor-id",
        default=os.getenv("CAMERA_SENSOR_ID", ""),
    )
    p.add_argument("--post-interval", type=float, default=0.20)
    p.add_argument("--no-backend", action="store_true")
    p.add_argument("--publish-frame", action="store_true")
    p.add_argument("--frame-interval", type=float, default=0.10)
    return p.parse_args()


def open_source(source):
    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if source.isdigit():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    return cap


def draw_aim(frame, aim, deadzone):
    height, width = frame.shape[:2]
    center_x, center_y = width // 2, height // 2
    cv2.drawMarker(
        frame, (center_x, center_y), AIM_COLOR,
        cv2.MARKER_CROSS, 30, 2
    )

    if aim is None:
        return None, None

    aim_x = int(np.clip(aim[0], 0, width - 1))
    aim_y = int(np.clip(aim[1], 0, height - 1))
    pan = aim[0] - center_x
    tilt = aim[1] - center_y

    cv2.line(
        frame, (center_x, center_y), (aim_x, aim_y), AIM_COLOR, 1
    )
    cv2.drawMarker(
        frame, (aim_x, aim_y), AIM_COLOR,
        cv2.MARKER_TILTED_CROSS, 18, 2
    )

    if abs(pan) < deadzone * width and abs(tilt) < deadzone * height:
        message = "ON TARGET"
    else:
        parts = []
        if abs(pan) >= deadzone * width:
            parts.append(
                f"PAN {'RIGHT' if pan > 0 else 'LEFT'} {abs(pan):.0f}px"
            )
        if abs(tilt) >= deadzone * height:
            parts.append(
                f"TILT {'DOWN' if tilt > 0 else 'UP'} {abs(tilt):.0f}px"
            )
        message = " | ".join(parts)

    cv2.putText(
        frame, message, (10, 85),
        cv2.FONT_HERSHEY_SIMPLEX, 0.8, AIM_COLOR, 2
    )
    return pan, tilt


def publish_frame(session, endpoint, frame):
    ok, encoded = cv2.imencode(
        ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85]
    )
    if not ok:
        return False

    try:
        response = session.post(
            endpoint,
            data=encoded.tobytes(),
            headers={"Content-Type": "image/jpeg"},
            timeout=1.0,
        )
        response.raise_for_status()
        return True
    except requests.RequestException as exc:
        print(f"Dashboard frame upload failed: {exc}")
        return False


def main():
    args = parse_args()
    model = YOLO(args.weights)
    names = model.names

    keep = None
    if args.classes:
        wanted = {
            item.strip().lower()
            for item in args.classes.split(",")
        }
        keep = [
            index for index, name in names.items()
            if name.lower() in wanted
        ]

    is_stream = (
        args.source.isdigit()
        or args.source.startswith(("http", "rtsp"))
    )
    capture = open_source(args.source)

    if not capture.isOpened():
        raise SystemExit(f"Could not open source: {args.source}")

    source_fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    print(
        f"source={args.source} model={args.weights} "
        f"imgsz={args.imgsz} conf={args.conf}"
    )

    sender = None
    if not args.no_backend:
        if not args.sensor_id:
            raise SystemExit(
                "Provide --sensor-id or use --no-backend"
            )
        sender = BackendObservationSender(
            args.backend_url,
            args.sensor_id,
            args.post_interval,
        )

    frame_session = (
        requests.Session() if args.publish_frame else None
    )
    frame_endpoint = (
        f"{args.backend_url.rstrip('/')}/api/v1/camera/frame"
    )
    last_frame_upload = 0.0

    writer = None
    log_file = None
    log_writer = None

    if args.log:
        log_file = open(args.log, "w", newline="")
        log_writer = csv.writer(log_file)
        log_writer.writerow([
            "time", "frame", "class", "confidence", "track_id",
            "x1", "y1", "x2", "y2", "is_target",
            "kf_x", "kf_y", "vx", "vy",
            "pred_x", "pred_y", "pan_px", "tilt_px",
        ])

    predictor = PathPredictor(args.accel)
    target_id = None
    last_seen = None
    trail = deque(maxlen=40)
    recent_alerts = deque(maxlen=5)
    fps_history = deque(maxlen=30)

    frame_number = 0
    failed_reads = 0
    start_time = time.time()

    try:
        while True:
            ok, frame = capture.read()

            if not ok:
                if is_stream and failed_reads < 50:
                    failed_reads += 1
                    time.sleep(0.1)
                    if failed_reads % 10 == 0:
                        capture.release()
                        capture = open_source(args.source)
                    continue
                break

            failed_reads = 0
            frame_start = time.time()
            frame_time = (
                frame_start - start_time
                if is_stream
                else frame_number / source_fps
            )

            if args.no_track:
                result = model.predict(
                    frame,
                    imgsz=args.imgsz,
                    conf=args.conf,
                    classes=keep,
                    device=args.device,
                    verbose=False,
                )[0]
            else:
                result = model.track(
                    frame,
                    imgsz=args.imgsz,
                    conf=args.conf,
                    classes=keep,
                    device=args.device,
                    persist=True,
                    tracker="bytetrack.yaml",
                    verbose=False,
                )[0]

            ids = (
                result.boxes.id.int().tolist()
                if result.boxes.id is not None
                else [None] * len(result.boxes)
            )

            detections = [
                (names[class_id], box, score, track_id)
                for class_id, box, score, track_id in zip(
                    result.boxes.cls.int().tolist(),
                    result.boxes.xyxy.tolist(),
                    result.boxes.conf.tolist(),
                    ids,
                )
            ]

            target = None
            candidates = [
                item for item in detections
                if item[0] == args.alert
            ]

            if not args.no_predict and candidates:
                same_track = [
                    item for item in candidates
                    if target_id is not None and item[3] == target_id
                ]

                if same_track:
                    target = same_track[0]
                elif predictor.active:
                    expected_x, expected_y = predictor.position_at(frame_time)

                    def distance(item):
                        box = item[1]
                        center_x = (box[0] + box[2]) / 2
                        center_y = (box[1] + box[3]) / 2
                        return np.hypot(
                            center_x - expected_x,
                            center_y - expected_y,
                        )

                    nearest = min(candidates, key=distance)
                    box = nearest[1]
                    gate = max(
                        80.0,
                        3 * max(
                            box[2] - box[0],
                            box[3] - box[1],
                        ),
                    )
                    if distance(nearest) < gate:
                        target = nearest

                if target is None:
                    target = max(candidates, key=lambda item: item[2])
                    predictor.reset()
                    trail.clear()

                target_id = target[3]

            if target is not None:
                x1, y1, x2, y2 = target[1]
                center_x = (x1 + x2) / 2
                center_y = (y1 + y2) / 2
                predictor.update(
                    center_x,
                    center_y,
                    frame_time,
                    measurement_std=max(
                        3.0,
                        0.15 * max(x2 - x1, y2 - y1),
                    ),
                )
                trail.append((int(center_x), int(center_y)))
                last_seen = frame_time

            elif (
                predictor.active
                and last_seen is not None
                and frame_time - last_seen > args.coast
            ):
                predictor.reset()
                trail.clear()
                target_id = None

            path = []
            filtered_position = None
            velocity = None
            predicted_position = None
            aim = None

            if not args.no_predict and predictor.active:
                if len(trail) >= 2:
                    cv2.polylines(
                        frame,
                        [np.array(trail, dtype=np.int32)],
                        False,
                        TRAIL_COLOR,
                        2,
                    )

                filtered_position = predictor.position_at(frame_time)
                velocity = predictor.velocity
                path = predictor.future_path(
                    frame_time, args.horizon, points=10
                )
                aim = predictor.position_at(frame_time + args.lead)
                predicted_position = path[-1]

                points = [
                    (int(filtered_position[0]), int(filtered_position[1]))
                ]
                points += [
                    (int(x), int(y))
                    for x, y in path
                ]

                for first, second in zip(points, points[1:]):
                    cv2.line(frame, first, second, PRED_COLOR, 2)

                for index, point in enumerate(points[1:], start=1):
                    cv2.circle(
                        frame,
                        point,
                        max(2, 7 - index // 2),
                        PRED_COLOR,
                        -1,
                    )

                cv2.putText(
                    frame,
                    f"Kalman | speed {np.hypot(*velocity):.0f} px/s",
                    (10, 115),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    PRED_COLOR,
                    2,
                )

            pan, tilt = draw_aim(frame, aim, args.deadzone)

            counts = Counter()
            frame_height, frame_width = frame.shape[:2]

            for class_name, box, score, track_id in detections:
                counts[class_name] += 1
                x1, y1, x2, y2 = map(int, box)
                is_target = target is not None and box is target[1]
                color = COLORS.get(class_name, (255, 255, 255))

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    color,
                    3 if is_target else 2,
                )
                cv2.putText(
                    frame,
                    f"{class_name} {score:.2f}"
                    + (f" #{track_id}" if track_id is not None else ""),
                    (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    color,
                    2,
                )

                metadata = {
                    "source": args.source,
                    "frame_number": frame_number,
                    "is_target": bool(is_target),
                    "prediction_mode": (
                        "kalman" if not args.no_predict else "none"
                    ),
                    "target_visible": target is not None,
                    "path_pixels": (
                        [[float(x), float(y)] for x, y in path]
                        if is_target else []
                    ),
                    "aim_pan_px": (
                        float(pan)
                        if is_target and pan is not None else None
                    ),
                    "aim_tilt_px": (
                        float(tilt)
                        if is_target and tilt is not None else None
                    ),
                    "filtered_position_px": (
                        [float(filtered_position[0]),
                         float(filtered_position[1])]
                        if is_target and filtered_position is not None
                        else None
                    ),
                    "velocity_px_per_sec": (
                        [float(velocity[0]), float(velocity[1])]
                        if is_target and velocity is not None else None
                    ),
                    "predicted_position_px": (
                        [float(predicted_position[0]),
                         float(predicted_position[1])]
                        if is_target and predicted_position is not None
                        else None
                    ),
                }

                if sender is not None:
                    sender.submit({
                        "sensor_id": args.sensor_id,
                        "observed_at": datetime.now(
                            timezone.utc
                        ).isoformat(),
                        "class_name": class_name,
                        "class_probability": float(score),
                        "visual_confidence": float(score),
                        "bbox_x": x1 / frame_width,
                        "bbox_y": y1 / frame_height,
                        "bbox_width": (x2 - x1) / frame_width,
                        "bbox_height": (y2 - y1) / frame_height,
                        "center_x": ((x1 + x2) / 2) / frame_width,
                        "center_y": ((y1 + y2) / 2) / frame_height,
                        "track_id": track_id,
                        "frame_width": frame_width,
                        "frame_height": frame_height,
                        "model_version": Path(
                            args.weights
                        ).stem,
                        "metadata": metadata,
                    })

                if log_writer:
                    log_writer.writerow([
                        round(frame_time, 3),
                        frame_number,
                        class_name,
                        round(score, 3),
                        track_id,
                        x1, y1, x2, y2,
                        int(is_target),
                        round(filtered_position[0], 1)
                        if is_target and filtered_position else "",
                        round(filtered_position[1], 1)
                        if is_target and filtered_position else "",
                        round(velocity[0], 1)
                        if is_target and velocity else "",
                        round(velocity[1], 1)
                        if is_target and velocity else "",
                        round(predicted_position[0], 1)
                        if is_target and predicted_position else "",
                        round(predicted_position[1], 1)
                        if is_target and predicted_position else "",
                        round(pan, 1)
                        if is_target and pan is not None else "",
                        round(tilt, 1)
                        if is_target and tilt is not None else "",
                    ])

            recent_alerts.append(counts[args.alert] > 0)
            if sum(recent_alerts) >= args.min_frames:
                cv2.rectangle(
                    frame, (0, 0), (frame.shape[1], 50),
                    (0, 0, 255), -1,
                )
                cv2.putText(
                    frame,
                    f"{args.alert.upper()} DETECTED",
                    (15, 36),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.1,
                    (255, 255, 255),
                    3,
                )

            fps_history.append(
                1.0 / max(time.time() - frame_start, 1e-6)
            )
            info = (
                f"FPS {sum(fps_history) / len(fps_history):.1f} | "
                + (", ".join(
                    f"{name}: {count}"
                    for name, count in counts.items()
                ) or "nothing")
            )
            cv2.putText(
                frame, info, (10, frame.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2,
            )

            if (
                frame_session is not None
                and time.monotonic() - last_frame_upload
                >= args.frame_interval
            ):
                if publish_frame(
                    frame_session, frame_endpoint, frame
                ):
                    last_frame_upload = time.monotonic()

            if args.save:
                if writer is None:
                    writer = cv2.VideoWriter(
                        args.save,
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        source_fps,
                        (frame_width, frame_height),
                    )
                writer.write(frame)

            if not args.no_show:
                cv2.imshow(
                    "YOLO + tracking + flight path "
                    "(q=quit, s=screenshot)",
                    frame,
                )
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("s"):
                    filename = f"screenshot_{frame_number:06d}.jpg"
                    cv2.imwrite(filename, frame)
                    print("saved", filename)

            frame_number += 1
            if args.max_frames and frame_number >= args.max_frames:
                break

    finally:
        capture.release()
        if sender is not None:
            sender.close()
        if frame_session is not None:
            frame_session.close()
        if writer is not None:
            writer.release()
        if log_file is not None:
            log_file.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
