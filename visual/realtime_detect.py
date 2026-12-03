"""
Real-time airplane / bird / drone / helicopter detection with a trained YOLO12 model.

Works with:
  - a webcam or USB camera          --source 0      (1, 2 ... for other cameras)
  - a video file                    --source flight.mp4
  - a phone / IP camera stream      --source http://192.168.1.20:8080/video   or   rtsp://...

Examples:
  python realtime_detect.py --weights best.pt --source 0 --sensor-id YOUR_SENSOR_UUID
  python realtime_detect.py --weights best.pt --source 0 --save live.mp4 --log live.csv --sensor-id YOUR_SENSOR_UUID
  python realtime_detect.py --weights best.pt --source rtsp://192.168.1.20:8554/live --imgsz 960 --sensor-id YOUR_SENSOR_UUID

Keys in the window:  q = quit,  s = save a screenshot
"""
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
import requests
from ultralytics import YOLO

COLORS = {"airplane": (255, 0, 0), "bird": (0, 160, 255), "drone": (255, 0, 255), "helicopter": (0, 200, 0)}  # BGR


def parse_args():
    p = argparse.ArgumentParser(description="Real-time detection with a trained YOLO model")
    p.add_argument("--weights", default="best.pt", help="trained model file (best.pt)")
    p.add_argument("--source", default="0", help="0 = webcam, or a video file, or an http/rtsp stream URL")
    p.add_argument("--imgsz", type=int, default=640, help="inference size (640 = fastest, 960 = better for small objects)")
    p.add_argument("--conf", type=float, default=0.35, help="minimum confidence to show a box")
    p.add_argument("--classes", default="", help="only show these classes, e.g. 'drone' or 'drone,bird' (default: all)")
    p.add_argument("--alert", default="drone", help="class that triggers the red alert banner")
    p.add_argument("--min-frames", type=int, default=3,
                   help="alert only after the class is seen in this many of the last 5 frames (fewer false alarms)")
    p.add_argument("--device", default=None, help="'0' for GPU, 'cpu', or 'mps' (Mac). Default: auto")
    p.add_argument("--no-track", action="store_true", help="plain detection instead of tracking (slightly faster)")
    p.add_argument("--save", default="", help="save the annotated video to this .mp4 file")
    p.add_argument("--log", default="", help="save every detection to this .csv file")
    p.add_argument("--no-show", action="store_true", help="don't open a window (e.g. on a server)")
    p.add_argument("--max-frames", type=int, default=0, help="stop after this many frames (0 = run until stopped)")
    # Backend connection settings for sending YOLO observations to FastAPI.
    p.add_argument("--backend-url", default=os.getenv("BACKEND_URL", "http://127.0.0.1:8000"),
                   help="FastAPI backend base URL")
    p.add_argument("--sensor-id", default=os.getenv("CAMERA_SENSOR_ID", ""),
                   help="UUID of the camera sensor row in Supabase")
    p.add_argument("--post-interval", type=float, default=0.20,
                   help="minimum seconds between backend observation submissions")
    p.add_argument("--no-backend", action="store_true",
                   help="run YOLO locally without sending observations to FastAPI")
    return p.parse_args()


def open_source(src):
    cap = cv2.VideoCapture(int(src) if src.isdigit() else src)
    if src.isdigit():                                    # ask webcams for HD; ignored if not supported
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    return cap


# Send observations in a background thread so network requests do not reduce YOLO FPS.
class BackendObservationSender:
    def __init__(self, backend_url, sensor_id, post_interval):
        self.endpoint = f"{backend_url.rstrip('/')}/api/v1/visual-observations"
        self.sensor_id = sensor_id
        self.post_interval = post_interval
        self.items = queue.Queue(maxsize=200)
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.last_post = 0.0
        self.connected = None
        self.thread.start()

    def submit(self, observation):
        try:
            self.items.put_nowait(observation)
        except queue.Full:
            print("Backend queue full; dropping visual observation")

    def _run(self):
        while not self.stop_event.is_set() or not self.items.empty():
            try:
                observation = self.items.get(timeout=0.25)
            except queue.Empty:
                continue

            wait = self.post_interval - (time.time() - self.last_post)
            if wait > 0:
                time.sleep(wait)

            try:
                response = requests.post(self.endpoint, json=observation, timeout=3)
                response.raise_for_status()
                self.last_post = time.time()
                if self.connected is not True:
                    print("Backend connected; YOLO visual observations are being stored")
                self.connected = True
            except requests.RequestException as exc:
                if self.connected is not False:
                    print(f"Backend unavailable for visual observations: {exc}")
                self.connected = False
            finally:
                self.items.task_done()

    def close(self):
        self.stop_event.set()
        self.thread.join(timeout=5)


def main():
    a = parse_args()
    model = YOLO(a.weights)
    names = model.names                                  # {0: 'airplane', 1: 'bird', ...}
    keep = None
    if a.classes:
        wanted = {c.strip().lower() for c in a.classes.split(",")}
        keep = [i for i, n in names.items() if n in wanted]
        print("showing only:", [names[i] for i in keep])

    is_stream = a.source.isdigit() or a.source.startswith(("http", "rtsp"))
    cap = open_source(a.source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open source: {a.source}")
    print(f"source: {a.source} | model: {a.weights} | imgsz {a.imgsz} | conf {a.conf}")

    sender = None
    if not a.no_backend:
        if not a.sensor_id:
            raise SystemExit("Provide --sensor-id or set CAMERA_SENSOR_ID, or use --no-backend")
        sender = BackendObservationSender(a.backend_url, a.sensor_id, a.post_interval)
        print(f"backend: {a.backend_url} | visual endpoint: {sender.endpoint}")

    writer, log_f, log_w = None, None, None
    if a.log:
        log_f = open(a.log, "w", newline="")
        log_w = csv.writer(log_f)
        log_w.writerow(["time", "frame", "class", "conf", "track_id", "x1", "y1", "x2", "y2"])

    recent = deque(maxlen=5)                              # was the alert class seen in each of the last 5 frames?
    fps_hist = deque(maxlen=30)
    frame_i, fails = 0, 0
    t_start = time.time()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                if is_stream and fails < 50:                  # live streams drop frames: wait and retry
                    fails += 1; time.sleep(0.1)
                    if fails % 10 == 0:
                        cap.release(); cap = open_source(a.source)
                    continue
                break                                         # end of a video file
            fails = 0
            t0 = time.time()

            if a.no_track:
                r = model.predict(frame, imgsz=a.imgsz, conf=a.conf, classes=keep, device=a.device, verbose=False)[0]
            else:
                r = model.track(frame, imgsz=a.imgsz, conf=a.conf, classes=keep, device=a.device,
                                persist=True, tracker="bytetrack.yaml", verbose=False)[0]

            ids = r.boxes.id.int().tolist() if r.boxes.id is not None else [None] * len(r.boxes)
            counts = Counter()
            for c, b, s, tid in zip(r.boxes.cls.int().tolist(), r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), ids):
                name = names[c]; counts[name] += 1
                x1, y1, x2, y2 = map(int, b)
                col = COLORS.get(name, (255, 255, 255))
                cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
                label = f"{name} {s:.2f}" + (f" #{tid}" if tid is not None else "")
                cv2.putText(frame, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
                if log_w:
                    log_w.writerow([round(time.time() - t_start, 3), frame_i, name, round(s, 3), tid, x1, y1, x2, y2])

                # Send normalized visual observations to FastAPI for Supabase storage.
                if sender is not None:
                    frame_height, frame_width = frame.shape[:2]
                    observation = {
                        "sensor_id": a.sensor_id,
                        "observed_at": datetime.now(timezone.utc).isoformat(),
                        "class_name": name,
                        "class_probability": float(s),
                        "visual_confidence": float(s),
                        "bbox_x": x1 / frame_width,
                        "bbox_y": y1 / frame_height,
                        "bbox_width": (x2 - x1) / frame_width,
                        "bbox_height": (y2 - y1) / frame_height,
                        "center_x": ((x1 + x2) / 2) / frame_width,
                        "center_y": ((y1 + y2) / 2) / frame_height,
                        "track_id": tid,
                        "frame_width": frame_width,
                        "frame_height": frame_height,
                        "model_version": Path(a.weights).stem,
                        "metadata": {"source": a.source, "frame_number": frame_i},
                    }
                    sender.submit(observation)

            # alert banner: only if the alert class appears in most of the last 5 frames
            recent.append(counts[a.alert] > 0)
            if sum(recent) >= a.min_frames:
                cv2.rectangle(frame, (0, 0), (frame.shape[1], 50), (0, 0, 255), -1)
                cv2.putText(frame, f"{a.alert.upper()} DETECTED", (15, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3)

            fps_hist.append(1.0 / max(time.time() - t0, 1e-6))
            info = f"FPS {sum(fps_hist) / len(fps_hist):.1f} | " + (", ".join(f"{k}: {v}" for k, v in counts.items()) or "nothing")
            cv2.putText(frame, info, (10, frame.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            if a.save:
                if writer is None:
                    fps_out = cap.get(cv2.CAP_PROP_FPS) or 20
                    writer = cv2.VideoWriter(a.save, cv2.VideoWriter_fourcc(*"mp4v"), fps_out,
                                             (frame.shape[1], frame.shape[0]))
                writer.write(frame)
            if not a.no_show:
                cv2.imshow("YOLO12 real-time detection  (q = quit, s = screenshot)", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("s"):
                    shot = f"screenshot_{frame_i:06d}.jpg"; cv2.imwrite(shot, frame); print("saved", shot)

            frame_i += 1
            if a.max_frames and frame_i >= a.max_frames:
                break
    finally:
        cap.release()
        if sender:
            sender.close()
        if writer: writer.release()
        if log_f: log_f.close()
        cv2.destroyAllWindows()
        secs = time.time() - t_start
        print(f"processed {frame_i} frames in {secs:.1f}s ({frame_i / max(secs, 1e-6):.1f} FPS overall)")
        if a.save: print("video saved:", a.save)
        if a.log: print("log saved:", a.log)


if __name__ == "__main__":
    main()