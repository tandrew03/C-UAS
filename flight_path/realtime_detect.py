"""
Real-time airplane / bird / drone / helicopter detection with a trained YOLO12 model,
plus drone PATH PREDICTION (LSTM from the notebook, or Kalman) and CAMERA AIMING.
     (LSTM path prediction)

Keys in the window:  q = quit,  s = save a screenshot
"""
import argparse
import csv
import time
from collections import Counter, deque

import cv2
import numpy as np
from ultralytics import YOLO

COLORS = {"airplane": (255, 0, 0), "bird": (0, 160, 255), "drone": (255, 0, 255), "helicopter": (0, 200, 0)}  # BGR
TRAIL_COL, PRED_COL, AIM_COL = (0, 255, 255), (255, 255, 0), (255, 255, 255)


# --------------------------------------------------------------------------------------
# Path prediction: Kalman filter with a constant-velocity model, in image pixels.
# State = [x, y, vx, vy]. It smooths noisy detections, estimates speed and direction,
# predicts future positions, and keeps predicting for a short time if the drone is missed.
# --------------------------------------------------------------------------------------
class PathPredictor:
    def __init__(self, accel_noise=300.0):
        self.q = accel_noise            # how quickly the drone may change speed (pixels/s^2); higher = reacts faster
        self.x = None                   # state [x, y, vx, vy]
        self.P = None                   # uncertainty
        self.t = None                   # time of the current state (s)

    def reset(self):
        self.x = self.P = self.t = None

    @property
    def active(self):
        return self.x is not None

    def _propagate(self, dt):
        F = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], float)
        G = np.array([[dt * dt / 2, 0], [0, dt * dt / 2], [dt, 0], [0, dt]], float)
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + (G @ G.T) * self.q ** 2

    def update(self, cx, cy, t, meas_std=4.0):
        """Feed one measured centre (pixels) at time t (seconds)."""
        z = np.array([cx, cy], float)
        R = np.eye(2) * meas_std ** 2
        if self.x is None:
            self.x = np.array([cx, cy, 0.0, 0.0])
            self.P = np.diag([meas_std ** 2, meas_std ** 2, 200.0 ** 2, 200.0 ** 2])
            self.t = t
            return
        self._propagate(max(t - self.t, 1e-3))
        self.t = t
        H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], float)
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (z - H @ self.x)
        self.P = (np.eye(4) - K @ H) @ self.P

    def position_at(self, t):
        """Predicted (x, y) at a future time t."""
        dt = t - self.t
        return self.x[0] + self.x[2] * dt, self.x[1] + self.x[3] * dt

    def future_path(self, t_now, horizon, n=10):
        """n predicted points from now to now + horizon seconds."""
        return [self.position_at(t_now + horizon * k / n) for k in range(1, n + 1)]

    @property
    def velocity(self):
        return float(self.x[2]), float(self.x[3])


# --------------------------------------------------------------------------------------
# LSTM path prediction: the network trained in the notebook (Section 9, path_lstm.pt).
# It was trained on 640-px-wide Halmstad frames with one position every 0.1 s, so live
# positions are resampled to 0.1 s steps and rescaled to 640 px width before going in.
# The Kalman filter still runs underneath: it smooths detections and fills short gaps,
# and it is used while the LSTM collects its first second of history.
# --------------------------------------------------------------------------------------
class LSTMPredictor:
    def __init__(self, weights, past=10, step=0.1, scale=50.0, train_width=640):
        import torch
        import torch.nn as nn
        self.torch = torch
        sd = torch.load(weights, map_location="cpu")
        hidden = sd["lstm.weight_hh_l0"].shape[1]
        layers = sum(1 for k in sd if k.startswith("lstm.weight_ih_l"))
        self.F = sd["head.2.weight"].shape[0] // 2

        class PathLSTM(nn.Module):                     # same network as in the notebook
            def __init__(s):
                super().__init__()
                s.lstm = nn.LSTM(2, hidden, layers, batch_first=True, dropout=0.1 if layers > 1 else 0.0)
                s.head = nn.Sequential(nn.Linear(hidden, 128), nn.ReLU(), nn.Linear(128, self.F * 2))
            def forward(s, x):
                out, _ = s.lstm(x)
                return s.head(out[:, -1]).view(-1, self.F, 2)

        self.net = PathLSTM(); self.net.load_state_dict(sd); self.net.eval()
        self.past, self.step, self.scale, self.train_width = past, step, scale, train_width
        self.hist = deque(maxlen=past)                 # (t, x, y) every `step` seconds
        self.next_t = None

    def reset(self):
        self.hist.clear(); self.next_t = None

    @property
    def ready(self):
        return len(self.hist) == self.past

    def sample(self, kalman, t_now):
        """Add Kalman-smoothed positions at exact 0.1 s steps up to t_now (works at any camera fps)."""
        if self.next_t is None:
            self.next_t = t_now
        if t_now - self.next_t > self.past * self.step:   # long pause (e.g. very slow frame): restart history
            self.hist.clear(); self.next_t = t_now
        while self.next_t <= t_now + 1e-9:
            x, y = kalman.position_at(self.next_t)
            self.hist.append((self.next_t, x, y))
            self.next_t += self.step

    def predict(self, frame_w):
        """Returns (times, Fx2 pixel positions) of the predicted future path."""
        k = self.train_width / frame_w                 # live pixels -> training pixels
        h = np.array(self.hist, float)
        pts = h[:, 1:] * k
        x = self.torch.tensor(np.diff(pts, axis=0)[None] / self.scale, dtype=self.torch.float32)
        with self.torch.no_grad():
            off = self.net(x)[0].numpy() * self.scale
        fut = (pts[-1] + off) / k
        times = h[-1, 0] + self.step * np.arange(1, self.F + 1)
        return times, fut


def parse_args():
    p = argparse.ArgumentParser(description="Real-time detection + drone path prediction")
    p.add_argument("--weights", default="best.pt", help="trained model file (best.pt)")
    p.add_argument("--source", default="0", help="0 = webcam, or a video file, or an http/rtsp stream URL")
    p.add_argument("--imgsz", type=int, default=640, help="inference size (640 = fastest, 960 = better for small objects)")
    p.add_argument("--conf", type=float, default=0.35, help="minimum confidence to show a box")
    p.add_argument("--classes", default="", help="only show these classes, e.g. 'drone' or 'drone,bird' (default: all)")
    p.add_argument("--alert", default="drone", help="class to alert on, follow and predict")
    p.add_argument("--min-frames", type=int, default=3,
                   help="alert only after the class is seen in this many of the last 5 frames (fewer false alarms)")
    p.add_argument("--device", default=None, help="'0' for GPU, 'cpu', or 'mps' (Mac). Default: auto")
    p.add_argument("--no-track", action="store_true", help="plain detection instead of tracking (slightly faster)")
    # path prediction / camera aiming
    p.add_argument("--no-predict", action="store_true", help="turn off path prediction and camera aiming")
    p.add_argument("--horizon", type=float, default=1.0, help="how far ahead to draw the predicted path (seconds)")
    p.add_argument("--lead", type=float, default=0.3,
                   help="aim the camera at where the drone will be this many seconds ahead (makes up for camera lag)")
    p.add_argument("--coast", type=float, default=1.0,
                   help="keep predicting this many seconds after the drone is lost, then give up")
    p.add_argument("--accel", type=float, default=300.0,
                   help="how quickly the drone may change speed in pixels/s^2 (higher = follows sharp turns faster, but jumpier)")
    p.add_argument("--deadzone", type=float, default=0.05,
                   help="'ON TARGET' if the aim point is within this fraction of the image size from the centre")
    p.add_argument("--predictor", choices=["auto", "lstm", "kalman"], default="auto",
                   help="auto = LSTM if the --lstm file exists, otherwise Kalman")
    p.add_argument("--lstm", default="path_lstm.pt", help="LSTM weights saved by the notebook (path_prediction/path_lstm.pt)")
    p.add_argument("--lstm-past", type=int, default=10, help="history points the LSTM was trained with (notebook P)")
    p.add_argument("--lstm-step", type=float, default=0.1, help="seconds between LSTM points (notebook STEP/FPS)")
    p.add_argument("--lstm-scale", type=float, default=50.0, help="notebook SCALE")
    p.add_argument("--train-width", type=int, default=640, help="frame width of the training videos (Halmstad = 640)")
    # output
    p.add_argument("--save", default="", help="save the annotated video to this .mp4 file")
    p.add_argument("--log", default="", help="save every detection (and the prediction) to this .csv file")
    p.add_argument("--no-show", action="store_true", help="don't open a window (e.g. on a server)")
    p.add_argument("--max-frames", type=int, default=0, help="stop after this many frames (0 = run until stopped)")
    return p.parse_args()


def open_source(src):
    cap = cv2.VideoCapture(int(src) if src.isdigit() else src)
    if src.isdigit():                                    # ask webcams for HD; ignored if not supported
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    return cap


def draw_aim(frame, aim, deadzone):
    """Cross at the image centre, line to the aim point, and pan/tilt instruction. Returns (pan_px, tilt_px)."""
    h, w = frame.shape[:2]
    cx, cy = w // 2, h // 2
    cv2.drawMarker(frame, (cx, cy), AIM_COL, cv2.MARKER_CROSS, 30, 2)
    if aim is None:
        return None, None
    ax, ay = int(np.clip(aim[0], 0, w - 1)), int(np.clip(aim[1], 0, h - 1))
    pan, tilt = aim[0] - cx, aim[1] - cy                 # + pan = target is right of centre, + tilt = below
    cv2.line(frame, (cx, cy), (ax, ay), AIM_COL, 1)
    cv2.drawMarker(frame, (ax, ay), AIM_COL, cv2.MARKER_TILTED_CROSS, 18, 2)
    if abs(pan) < deadzone * w and abs(tilt) < deadzone * h:
        msg = "ON TARGET"
    else:
        parts = []
        if abs(pan) >= deadzone * w:
            parts.append(f"PAN {'RIGHT' if pan > 0 else 'LEFT'} {abs(pan):.0f}px")
        if abs(tilt) >= deadzone * h:
            parts.append(f"TILT {'DOWN' if tilt > 0 else 'UP'} {abs(tilt):.0f}px")
        msg = " | ".join(parts)
    cv2.putText(frame, msg, (10, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.8, AIM_COL, 2)
    return pan, tilt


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
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30
    print(f"source: {a.source} | model: {a.weights} | imgsz {a.imgsz} | conf {a.conf}"
          + ("" if a.no_predict else f" | predicting '{a.alert}' {a.horizon}s ahead"))

    writer, log_f, log_w = None, None, None
    if a.log:
        log_f = open(a.log, "w", newline="")
        log_w = csv.writer(log_f)
        log_w.writerow(["time", "frame", "class", "conf", "track_id", "x1", "y1", "x2", "y2",
                        "is_target", "kf_x", "kf_y", "vx", "vy", "pred_x", "pred_y", "pan_px", "tilt_px"])

    predictor = PathPredictor(a.accel)
    lstm = None
    if not a.no_predict and a.predictor in ("auto", "lstm"):
        from pathlib import Path
        if Path(a.lstm).exists():
            lstm = LSTMPredictor(a.lstm, a.lstm_past, a.lstm_step, a.lstm_scale, a.train_width)
            print(f"path predictor: LSTM ({a.lstm}), Kalman while the first {a.lstm_past * a.lstm_step:.1f}s of history fills")
        elif a.predictor == "lstm":
            raise SystemExit(f"LSTM weights not found: {a.lstm}  (download path_prediction/path_lstm.pt from Drive)")
    if lstm is None and not a.no_predict:
        print("path predictor: Kalman")
    target_id, last_seen = None, None                     # which track we follow, and when we last saw it
    trail = deque(maxlen=40)                              # recent measured centres of the target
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
            # time of this frame: real clock for live cameras, frame number / fps for video files
            t_frame = (t0 - t_start) if is_stream else frame_i / src_fps

            if a.no_track:
                r = model.predict(frame, imgsz=a.imgsz, conf=a.conf, classes=keep, device=a.device, verbose=False)[0]
            else:
                r = model.track(frame, imgsz=a.imgsz, conf=a.conf, classes=keep, device=a.device,
                                persist=True, tracker="bytetrack.yaml", verbose=False)[0]

            ids = r.boxes.id.int().tolist() if r.boxes.id is not None else [None] * len(r.boxes)
            dets = [(names[c], b, s, tid) for c, b, s, tid in
                    zip(r.boxes.cls.int().tolist(), r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), ids)]

            # ---------- choose the target to follow ----------
            target = None
            if not a.no_predict:
                cands = [d for d in dets if d[0] == a.alert]
                if cands:
                    same = [d for d in cands if target_id is not None and d[3] == target_id]
                    if same:                                           # 1) same track as before
                        target = same[0]
                    else:
                        target = None
                        if predictor.active:                           # 2) the detection closest to where we expected it
                            px, py = predictor.position_at(t_frame)
                            def dist(d):
                                b = d[1]; return np.hypot((b[0] + b[2]) / 2 - px, (b[1] + b[3]) / 2 - py)
                            best = min(cands, key=dist)
                            gate = max(80.0, 3 * max(best[1][2] - best[1][0], best[1][3] - best[1][1]))
                            if dist(best) < gate:
                                target = best                          # same drone, tracker just gave it a new id
                        if target is None:                             # 3) a new drone: most confident one, fresh path
                            target = max(cands, key=lambda d: d[2])
                            predictor.reset(); trail.clear()
                            if lstm: lstm.reset()
                    target_id = target[3]
                if target is not None:
                    x1, y1, x2, y2 = target[1]
                    tcx, tcy = (x1 + x2) / 2, (y1 + y2) / 2
                    predictor.update(tcx, tcy, t_frame, meas_std=max(3.0, 0.15 * max(x2 - x1, y2 - y1)))
                    trail.append((int(tcx), int(tcy)))
                    last_seen = t_frame
                elif predictor.active and (last_seen is None or t_frame - last_seen > a.coast):
                    predictor.reset(); trail.clear(); target_id = None  # lost for too long: give up
                    if lstm: lstm.reset()
                if lstm and predictor.active:
                    lstm.sample(predictor, t_frame)                       # 0.1 s history for the LSTM

            # ---------- draw detections ----------
            counts = Counter()
            for name, b, s, tid in dets:
                counts[name] += 1
                x1, y1, x2, y2 = map(int, b)
                col = COLORS.get(name, (255, 255, 255))
                thick = 3 if (target is not None and b is target[1]) else 2
                cv2.rectangle(frame, (x1, y1), (x2, y2), col, thick)
                label = f"{name} {s:.2f}" + (f" #{tid}" if tid is not None else "")
                cv2.putText(frame, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)

            # ---------- path prediction + camera aiming ----------
            pan = tilt = None
            kf = vel = pred_end = None
            if not a.no_predict:
                aim = None
                if predictor.active:
                    if len(trail) >= 2:
                        cv2.polylines(frame, [np.array(trail, np.int32)], False, TRAIL_COL, 2)
                    kf = predictor.position_at(t_frame)
                    vel = predictor.velocity
                    use_lstm = lstm is not None and lstm.ready
                    if use_lstm:
                        times, fut = lstm.predict(frame.shape[1])
                        in_h = (times > t_frame) & (times <= t_frame + a.horizon + 1e-6)   # future points within --horizon
                        path = [tuple(p_) for p_ in fut[in_h]] or [tuple(fut[0])]
                        lead_t = t_frame + a.lead
                        tt = np.concatenate([[t_frame], times]); xx = np.concatenate([[kf[0]], fut[:, 0]])
                        yy = np.concatenate([[kf[1]], fut[:, 1]])
                        aim = (float(np.interp(lead_t, tt, xx)), float(np.interp(lead_t, tt, yy)))
                    else:
                        path = predictor.future_path(t_frame, a.horizon, n=10)
                        aim = predictor.position_at(t_frame + a.lead)
                    pred_end = path[-1]
                    pts = [(int(kf[0]), int(kf[1]))] + [(int(x), int(y)) for x, y in path]
                    for k in range(len(pts) - 1):
                        cv2.line(frame, pts[k], pts[k + 1], PRED_COL, 2)
                    for k, p_ in enumerate(pts[1:], 1):
                        cv2.circle(frame, p_, max(2, 7 - k // 2), PRED_COL, -1)
                    lost = target is None
                    mode = "LSTM" if use_lstm else ("Kalman (LSTM warming up)" if lstm else "Kalman")
                    cv2.putText(frame, ("PREDICTED (drone not seen)  " if lost else "") +
                                f"{mode} | speed {np.hypot(*vel):.0f} px/s", (10, 115),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, PRED_COL, 2)
                pan, tilt = draw_aim(frame, aim, a.deadzone)

            if log_w:
                for name, b, s, tid in dets:
                    is_t = target is not None and b is target[1]
                    log_w.writerow([round(t_frame, 3), frame_i, name, round(s, 3), tid] + [round(v) for v in b] +
                                   [int(is_t)] + ([round(kf[0]), round(kf[1]), round(vel[0], 1), round(vel[1], 1),
                                                   round(pred_end[0]), round(pred_end[1]),
                                                   round(pan), round(tilt)] if (is_t and kf) else [""] * 8))
                if target is None and kf is not None:              # drone lost but still predicting
                    log_w.writerow([round(t_frame, 3), frame_i, a.alert, "", target_id, "", "", "", "", 1,
                                    round(kf[0]), round(kf[1]), round(vel[0], 1), round(vel[1], 1),
                                    round(pred_end[0]), round(pred_end[1]), round(pan), round(tilt)])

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
                    writer = cv2.VideoWriter(a.save, cv2.VideoWriter_fourcc(*"mp4v"), src_fps,
                                             (frame.shape[1], frame.shape[0]))
                writer.write(frame)
            if not a.no_show:
                cv2.imshow("YOLO12 detection + path prediction  (q = quit, s = screenshot)", frame)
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
        if writer: writer.release()
        if log_f: log_f.close()
        cv2.destroyAllWindows()
        secs = time.time() - t_start
        print(f"processed {frame_i} frames in {secs:.1f}s ({frame_i / max(secs, 1e-6):.1f} FPS overall)")
        if a.save: print("video saved:", a.save)
        if a.log: print("log saved:", a.log)


if __name__ == "__main__":
    main()
