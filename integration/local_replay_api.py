"""Offline replay service for the C-UAS dashboard.

Displays recorded thermal imagery and previously computed sensor events.
No production database writes or physical control.
"""

import json
import time
import threading
import subprocess
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SESSION = "20261119_135151_drone_hover_quiet"

EVENTS_PATH = (
    ROOT / "logs/integration_preview/drone_hover_quiet_events.jsonl"
)
VIDEO_PATH = (
    ROOT / "data/raw/Nov19_Multimodal"
    / SESSION / "thermal.mkv"
)

events = [
    json.loads(line)
    for line in EVENTS_PATH.read_text(encoding="utf-8").splitlines()
    if line.strip()
]

assert len(events) == 60, "Expected 60 replay events"

# Decode FFV1 video at its original 16-bit precision.
command = [
    "ffmpeg", "-v", "error",
    "-i", str(VIDEO_PATH),
    "-fps_mode", "passthrough",
    "-f", "rawvideo",
    "-pix_fmt", "gray16le",
    "-"
]

result = subprocess.run(
    command, capture_output=True, check=True
)

frame_bytes = 160 * 120 * 2

if len(result.stdout) % frame_bytes:
    raise RuntimeError("Unexpected 16-bit frame data size")

thermal_frames = np.frombuffer(
    result.stdout, dtype="<u2"
).reshape(-1, 120, 160)

frame_count = len(thermal_frames)
assert frame_count > 0

fps = 9.0

# One consistent contrast range for the entire recording.
display_min, display_max = np.percentile(
    thermal_frames[::5], [1.0, 99.5]
)

assert display_max > display_min

print("Native thermal frames:", frame_count, flush=True)
print(
    "Display range:",
    round(float(display_min), 1),
    round(float(display_max), 1),
    flush=True
)

lock = threading.RLock()
start_time = time.monotonic()


def playback_position():
    """Return looped replay time, event index, and event."""
    elapsed = (time.monotonic() - start_time) % 30.0

    index = min(int(elapsed / 0.5), len(events) - 1)
    return elapsed, index, events[index]


def dashboard_payload(event):
    acoustic = event["acoustic"]
    thermal = event["thermal"]
    fusion = event["fusion"]

    visual = None

    if thermal["available"]:
        visual = {
            "center_x": thermal["center_x_normalized"],
            "center_y": thermal["center_y_normalized"],
            "class_name": "thermal_motion_candidate",
            "source": "thermal_motion",
            "track_id": thermal["track_id"],
            "verified_drone": False,
        }

    return {
        "source": "recorded_replay",
        "session": event["session"],
        "decision_time_sec": event["decision_time_sec"],
        "acoustic": {
            "drone_probability": acoustic["drone_probability"],
            "bearing": acoustic["accepted_azimuth_deg"],
            "track_state": acoustic["track_state"],
            "directional_cue_eligible":
                acoustic["directional_cue_eligible"],
        },
        "latest_visual_observation": visual,
        "operational_state": fusion["mode"],
        "fused_confidence": None,
        "ptz_command_authorized": False,
        "same_target_verified": False,
    }


def thermal_jpeg(elapsed, event):
    thermal = event["thermal"]

    frame_index = thermal["frame_index"]

    if frame_index is None:
        frame_index = int(elapsed * fps)

    frame_index = max(0, min(int(frame_index), frame_count - 1))

    frame16 = thermal_frames[frame_index]

    gray = np.clip(
        (frame16.astype(np.float32) - display_min)
        * (255.0 / (display_max - display_min)),
        0, 255
    ).astype(np.uint8)

    image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    image = cv2.resize(
        image, (640, 480),
        interpolation=cv2.INTER_NEAREST
    )

    if thermal["available"]:
        x = int(round(thermal["center_x_px"] * 4))
        y = int(round(thermal["center_y_px"] * 4))
        radius = 8

        cv2.rectangle(
            image,
            (max(0, x - radius), max(0, y - radius)),
            (min(639, x + radius), min(479, y + radius)),
            (0, 255, 0),
            2
        )

        cv2.putText(
            image,
            f"MOTION CANDIDATE ID {thermal['track_id']}",
            (10, 460),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45, (0, 255, 0), 1
        )

    cv2.putText(
        image,
        f"RECORDED THERMAL {elapsed:05.1f}s",
        (10, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55, (0, 220, 255), 1
    )

    success, encoded = cv2.imencode(
        ".jpg", image,
        [cv2.IMWRITE_JPEG_QUALITY, 85]
    )

    if not success:
        raise RuntimeError("JPEG encoding failed")

    return encoded.tobytes()



class Handler(BaseHTTPRequestHandler):
    def send_data(self, data, mime, status=200):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def send_json(self, value, status=200):
        self.send_data(
            json.dumps(value).encode("utf-8"),
            "application/json", status
        )

    def do_GET(self):
        path = urlparse(self.path).path
        elapsed, index, event = playback_position()
        payload = dashboard_payload(event)

        if path == "/api/v1/camera/frame":
            try:
                image = thermal_jpeg(elapsed, event)
                self.send_data(image, "image/jpeg")
            except Exception as exc:
                self.send_json({"error": str(exc)}, 500)

        elif path == "/api/v1/dashboard/summary":
            self.send_json(payload)

        elif path == "/api/v1/system/status":
            self.send_json({
                "status": "SIMULATED",
                "source": "recorded_replay",
                "summary": payload,
                "camera": "SIMULATED",
                "visual": "SIMULATED",
                "acoustic": "SIMULATED",
                "fusion": "SIMULATED",
            })

        elif path == "/api/v1/system/sensors":
            self.send_json([
                {"name": name, "status": "SIMULATED"}
                for name in (
                    "camera", "visual", "acoustic", "fusion"
                )
            ])

        elif path == "/api/v1/alerts/active":
            self.send_json([])

        elif path == "/demo/status":
            self.send_json({
                "current_event": index + 1,
                "total_events": len(events),
                "playback_time_sec": round(elapsed, 2),
                "fusion_mode": event["fusion"]["mode"],
                "camera_frame_available": True,
            })

        else:
            self.send_json({"detail": "Not found"}, 404)

    def do_POST(self):
        global start_time

        if urlparse(self.path).path != "/demo/next":
            self.send_json({"detail": "Not found"}, 404)
            return

        _, index, _ = playback_position()
        next_index = (index + 1) % len(events)

        with lock:
            start_time = time.monotonic() - next_index * 0.5

        self.send_json({
            "current_event": next_index + 1,
            "total_events": len(events),
        })


if __name__ == "__main__":
    server = ThreadingHTTPServer(
        ("127.0.0.1", 8765), Handler
    )

    print("===== CHECKPOINT 10.21 =====", flush=True)
    print("Events:", len(events), flush=True)
    print("Thermal frames:", frame_count, flush=True)
    print("Frame rate:", fps, flush=True)
    print("Auto playback: ENABLED (30-second loop)", flush=True)
    print("Local API: http://127.0.0.1:8765", flush=True)
    print("No Supabase or physical control", flush=True)

    try:
        server.serve_forever()
    finally:
        server.server_close()
