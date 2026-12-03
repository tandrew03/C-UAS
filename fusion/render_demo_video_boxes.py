"""Render an offline C-UAS multimodal demo video.

Thermal frame timestamps are preserved for annotation lookup.
Video playback uses nominal 9 FPS, so gaps in capture timestamps
are not reproduced as exact playback durations.

All tracks are unverified motion candidates.
No physical PTZ commands are issued.
"""

from pathlib import Path
from collections import defaultdict
from bisect import bisect_right
import csv
import json
import subprocess

import cv2
import numpy as np

SESSION = "20261119_135447_drone_hover_with_noise"
LABEL = "drone_hover_with_noise"

ROOT = Path("data/raw/Nov19_Multimodal")
OUT = Path("logs/multimodal_demo")
OUT.mkdir(parents=True, exist_ok=True)

VIDEO = ROOT / SESSION / "thermal.mkv"
THERMAL_CSV = (
    Path("logs/thermal_tracking_pts")
    / f"{LABEL}_t60_tracks.csv"
)
ACOUSTIC_JSONL = (
    Path("logs/nov19_acoustic_events")
    / f"{SESSION}.jsonl"
)
FUSION_CSV = (
    Path("logs/multimodal_replay_window_end")
    / f"{SESSION}.csv"
)
MANIFEST = Path("logs/multimodal_sync_manifest.json")

W, H = 160, 120
SCALE = 3
PANEL_W = 480
PANEL_H = 400
FPS = 9

manifest = next(
    item for item in json.loads(MANIFEST.read_text())
    if item["session"] == SESSION
)

pts = manifest["thermal_frame_pts_sec"]
offset = manifest["logged_thermal_minus_acoustic_ms"] / 1000.0

def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))

tracks = defaultdict(list)

for row in read_csv(THERMAL_CSV):
    tracks[int(row["frame_index"])].append(row)

with ACOUSTIC_JSONL.open() as f:
    acoustic = [
        json.loads(line)
        for line in f if line.strip()
    ]

fusion = read_csv(FUSION_CSV)

assert len(acoustic) == len(fusion) == 60

fusion_times = [
    float(row["decision_time_sec"])
    for row in fusion
]

def decode():
    command = [
        "ffmpeg", "-v", "error",
        "-i", str(VIDEO),
        "-fps_mode", "passthrough",
        "-f", "rawvideo",
        "-pix_fmt", "gray16le",
        "pipe:1",
    ]
    raw = subprocess.run(
        command, capture_output=True, check=True
    ).stdout

    arr = np.frombuffer(raw, dtype="<u2")
    assert arr.size % (W * H) == 0

    frames = arr.reshape(-1, H, W)
    assert len(frames) == len(pts), (
        len(frames), len(pts)
    )
    return frames

def put(canvas, text, x, y, scale=0.6, color=(240,240,240)):
    cv2.putText(
        canvas, text, (x,y),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale, color, 1, cv2.LINE_AA
    )

def draw(frame, frame_idx, thermal_time):
    canvas = np.full(
        (PANEL_H, PANEL_W * 2, 3),
        22, dtype=np.uint8
    )

    # Per-frame display contrast normalization.
    lo, hi = np.percentile(frame, [1,99])
    display = np.clip(
        (frame.astype(np.float32)-lo)
        * 255 / max(hi-lo, 1),
        0,255
    ).astype(np.uint8)

    display = cv2.cvtColor(
        display, cv2.COLOR_GRAY2BGR
    )
    display = cv2.resize(
        display, (W*SCALE,H*SCALE),
        interpolation=cv2.INTER_NEAREST
    )

    canvas[40:400, 0:480] = display

    put(canvas, "THERMAL 160x120 | MOTION TRACKS", 10, 27, 0.56)
    put(
        canvas,
        f"Frame {frame_idx} | PTS {thermal_time:.3f}s",
        490, 27, 0.55
    )

    # Draw small boxes around motion-track observations.
    # These are experimental candidates, not verified drones.
    candidate_count = len(tracks.get(frame_idx, []))

    for row in tracks.get(frame_idx, []):
        x = int(round(float(row["center_x"]) * SCALE))
        y = int(round(float(row["center_y"]) * SCALE)) + 40

        box_size = 8

        cv2.rectangle(
            canvas,
            (max(0, x-box_size), max(40, y-box_size)),
            (min(479, x+box_size), min(399, y+box_size)),
            (60, 230, 80),
            2
        )

        put(
            canvas,
            f"ID{row['track_id']}",
            min(x + 10, 420),
            max(y - 10, 55),
            0.36,
            (60, 230, 80)
        )

    put(
        canvas,
        f"Motion-track candidates: {candidate_count}",
        10, 390, 0.42, (240, 230, 180)
    )

    # Acoustic measurements refer to the most recent completed
    # half-second window. The fusion decision is also sampled
    # from that earlier acoustic checkpoint.
    idx = bisect_right(fusion_times, thermal_time) - 1

    if idx < 0:
        a = {
            "drone_probability": 0.0,
            "track_state": "NO COMPLETED WINDOW",
            "azimuth_deg": None,
            "acoustic_cue_eligible": False,
        }
        mode = "HOLD"
        completed_time = "None yet"
    else:
        a = acoustic[idx]
        mode = fusion[idx]["mode"]
        completed_time = f"{fusion_times[idx]:.2f}s"

    p = float(a["drone_probability"])

    put(canvas, "ACOUSTIC + MULTIMODAL STATUS", 490, 70, 0.62)
    put(
        canvas,
        f"Last completed replay: {completed_time}",
        490, 105, 0.48
    )
    put(canvas, f"P(drone): {p:.3f}", 490, 140, 0.72)

    cv2.rectangle(
        canvas, (490,155), (925,177),
        (75,75,75), -1
    )
    cv2.rectangle(
        canvas, (490,155),
        (490+round(435*p),177),
        (50,185,235), -1
    )

    put(
        canvas,
        f"Acoustic state: {a['track_state']}",
        490, 208, 0.53
    )
    put(
        canvas,
        "Acoustic cue eligible: "
        + ("YES" if a["acoustic_cue_eligible"] else "NO"),
        490, 228, 0.46
    )

    bearing = (
        f"{a['azimuth_deg']:.1f} deg"
        if a["azimuth_deg"] is not None
        else "Unavailable"
    )
    put(
        canvas,
        f"Array-local bearing: {bearing}",
        490, 252, 0.50
    )

    names = {
        "BOTH_UNCALIBRATED": "BOTH AVAILABLE",
        "ACOUSTIC_ONLY": "ACOUSTIC ONLY",
        "THERMAL_ONLY": "THERMAL ONLY",
        "HOLD": "HOLD",
    }
    put(
        canvas,
        f"Replay snapshot: {names.get(mode,mode)}",
        490, 290, 0.68, (100,225,225)
    )

    put(
        canvas,
        "Thermal candidates are not verified drones",
        490, 330, 0.45
    )
    put(
        canvas,
        "Offline thermal processing | No PTZ commands",
        490, 355, 0.45
    )
    put(
        canvas,
        "Provisional sync | No target association",
        490, 380, 0.43
    )

    return canvas

frames = decode()
output_path = OUT / f"{LABEL}_multimodal_demo_boxes.mp4"

command = [
    "ffmpeg", "-y", "-v", "error",
    "-f", "rawvideo",
    "-pix_fmt", "bgr24",
    "-s", f"{PANEL_W*2}x{PANEL_H}",
    "-r", str(FPS),
    "-i", "pipe:0",
    "-an",
    "-c:v", "libx264",
    "-preset", "fast",
    "-crf", "20",
    "-pix_fmt", "yuv420p",
    str(output_path),
]

print("===== CHECKPOINT 9.5.2: DEMO VIDEO =====", flush=True)
print("Input frames:", len(frames), flush=True)
print("FPS for visualization:", FPS, flush=True)

process = subprocess.Popen(
    command,
    stdin=subprocess.PIPE,
    stderr=subprocess.PIPE,
)

try:
    for i, frame in enumerate(frames):
        t = float(pts[i]) + offset
        image = draw(frame, i, t)
        process.stdin.write(image.tobytes())
    process.stdin.close()
    error = process.stderr.read().decode(errors="replace")
    status = process.wait()
except Exception:
    process.kill()
    process.wait()
    raise

if status != 0:
    raise RuntimeError(
        f"FFmpeg video encoding failed: {error}"
    )

assert output_path.exists()
assert output_path.stat().st_size > 0

print("Output:", output_path)
print("Size (MB):", round(
    output_path.stat().st_size / 1e6, 2
))
print("PASS: Annotated multimodal demonstration video created")
print("NOTE: Nominal 9 FPS playback; PTS annotations retained.")
