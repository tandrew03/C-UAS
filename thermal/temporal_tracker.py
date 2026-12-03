"""Experimental multi-frame thermal candidate tracker.

Offline diagnostic only. Tracks are NOT verified drone detections.
Frame index is used until video PTS alignment is resolved.
"""

from pathlib import Path
import csv
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path("data/raw/Nov19_Multimodal")
OUT = Path("logs/thermal_tracking")
OUT.mkdir(parents=True, exist_ok=True)

W, H = 160, 120
MAX_STEP = 12.0
MAX_MISSES = 3
CONFIRM_HITS = 3
MIN_MOVEMENT = 2.0

SESSIONS = {
    "drone": "20261119_135543_drone_retreating",
    "background": "20261119_135943_background_noise_only",
}
THRESHOLDS = (40, 60)
PREVIEW_FRAMES = (10, 45, 80, 115, 151, 186, 221, 257)


def load_frames(path):
    result = subprocess.run(
        [
            "ffmpeg", "-v", "error",
            "-i", str(path),
            "-fps_mode", "passthrough",
            "-f", "rawvideo",
            "-pix_fmt", "gray16le",
            "pipe:1",
        ],
        capture_output=True,
        check=True,
    )
    data = np.frombuffer(result.stdout, dtype="<u2")
    assert data.size % (W * H) == 0
    return data.reshape(-1, H, W).astype(np.float32)


def normalize(frame):
    lo, hi = np.percentile(frame, [1, 99])
    if hi <= lo:
        return np.zeros((H, W), dtype=np.uint8)
    return np.clip(
        (frame - lo) * 255 / (hi - lo), 0, 255
    ).astype(np.uint8)


def prepare(frames):
    medians = np.median(frames, axis=(1, 2))
    corrected = frames - (
        medians - np.median(medians)
    )[:, None, None]
    background = np.median(corrected, axis=0)
    return corrected - background


def candidates_from_residual(residual, threshold):
    mask = (residual > threshold).astype(np.uint8)

    n, labels, stats, centers = (
        cv2.connectedComponentsWithStats(
            mask, connectivity=8
        )
    )

    candidates = []
    for component in range(1, n):
        x, y, w, h, area = stats[component]
        x, y, w, h, area = map(int, (x, y, w, h, area))

        # Small compact/short-elongated thermal signatures.
        # These are provisional, not optimized thresholds.
        if not (2 <= area <= 35):
            continue
        if w > 12 or h > 7:
            continue

        cx, cy = map(float, centers[component])

        candidates.append({
            "x": cx,
            "y": cy,
            "box": (x, y, w, h),
            "area": area,
        })

    return candidates


class Track:
    def __init__(self, track_id, detection, frame):
        self.id = track_id
        self.x = detection["x"]
        self.y = detection["y"]
        self.first = frame
        self.last = frame
        self.hits = 1
        self.misses = 0
        self.history = [(self.x, self.y)]
        self.confirmed = False

    def update(self, detection, frame):
        self.x = detection["x"]
        self.y = detection["y"]
        self.last = frame
        self.hits += 1
        self.misses = 0
        self.history.append((self.x, self.y))

        # Require persistence AND evidence of position change.
        # This reduces stationary edge/noise tracks.
        recent = np.asarray(self.history[-8:])
        displacement = np.linalg.norm(
            recent - recent[0], axis=1
        ).max()

        if (
            self.hits >= CONFIRM_HITS
            and displacement >= MIN_MOVEMENT
        ):
            self.confirmed = True


def run_tracker(frames, threshold, session, label):
    residuals = prepare(frames)

    active = []
    finished = []
    events = []
    next_id = 1
    total_candidates = 0
    frames_with_candidates = 0
    preview = {}

    for frame_idx, residual in enumerate(residuals):
        detections = candidates_from_residual(
            residual, threshold
        )

        total_candidates += len(detections)
        frames_with_candidates += int(bool(detections))

        # Greedy one-to-one nearest-neighbor association.
        possible = []

        for ti, track in enumerate(active):
            for di, detection in enumerate(detections):
                distance = np.hypot(
                    track.x - detection["x"],
                    track.y - detection["y"],
                )
                if distance <= MAX_STEP:
                    possible.append((distance, ti, di))

        used_tracks = set()
        used_detections = set()

        for _, ti, di in sorted(possible):
            if ti in used_tracks or di in used_detections:
                continue
            active[ti].update(detections[di], frame_idx)
            used_tracks.add(ti)
            used_detections.add(di)

        for ti, track in enumerate(active):
            if ti not in used_tracks:
                track.misses += 1

        for di, detection in enumerate(detections):
            if di in used_detections:
                continue

            track = Track(next_id, detection, frame_idx)
            next_id += 1
            active.append(track)

        # Output confirmed, updated observations only.
        for track in active:
            if track.confirmed and track.last == frame_idx:
                events.append({
                    "session": session,
                    "label": label,
                    "threshold": threshold,
                    "frame_index": frame_idx,
                    "track_id": track.id,
                    "center_x": round(track.x, 3),
                    "center_y": round(track.y, 3),
                    "state": "TRACKING",
                    "source": "thermal_motion",
                })

        if frame_idx in PREVIEW_FRAMES:
            preview[frame_idx] = [
                (t.id, t.x, t.y, t.confirmed)
                for t in active
                if t.last == frame_idx
            ]

        survivors = []
        for track in active:
            if track.misses > MAX_MISSES:
                finished.append(track)
            else:
                survivors.append(track)
        active = survivors

    finished.extend(active)
    confirmed = [t for t in finished if t.confirmed]

    out_csv = OUT / f"{label}_t{threshold}_tracks.csv"

    with out_csv.open("w", newline="") as f:
        fields = [
            "session", "label", "threshold", "frame_index",
            "track_id", "center_x", "center_y", "state", "source"
        ]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(events)

    # Visualize eight sample frames with candidate track centers.
    scale = 3
    tw, th = W * scale, H * scale + 24
    sheet = Image.new("RGB", (tw * 4, th * 2), (15, 15, 15))
    sheet_draw = ImageDraw.Draw(sheet)

    for i, frame_idx in enumerate(PREVIEW_FRAMES):
        if frame_idx >= len(frames):
            continue

        image = Image.fromarray(
            normalize(frames[frame_idx])
        ).convert("RGB").resize(
            (W * scale, H * scale),
            Image.Resampling.NEAREST
        )
        draw = ImageDraw.Draw(image)

        observations = preview.get(frame_idx, [])
        for tid, x, y, is_confirmed in observations:
            px, py = x * scale, y * scale
            color = (
                (0, 255, 80) if is_confirmed
                else (255, 190, 0)
            )
            draw.ellipse(
                (px - 6, py - 6, px + 6, py + 6),
                outline=color, width=2
            )
            if is_confirmed:
                draw.text(
                    (px + 7, py - 12),
                    f"ID{tid}",
                    fill=color
                )

        r, c = divmod(i, 4)
        sx, sy = c * tw, r * th
        sheet.paste(image, (sx, sy + 24))
        sheet_draw.text(
            (sx + 5, sy + 5),
            f"Frame {frame_idx} | confirmed: "
            f"{sum(v[3] for v in observations)}",
            fill="white",
        )

    image_path = OUT / f"{label}_t{threshold}_sheet.png"
    sheet.save(image_path)

    confirmed_ids = {t.id for t in confirmed}
    confirmed_frames = len({
        e["frame_index"] for e in events
    })

    print(f"\n===== {label.upper()} | THRESHOLD {threshold} =====")
    print("Decoded frames:", len(frames))
    print("Candidate components:", total_candidates)
    print("Frames with candidates:", frames_with_candidates)
    print("Confirmed track IDs:", len(confirmed_ids))
    print("Frames with confirmed track:", confirmed_frames)
    print(
        "Longest confirmed track (hits):",
        max((t.hits for t in confirmed), default=0)
    )
    print("Track observations:", len(events))
    print("CSV:", out_csv)
    print("Annotated sheet:", image_path)

    return {
        "label": label,
        "threshold": threshold,
        "confirmed_tracks": len(confirmed_ids),
        "confirmed_frames": confirmed_frames,
    }


def main():
    print("===== CHECKPOINT 9.2.1: THERMAL TRACKER =====")
    results = []

    for label, session in SESSIONS.items():
        frames = load_frames(ROOT / session / "thermal.mkv")

        for threshold in THRESHOLDS:
            results.append(
                run_tracker(frames, threshold, session, label)
            )

    print("\n===== COMPARISON =====")
    print("Label | Threshold | Confirmed tracks | Confirmed frames")
    for r in results:
        print(
            f"{r['label']:10} | "
            f"{r['threshold']:9} | "
            f"{r['confirmed_tracks']:16} | "
            f"{r['confirmed_frames']:16}"
        )

    print("\nPASS: Experimental thermal tracking replay complete")
    print("NOTE: Confirmed tracks are NOT verified drone detections.")


if __name__ == "__main__":
    main()
