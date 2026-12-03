"""Initial motion-candidate diagnostic for PureThermal videos."""

from pathlib import Path
import csv
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path("data/raw/Nov19_Multimodal")
OUT = Path("logs/thermal_candidates")
OUT.mkdir(parents=True, exist_ok=True)

W, H = 160, 120
SESSIONS = [
    "20261119_135543_drone_retreating",
    "20261119_135943_background_noise_only",
]
INSPECT = [10, 45, 80, 115, 151, 186, 221, 257]


def load_frames(video):
    result = subprocess.run(
        [
            "ffmpeg", "-v", "error",
            "-i", str(video),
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


def stretch(frame):
    low, high = np.percentile(frame, [1, 99])
    if high <= low:
        return np.zeros((H, W), dtype=np.uint8)
    return np.clip(
        (frame - low) * 255 / (high - low),
        0, 255
    ).astype(np.uint8)


def analyze(name):
    frames = load_frames(ROOT / name / "thermal.mkv")

    # Correct scene-wide intensity drift.
    medians = np.median(frames, axis=(1, 2))
    corrected = frames - (
        medians - np.median(medians)
    )[:, None, None]

    background = np.median(corrected, axis=0)

    # Suppress strong persistent background edges.
    bg8 = stretch(background)
    edges = cv2.Canny(bg8, 65, 130)
    edge_mask = cv2.dilate(
        edges, np.ones((3, 3), np.uint8)
    ) > 0

    records = []
    previews = []

    for index, frame in enumerate(corrected):
        # Positive deviations: potentially warmer moving objects.
        residual = frame - background
        mask = (residual > 100).astype(np.uint8)
        mask[edge_mask] = 0

        n, labels, stats, centroids = (
            cv2.connectedComponentsWithStats(mask, 8)
        )

        candidates = []

        for component in range(1, n):
            x, y, w, h, area = stats[component]

            if not (2 <= area <= 35):
                continue

            cx, cy = centroids[component]
            strength = float(
                residual[labels == component].max()
            )

            candidates.append((
                int(x), int(y), int(w), int(h),
                int(area), float(cx), float(cy), strength
            ))

            records.append({
                "frame": index,
                "x": int(x),
                "y": int(y),
                "width": int(w),
                "height": int(h),
                "area_px": int(area),
                "center_x": round(float(cx), 2),
                "center_y": round(float(cy), 2),
                "peak_residual": round(strength, 1),
            })

        if index in INSPECT:
            image = Image.fromarray(
                stretch(frames[index])
            ).convert("RGB").resize(
                (640, 480), Image.Resampling.NEAREST
            )
            draw = ImageDraw.Draw(image)

            for x, y, w, h, area, cx, cy, strength in candidates:
                draw.rectangle(
                    (x * 4, y * 4, (x + w) * 4, (y + h) * 4),
                    outline=(255, 200, 0),
                    width=3,
                )

            draw.text(
                (8, 8),
                f"Frame {index} | candidates {len(candidates)}",
                fill=(255, 255, 0),
            )
            previews.append(image)

    csv_path = OUT / f"{name}_candidates.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=[
                "frame", "x", "y", "width", "height",
                "area_px", "center_x", "center_y",
                "peak_residual",
            ]
        )
        writer.writeheader()
        writer.writerows(records)

    sheet = Image.new("RGB", (2560, 960))
    for i, image in enumerate(previews):
        sheet.paste(image, ((i % 4) * 640, (i // 4) * 480))

    sheet_path = OUT / f"{name}_candidate_sheet.png"
    sheet.save(sheet_path)

    active_frames = len(set(r["frame"] for r in records))

    print(f"\n===== {name} =====")
    print("Decoded frames:", len(frames))
    print("Candidate components:", len(records))
    print("Frames with candidates:", active_frames)
    print("Candidate-frame rate:", f"{active_frames/len(frames):.1%}")
    print("CSV:", csv_path)
    print("Annotated sheet:", sheet_path)


print("===== CHECKPOINT 9.1.10: MOTION CANDIDATES =====")

for session in SESSIONS:
    analyze(session)

print("\nPASS: Initial thermal candidate extraction complete")
