"""Compare thermal candidate extraction thresholds and edge masking."""

from pathlib import Path
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path("data/raw/Nov19_Multimodal")
OUT = Path("logs/thermal_candidates/sensitivity")
OUT.mkdir(parents=True, exist_ok=True)

W, H = 160, 120

SESSIONS = {
    "DRONE": "20261119_135543_drone_retreating",
    "BACKGROUND": "20261119_135943_background_noise_only",
}

THRESHOLDS = [20, 40, 60, 100]
EDGE_MODES = [False, True]

# Frame indexes used in our earlier motion diagnostic.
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

    pixels = np.frombuffer(result.stdout, dtype="<u2")
    assert pixels.size % (W * H) == 0

    return pixels.reshape(-1, H, W).astype(np.float32)


def stretch(frame):
    lo, hi = np.percentile(frame, [1, 99])
    if hi <= lo:
        return np.zeros((H, W), np.uint8)

    return np.clip(
        (frame - lo) * 255 / (hi - lo),
        0, 255
    ).astype(np.uint8)


def prepare(frames):
    medians = np.median(frames, axis=(1, 2))
    corrected = frames - (
        medians - np.median(medians)
    )[:, None, None]

    background = np.median(corrected, axis=0)
    residuals = corrected - background

    bg8 = stretch(background)
    edges = cv2.Canny(bg8, 65, 130)

    edge_mask = cv2.dilate(
        edges, np.ones((3, 3), np.uint8)
    ) > 0

    return residuals, edge_mask


def find_candidates(residual, threshold, edge_mask=None):
    mask = (residual > threshold).astype(np.uint8)

    if edge_mask is not None:
        mask[edge_mask] = 0

    n, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            mask, connectivity=8
        )
    )

    candidates = []

    for component in range(1, n):
        x, y, w, h, area = stats[component]

        if not (1 <= area <= 60):
            continue

        cx, cy = centroids[component]

        candidates.append((
            int(x), int(y), int(w), int(h),
            int(area), float(cx), float(cy)
        ))

    return candidates


def make_preview(frames, residuals, edges, name, threshold, use_edges):
    scale = 3
    tile_w, tile_h = W * scale, H * scale + 25

    sheet = Image.new(
        "RGB",
        (tile_w * 4, tile_h * 2),
        (18, 18, 18)
    )
    draw = ImageDraw.Draw(sheet)

    for i, index in enumerate(INSPECT):
        if index >= len(frames):
            continue

        mask = edges if use_edges else None
        candidates = find_candidates(
            residuals[index], threshold, mask
        )

        image = Image.fromarray(
            stretch(frames[index])
        ).convert("RGB")

        image = image.resize(
            (W * scale, H * scale),
            Image.Resampling.NEAREST
        )

        box_draw = ImageDraw.Draw(image)

        for x, y, w, h, area, cx, cy in candidates:
            box_draw.rectangle(
                (
                    x * scale, y * scale,
                    (x + w) * scale, (y + h) * scale
                ),
                outline=(255, 200, 0),
                width=2
            )

        row, col = divmod(i, 4)
        x0, y0 = col * tile_w, row * tile_h

        sheet.paste(image, (x0, y0 + 25))

        draw.text(
            (x0 + 5, y0 + 5),
            f"Frame {index} | {len(candidates)} candidates",
            fill="white"
        )

    suffix = "edges_on" if use_edges else "edges_off"
    path = OUT / f"{name}_t{threshold}_{suffix}.png"
    sheet.save(path)
    return path


def main():
    print("===== CHECKPOINT 9.1.11: SENSITIVITY ANALYSIS =====")

    for label, name in SESSIONS.items():
        frames = load_frames(ROOT / name / "thermal.mkv")
        residuals, edges = prepare(frames)

        print(f"\n===== {label}: {name} =====")
        print("Decoded frames:", len(frames))
        print("Pixels excluded by edge mask:", int(edges.sum()))
        print(
            f"{'Threshold':>9} | {'Edge mask':>9} | "
            f"{'Components':>10} | {'Active frames':>13} | "
            f"{'Avg/frame':>9}"
        )
        print("-" * 68)

        for threshold in THRESHOLDS:
            for use_edges in EDGE_MODES:
                counts = []

                for residual in residuals:
                    candidates = find_candidates(
                        residual,
                        threshold,
                        edges if use_edges else None
                    )
                    counts.append(len(candidates))

                counts = np.asarray(counts)
                total = int(counts.sum())
                active = int(np.sum(counts > 0))

                print(
                    f"{threshold:9d} | "
                    f"{str(use_edges):>9} | "
                    f"{total:10d} | "
                    f"{active:8d}/{len(frames):<4d} | "
                    f"{counts.mean():9.2f}"
                )

        # Compare two less restrictive configurations visually.
        for threshold, use_edges in [
            (40, False),
            (60, True),
        ]:
            path = make_preview(
                frames, residuals, edges,
                name, threshold, use_edges
            )
            print("Preview:", path)

    print("\nPASS: Candidate sensitivity analysis complete")


if __name__ == "__main__":
    main()
