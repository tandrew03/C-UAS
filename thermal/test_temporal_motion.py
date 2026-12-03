"""Inspect thermal motion using raw 16-bit temporal background subtraction."""

from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path("data/raw/Nov19_Multimodal")
OUT = Path("logs/thermal_motion_diagnostic")
OUT.mkdir(parents=True, exist_ok=True)

W, H = 160, 120
SCALE = 3

SESSIONS = [
    "20261119_135543_drone_retreating",
    "20261119_135943_background_noise_only",
]


def load_frames(path):
    proc = subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-i", str(path),
            "-f", "rawvideo",
            "-pix_fmt", "gray16le",
            "pipe:1",
        ],
        capture_output=True,
        check=True,
    )

    frame_bytes = W * H * 2
    assert len(proc.stdout) % frame_bytes == 0

    frames = np.frombuffer(
        proc.stdout, dtype="<u2"
    ).reshape(-1, H, W)

    return frames.astype(np.float32)


def stretch(frame, low=1, high=99):
    a, b = np.percentile(frame, [low, high])

    if b <= a:
        return np.zeros(frame.shape, dtype=np.uint8)

    return np.clip(
        (frame - a) * 255 / (b - a),
        0, 255
    ).astype(np.uint8)


for name in SESSIONS:
    path = ROOT / name / "thermal.mkv"
    frames = load_frames(path)

    # Correct scene-wide intensity drift, preserving pixel variation.
    frame_medians = np.median(
        frames, axis=(1, 2)
    )
    reference_median = np.median(frame_medians)

    corrected = frames - (
        frame_medians - reference_median
    )[:, None, None]

    # Median image represents mostly persistent scene structure.
    background = np.median(corrected, axis=0)

    difference = np.abs(
        corrected - background[None, :, :]
    )

    # Fixed display scaling across this entire recording.
    display_scale = max(
        float(np.percentile(difference, 99.7)),
        1.0
    )

    # Eight approximately evenly spaced frames.
    indices = np.linspace(
        10, len(frames) - 11, 8
    ).astype(int)

    tile_w = W * SCALE
    tile_h = H * SCALE + 25

    # Four columns; each sample has original and difference image.
    sheet = Image.new(
        "RGB",
        (tile_w * 4, tile_h * 4),
        (18, 18, 18)
    )
    draw = ImageDraw.Draw(sheet)

    print(f"\n===== {name} =====")
    print("Decoded frames:", len(frames))
    print(
        "Global difference P99.7:",
        round(display_scale, 2)
    )

    for i, index in enumerate(indices):
        original = stretch(frames[index])

        motion = np.clip(
            difference[index] * 255 / display_scale,
            0, 255
        ).astype(np.uint8)

        for kind, image_array in (
            ("Original", original),
            ("Motion residual", motion),
        ):
            pair_index = i * 2
            row = pair_index // 4
            col = pair_index % 4

            if kind == "Motion residual":
                col += 1

            # i=0,1 -> row0; i=2,3 -> row1, etc.
            row = i // 2 * 1
            col = (i % 2) * 2 + (
                1 if kind == "Motion residual" else 0
            )

            x = col * tile_w
            y = row * tile_h

            im = Image.fromarray(image_array).resize(
                (tile_w, H * SCALE),
                Image.Resampling.NEAREST
            ).convert("RGB")

            sheet.paste(im, (x, y + 25))
            draw.text(
                (x + 5, y + 6),
                f"Frame {index}: {kind}",
                fill="white"
            )

        active = int(np.sum(
            difference[index] > display_scale
        ))

        print(
            f"Frame {index:3d} | "
            f"max residual={difference[index].max():.1f} | "
            f"pixels above display scale={active}"
        )

    destination = OUT / f"{name}_motion_sheet.png"
    sheet.save(destination)
    print("Saved:", destination)

print("\nPASS: Temporal motion diagnostic completed")
