#!/usr/bin/env python3
"""Evaluate UMA-16 GCC-PHAT azimuth on controlled Q9S recordings."""

from pathlib import Path
from collections import defaultdict
import csv
import re

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt

ROOT = Path("data/raw/Labeled_Distances")
OUTPUT = Path("logs/doa_full_evaluation.csv")
FS = 48000
C = 343.0
SPACING = 0.042

# Front row first. Mirrored horizontal assignment established
# from the 0, +15, and +45 degree calibration trials.
LAYOUT = [
    [8, 7, 10, 9],
    [6, 5, 12, 11],
    [4, 3, 14, 13],
    [2, 1, 16, 15],
]

coords = np.zeros((16, 2), dtype=np.float64)

for row, channels in enumerate(LAYOUT):
    for col, channel in enumerate(channels):
        x = -(col - 1.5) * SPACING
        y = (1.5 - row) * SPACING
        coords[channel - 1] = [x, y]

relative = coords - coords[0]
max_tau = 3 * SPACING * np.sqrt(2) / C

sos = butter(
    4, [300, 3500],
    btype="bandpass",
    fs=FS,
    output="sos"
)


def estimate_delays(audio):
    interp = 8
    n = len(audio)
    nfft = 1 << (2 * n - 1).bit_length()

    windowed = audio * np.hanning(n)[:, None]

    spectra = np.fft.rfft(
        windowed, n=nfft, axis=0
    )

    cross = spectra * np.conj(spectra[:, :1])
    cross /= np.maximum(np.abs(cross), 1e-12)

    correlation = np.fft.irfft(
        cross, n=nfft * interp, axis=0
    )

    max_shift = int(interp * FS * max_tau)

    search = np.concatenate(
        [
            correlation[-max_shift:, :],
            correlation[:max_shift + 1, :],
        ],
        axis=0,
    )

    peaks = np.argmax(np.abs(search), axis=0)
    shifts = peaks - max_shift

    return shifts / (interp * FS)


def estimate_azimuth(audio):
    filtered = sosfilt(sos, audio, axis=0)
    tau = estimate_delays(filtered)

    direction, *_ = np.linalg.lstsq(
        relative, -C * tau, rcond=None
    )

    azimuth = np.degrees(
        np.arctan2(direction[0], direction[1])
    )

    predicted = -(relative @ direction) / C

    residual_us = (
        np.sqrt(np.mean((tau - predicted) ** 2))
        * 1e6
    )

    return (
        float(azimuth),
        float(np.linalg.norm(direction)),
        float(residual_us),
    )


def angular_error(estimate, expected):
    return (estimate - expected + 180) % 360 - 180


def summarize(rows, key):
    groups = defaultdict(list)

    for row in rows:
        groups[row[key]].append(row)

    print(f"\n===== RESULTS BY {key.upper()} =====")
    print(
        f"{key:>10} | {'Trials':>6} | "
        f"{'MAE':>8} | {'Median AE':>10} | "
        f"{'Max AE':>8}"
    )
    print("-" * 61)

    for group in sorted(groups):
        items = groups[group]
        errors = np.array([
            abs(r["error_deg"]) for r in items
        ])

        print(
            f"{str(group):>10} | "
            f"{len(items):6d} | "
            f"{np.mean(errors):8.2f} | "
            f"{np.median(errors):10.2f} | "
            f"{np.max(errors):8.2f}"
        )


def main():
    pattern = re.compile(
        r"q9s_(\d+)deg_(\d+)ft_(\d+)height\.wav"
    )

    tests = []

    for path in sorted(ROOT.glob("q9s_*deg_*ft_*height.wav")):
        match = pattern.fullmatch(path.name)

        if match:
            angle, distance, height = map(
                int, match.groups()
            )
            tests.append((path, angle, distance, height))

    print("===== CHECKPOINT 8.3.2B: FULL DOA EVALUATION =====")
    print("Recordings discovered:", len(tests))
    print("Estimator: GCC-PHAT, mirrored UMA-16 geometry")
    print("Window starts: 5, 10, 15, 20 seconds")
    print("Window duration: 0.5 seconds")

    rows = []

    for index, (path, expected, distance, height) in enumerate(
        tests, start=1
    ):
        angles = []
        norms = []
        residuals = []

        with sf.SoundFile(path) as wav:
            if wav.samplerate != FS or wav.channels != 16:
                raise ValueError(
                    f"Unexpected WAV format: {path}"
                )

            for second in (5, 10, 15, 20):
                if (second + 0.5) * FS > wav.frames:
                    continue

                wav.seek(second * FS)

                audio = wav.read(
                    frames=FS // 2,
                    dtype="float64",
                    always_2d=True,
                )

                if len(audio) != FS // 2:
                    continue

                azimuth, norm, residual = estimate_azimuth(
                    audio
                )

                angles.append(azimuth)
                norms.append(norm)
                residuals.append(residual)

        if not angles:
            print("SKIPPED:", path.name)
            continue

        median_angle = float(np.median(angles))
        error = angular_error(median_angle, expected)

        row = {
            "filename": path.name,
            "angle_deg": expected,
            "distance_ft": distance,
            "height_ft": height,
            "estimated_deg": round(median_angle, 4),
            "error_deg": round(error, 4),
            "abs_error_deg": round(abs(error), 4),
            "window_std_deg": round(
                float(np.std(angles)), 4
            ),
            "direction_norm": round(
                float(np.median(norms)), 4
            ),
            "residual_us": round(
                float(np.median(residuals)), 4
            ),
            "windows_used": len(angles),
        }

        rows.append(row)

        print(
            f"[{index:02d}/{len(tests)}] "
            f"{path.name} | "
            f"Expected {expected:+3d}° | "
            f"Estimated {median_angle:+7.2f}° | "
            f"Error {error:+7.2f}° | "
            f"Residual {np.median(residuals):6.2f} us"
        )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    if not rows:
        raise RuntimeError("No recordings evaluated")

    with OUTPUT.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(rows)

    errors = np.array([
        row["abs_error_deg"] for row in rows
    ])

    print("\n===== OVERALL PERFORMANCE =====")
    print("Recordings evaluated:", len(rows))
    print("Mean absolute error:", round(np.mean(errors), 3))
    print("Median absolute error:", round(np.median(errors), 3))
    print("Maximum absolute error:", round(np.max(errors), 3))
    print(
        "Within 5 degrees:",
        f"{np.mean(errors <= 5)*100:.1f}%",
    )
    print(
        "Within 10 degrees:",
        f"{np.mean(errors <= 10)*100:.1f}%",
    )

    summarize(rows, "angle_deg")
    summarize(rows, "distance_ft")
    summarize(rows, "height_ft")

    print("\n===== HIGH-ERROR RECORDINGS (>5°) =====")
    high_errors = sorted(
        (r for r in rows if r["abs_error_deg"] > 5),
        key=lambda r: r["abs_error_deg"],
        reverse=True,
    )

    if not high_errors:
        print("None")
    else:
        for row in high_errors:
            print(
                f"{row['filename']} | "
                f"Error {row['error_deg']:+.2f}° | "
                f"Residual {row['residual_us']:.2f} us"
            )

    print("\nCSV saved:", OUTPUT)
    print("PASS: Full controlled-recording evaluation complete")


if __name__ == "__main__":
    main()
