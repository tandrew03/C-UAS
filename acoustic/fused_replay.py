"""Offline acoustic classifier + GCC-PHAT + tracking replay."""

from pathlib import Path
import csv
import sys

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "acoustic"))

from acoustic.model import DroneDetectionModel
from acoustic.evaluate_doa import estimate_azimuth
from acoustic.bearing_tracker import BearingTracker

FS = 48000
WINDOW = 24000
THRESHOLD = 0.5

OUTPUT = ROOT / "logs/acoustic_fused"
OUTPUT.mkdir(parents=True, exist_ok=True)

FILES = [
    ("background", "background_room_take01.wav"),
    ("background", "background_room_take02.wav"),
    ("background", "background_video_speech_take01.wav"),
    ("drone", "q9s_0deg_11ft_0height.wav"),
    ("drone", "q9s_15deg_10ft_0height.wav"),
    ("drone", "q9s_45deg_15ft_3height.wav"),
]

torch.set_num_threads(4)

model = DroneDetectionModel()
checkpoint = torch.load(
    ROOT / "checkpoints/v4_full/best.pt",
    map_location="cpu",
    weights_only=True,
)
model.load_state_dict(
    checkpoint["model_state_dict"],
    strict=True,
)
model.eval()


@torch.inference_mode()
def drone_probability(audio):
    # SoundFile returns PCM as normalized floating-point values.
    mono = audio.mean(axis=1)

    downsampled = resample_poly(
        mono, up=1, down=3
    ).astype(np.float32)

    assert len(downsampled) == 8000

    x = torch.from_numpy(
        downsampled.copy()
    ).unsqueeze(0)

    lengths = torch.tensor(
        [8000], dtype=torch.long
    )

    logit = model(x, lengths).reshape(-1)
    return float(torch.sigmoid(logit).item())


def replay(label, filename):
    path = ROOT / "data/raw/Labeled_Distances" / filename

    tracker = BearingTracker(
        acquire_count=3,
        acquire_spread=12.0,
        max_jump=25.0,
        alpha=0.3,
        max_rejections=3,
        lost_after=10.0,
    )

    records = []
    probabilities = []

    print(f"\n===== {filename} =====", flush=True)

    with sf.SoundFile(path) as wav:
        assert wav.samplerate == FS
        assert wav.channels == 16

        index = 0

        while True:
            audio = wav.read(
                WINDOW,
                dtype="float32",
                always_2d=True,
            )

            if len(audio) != WINDOW:
                break

            timestamp = (index + 0.5) * 0.5

            probability = drone_probability(audio)
            detected = probability >= THRESHOLD

            # Localization always runs for this diagnostic.
            # Only a drone-positive window can feed a bearing
            # into the tracker.
            azimuth, norm, residual = estimate_azimuth(
                audio.astype(np.float64)
            )

            result = tracker.update(
                timestamp,
                azimuth if detected else None,
            )

            permitted = bool(
                detected and result.command_allowed
            )

            row = {
                "recording": filename,
                "label": label,
                "timestamp_sec": round(timestamp, 3),
                "drone_probability": round(probability, 6),
                "detected": int(detected),
                "raw_bearing_deg": round(azimuth, 3),
                "direction_norm": round(norm, 4),
                "residual_us": round(residual, 3),
                "state": result.state,
                "command_allowed": int(permitted),
                "ptz_bearing_deg": (
                    round(result.tracked_bearing, 3)
                    if permitted else ""
                ),
                "reason": result.reason,
            }

            records.append(row)
            probabilities.append(probability)
            index += 1

    if not records:
        raise RuntimeError(f"No windows: {filename}")

    destination = OUTPUT / f"{path.stem}.csv"

    with destination.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(records[0])
        )
        writer.writeheader()
        writer.writerows(records)

    detected_count = sum(r["detected"] for r in records)
    commands = sum(
        r["command_allowed"] for r in records
    )

    summary = {
        "label": label,
        "recording": filename,
        "windows": len(records),
        "mean_probability": float(
            np.mean(probabilities)
        ),
        "detected": detected_count,
        "commands": commands,
        "final_state": tracker.state,
    }

    print(
        f"Windows: {len(records)} | "
        f"Mean P(drone): {summary['mean_probability']:.6f} | "
        f"Detected: {detected_count} | "
        f"PTZ permitted: {commands} | "
        f"Final state: {tracker.state}",
        flush=True,
    )
    print("CSV:", destination, flush=True)

    return summary


def main():
    print("===== CHECKPOINT 8.5.5: FUSED ACOUSTIC REPLAY =====")
    print("Checkpoint epoch:", checkpoint["epoch"])
    print("Drone threshold:", THRESHOLD)

    summaries = [
        replay(label, filename)
        for label, filename in FILES
    ]

    print("\n===== AGGREGATE BY CLASS =====")

    for label in ("background", "drone"):
        group = [
            s for s in summaries
            if s["label"] == label
        ]

        windows = sum(s["windows"] for s in group)
        detected = sum(s["detected"] for s in group)
        commands = sum(s["commands"] for s in group)

        print(
            f"{label.upper():10} | "
            f"Windows: {windows} | "
            f"Detected: {detected} | "
            f"PTZ permitted: {commands}"
        )

    print("\nPASS: Fused acoustic replay completed")


if __name__ == "__main__":
    main()
