"""Replay recorded UMA-16 audio through the actual acoustic pipeline.

Run from repository root. No real-time microphone required.
Output bearings are UMA-16 array-local, NOT gimbal calibrated.
"""

import argparse
import json
import time
import wave
from pathlib import Path

import numpy as np
import torch
from scipy.signal import resample_poly

from acoustic.model import DroneDetectionModel
from localization.doa import estimate_azimuth
from localization.detection_aware_tracker import DetectionAwareTracker


def replay(recording, checkpoint, start_sec=10.0, windows=6):
    model = DroneDetectionModel()

    state = torch.load(
        checkpoint, map_location="cpu", weights_only=True
    )
    model.load_state_dict(state["model_state_dict"], strict=True)
    model.eval()

    tracker = DetectionAwareTracker(threshold=0.5)

    with wave.open(str(recording), "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(),
                wav.getsampwidth()) != (48000, 16, 4):
            raise ValueError("Requires 16-channel, 48 kHz, 32-bit PCM")

        first_sample = round(start_sec * 48000)
        if first_sample + windows * 24000 > wav.getnframes():
            raise ValueError("Requested windows exceed recording length")

        wav.setpos(first_sample)

        for index in range(windows):
            raw = wav.readframes(24000)
            audio = np.frombuffer(
                raw, dtype="<i4"
            ).reshape(-1, 16).astype(np.float32)
            audio /= 2147483648.0

            mono = resample_poly(
                audio.mean(axis=1), 1, 3
            ).astype(np.float32)

            waveform = torch.from_numpy(
                mono.copy()
            ).unsqueeze(0)

            with torch.inference_mode():
                probability = torch.sigmoid(
                    model(waveform, torch.tensor([8000]))
                ).item()

            azimuth, direction_norm, residual_us = (
                estimate_azimuth(audio)
            )

            if not np.isfinite([
                probability, azimuth, direction_norm, residual_us
            ]).all():
                raise ValueError("Nonfinite inference result")

            recording_time = start_sec + (index + 1) * 0.5

            tracking = tracker.update(
                recording_time, probability, float(azimuth)
            )

            confirmed = bool(
                tracking.state == "TRACKING"
                and tracking.command_allowed
                and tracking.bearing_deg is not None
            )

            yield {
                "recording_time_sec": recording_time,
                "probability": probability,
                "raw_array_azimuth_deg": float(azimuth),
                "direction_norm": float(direction_norm),
                "tdoa_residual_us": float(residual_us),
                "track_state": tracking.state,
                "observation": {
                    "timestamp_sec": time.time(),
                    "healthy": True,
                    "detected": probability >= 0.5,
                    "confirmed": confirmed,
                    "azimuth_deg": (
                        float(tracking.bearing_deg)
                        if confirmed else None
                    ),
                    "coordinate_frame": "uma16_array_local",
                },
            }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--recording",
        default="data/raw/Labeled_Distances/"
                "q9s_15deg_10ft_0height.wav",
    )
    parser.add_argument(
        "--checkpoint", default="models/acoustic/best.pt"
    )
    parser.add_argument("--start", type=float, default=10.0)
    parser.add_argument("--windows", type=int, default=6)
    args = parser.parse_args()

    if args.start < 0 or args.windows < 1:
        parser.error("Invalid recording window")

    confirmed_count = 0

    for event in replay(
        Path(args.recording),
        Path(args.checkpoint),
        args.start,
        args.windows,
    ):
        confirmed_count += int(event["observation"]["confirmed"])

        print(json.dumps({
            "recording_time_sec": event["recording_time_sec"],
            "probability": round(event["probability"], 6),
            "raw_array_azimuth_deg": round(
                event["raw_array_azimuth_deg"], 3
            ),
            "track_state": event["track_state"],
            "confirmed": event["observation"]["confirmed"],
            "coordinate_frame": "uma16_array_local",
        }))

    print(f"\nConfirmed windows: {confirmed_count}/{args.windows}")
    print("PASS: Acoustic replay producer executed")
    print("NOTE: Dry run, no gateway requests or gimbal commands")


if __name__ == "__main__":
    main()
