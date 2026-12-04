"""Recorded CNN-Conformer + GCC-PHAT + detection-aware tracking."""

import time
import wave
from pathlib import Path

import numpy as np
import torch
from scipy.signal import resample_poly
from fastapi.testclient import TestClient

from acoustic.model import DroneDetectionModel
from localization.doa import estimate_azimuth
from localization.detection_aware_tracker import DetectionAwareTracker
from integration import live_gateway


def test_continuous_acoustic_tracking():
    recording = Path(
        "data/raw/Labeled_Distances/"
        "q9s_15deg_10ft_0height.wav"
    )

    model = DroneDetectionModel()
    checkpoint = torch.load(
        "models/acoustic/best.pt",
        map_location="cpu",
        weights_only=True,
    )
    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )
    model.eval()

    tracker = DetectionAwareTracker(
        threshold=0.5,
        coast_seconds=2.0,
    )

    client = TestClient(live_gateway.app)
    results = []

    print("\n===== CHECKPOINT 22.3 =====")
    print("Recording:", recording.name)
    print()

    with wave.open(str(recording), "rb") as wav:
        assert wav.getnchannels() == 16
        assert wav.getframerate() == 48000
        assert wav.getsampwidth() == 4

        # Six consecutive half-second windows.
        for index in range(6):
            start_sec = 10.0 + index * 0.5
            wav.setpos(round(start_sec * 48000))

            raw = wav.readframes(24000)
            assert len(raw) == 24000 * 16 * 4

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
                    model(
                        waveform,
                        torch.tensor([8000]),
                    )
                ).item()

            bearing, direction_norm, residual_us = (
                estimate_azimuth(audio)
            )

            assert np.isfinite([
                probability, bearing,
                direction_norm, residual_us
            ]).all()

            # Use recording-relative time to maintain correct
            # temporal spacing in the tracker.
            result = tracker.update(
                start_sec + 0.5,
                probability,
                float(bearing),
            )

            confirmed = (
                result.state == "TRACKING"
                and result.command_allowed
                and result.bearing_deg is not None
            )

            # Gateway requires current epoch-second timestamps.
            # This is a replay, not live sensor acquisition.
            payload = {
                "timestamp_sec": time.time(),
                "healthy": True,
                "detected": probability >= 0.5,
                "confirmed": confirmed,
                "azimuth_deg": (
                    float(result.bearing_deg)
                    if confirmed else None
                ),
                "coordinate_frame": "uma16_array_local",
            }

            response = client.post(
                "/api/v1/observations/acoustic",
                json=payload,
            )
            assert response.status_code == 200, response.text

            results.append({
                "time": start_sec,
                "probability": probability,
                "bearing": bearing,
                "state": result.state,
                "confirmed": confirmed,
            })

            print(
                f"{start_sec:4.1f}s | "
                f"P={probability:.4f} | "
                f"DOA={bearing:7.2f} deg | "
                f"{result.state:10s} | "
                f"confirmed={confirmed}"
            )

    confirmed_count = sum(
        row["confirmed"] for row in results
    )

    summary = client.get(
        "/api/v1/dashboard/summary"
    ).json()

    print("\n=== RESULTS ===")
    print("Confirmed windows:", confirmed_count, "/ 6")
    print("Final tracker state:", results[-1]["state"])
    print("Gateway fusion:", summary["operational_state"])
    print("PTZ authorized:", summary["ptz_command_authorized"])

    assert confirmed_count >= 1, (
        "No stable track acquired; inspect per-window DOA"
    )
    assert results[-1]["confirmed"]
    assert summary["operational_state"] == "ACOUSTIC_ONLY"
    assert summary["ptz_command_authorized"] is False

    print("\nPASS: Real model detection across windows")
    print("PASS: Real DOA tracking and confirmation")
    print("PASS: Confirmed observations reached gateway")
    print("NOTE: No array-to-gimbal calibration")
    print("NOTE: No physical movement commanded")


if __name__ == "__main__":
    test_continuous_acoustic_tracking()
