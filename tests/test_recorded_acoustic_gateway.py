"""Real recorded audio -> trained model -> DOA -> gateway."""

import time
import wave
from pathlib import Path

import numpy as np
import torch
from scipy.signal import resample_poly
from fastapi.testclient import TestClient

from acoustic.model import DroneDetectionModel
from localization.doa import estimate_azimuth
from integration import live_gateway


def test_recorded_acoustic_to_gateway():
    path = Path(
        "data/raw/Labeled_Distances/"
        "q9s_15deg_10ft_0height.wav"
    )

    with wave.open(str(path), "rb") as wav:
        assert wav.getnchannels() == 16
        assert wav.getframerate() == 48000
        assert wav.getsampwidth() == 4
        wav.setpos(10 * 48000)
        raw = wav.readframes(24000)

    audio = np.frombuffer(
        raw, dtype="<i4"
    ).reshape(-1, 16).astype(np.float32)

    audio /= 2147483648.0

    mono = resample_poly(audio.mean(axis=1), 1, 3)
    waveform = torch.from_numpy(
        mono.astype(np.float32)
    ).unsqueeze(0)

    model = DroneDetectionModel()

    state = torch.load(
        "models/acoustic/best.pt",
        map_location="cpu",
        weights_only=True,
    )

    model.load_state_dict(
        state["model_state_dict"],
        strict=True,
    )
    model.eval()

    with torch.inference_mode():
        probability = torch.sigmoid(
            model(waveform, torch.tensor([8000]))
        ).item()

    azimuth, direction_norm, residual_us = (
        estimate_azimuth(audio)
    )

    assert np.isfinite([
        probability, azimuth, direction_norm, residual_us
    ]).all()

    # Test fixture: assume the bearing tracker has confirmed
    # this detection. Real tracker integration comes next.
    payload = {
        "timestamp_sec": time.time(),
        "healthy": True,
        "detected": probability >= 0.5,
        "confirmed": True,
        "azimuth_deg": float(azimuth),
        "coordinate_frame": "uma16_array_local",
    }

    client = TestClient(live_gateway.app)

    response = client.post(
        "/api/v1/observations/acoustic",
        json=payload,
    )

    assert response.status_code == 200, response.text

    summary = client.get(
        "/api/v1/dashboard/summary"
    ).json()

    assert summary["acoustic"]["healthy"]
    assert summary["acoustic"]["detected"]
    assert summary["operational_state"] == "ACOUSTIC_ONLY"
    assert summary["ptz_command_authorized"] is False
    assert summary["same_target_verified"] is False

    print("\n===== CHECKPOINT 22.2 =====")
    print("Recording:", path.name)
    print("Drone probability:", round(probability, 6))
    print("Array bearing:", round(azimuth, 3), "deg")
    print("Direction norm:", round(direction_norm, 4))
    print("TDOA residual:", round(residual_us, 3), "us")
    print("Gateway state:", summary["operational_state"])
    print("Coordinate frame:", payload["coordinate_frame"])
    print("PTZ authorized:", summary["ptz_command_authorized"])
    print("\nPASS: Real model output reached the gateway")
    print("NOTE: Track confirmation simulated")
    print("NOTE: Array bearing not calibrated to gimbal")


if __name__ == "__main__":
    test_recorded_acoustic_to_gateway()
