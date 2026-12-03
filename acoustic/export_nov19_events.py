"""Export acoustic inference events for November 19 multimodal sessions.

Offline replay. No hardware commands.
Timestamps represent the middle of each acoustic analysis window.
"""

from pathlib import Path
import json
import sys

# Support existing absolute imports inside acoustic modules.
ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "acoustic"))

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

from acoustic.model import DroneDetectionModel
from acoustic.evaluate_doa import estimate_azimuth
from acoustic.detection_aware_tracker import DetectionAwareTracker


ROOT = Path("data/raw/Nov19_Multimodal")
OUT = Path("logs/nov19_acoustic_events")
OUT.mkdir(parents=True, exist_ok=True)

CHECKPOINT = Path("checkpoints/v4_full/best.pt")

FS = 48000
CHANNELS = 16
WINDOW = 24000
THRESHOLD = 0.5

torch.set_num_threads(4)


def load_classifier():
    model = DroneDetectionModel()

    ckpt = torch.load(
        CHECKPOINT,
        map_location="cpu",
        weights_only=True,
    )

    model.load_state_dict(
        ckpt["model_state_dict"],
        strict=True,
    )
    model.eval()

    return model


@torch.inference_mode()
def classify(model, audio):
    mono = audio.mean(axis=1)

    waveform = resample_poly(
        mono,
        up=1,
        down=3,
    ).astype(np.float32)

    assert len(waveform) == 8000

    x = torch.from_numpy(
        waveform.copy()
    ).unsqueeze(0)

    lengths = torch.tensor(
        [8000], dtype=torch.long
    )

    logit = model(x, lengths).reshape(-1)

    return float(
        torch.sigmoid(logit).item()
    )


def export_session(session, model):
    wav_path = session / "uma16.wav"
    output = OUT / f"{session.name}.jsonl"

    tracker = DetectionAwareTracker(
        threshold=THRESHOLD,
        coast_seconds=2.0,
    )

    records = []
    probabilities = []

    with sf.SoundFile(str(wav_path)) as wav:
        assert wav.samplerate == FS
        assert wav.channels == CHANNELS

        index = 0

        while True:
            audio = wav.read(
                WINDOW,
                dtype="float32",
                always_2d=True,
            )

            if len(audio) != WINDOW:
                break

            timestamp = (
                index * WINDOW + WINDOW / 2
            ) / FS

            probability = classify(model, audio)

            azimuth, norm, residual = estimate_azimuth(
                audio.astype(np.float64)
            )

            # The tracker receives the raw bearing but only
            # treats it as valid when classification is positive.
            result = tracker.update(
                timestamp,
                probability,
                azimuth,
            )

            eligible = bool(
                probability >= THRESHOLD
                and result.command_allowed
                and result.state == "TRACKING"
                and result.bearing_deg is not None
            )

            record = {
                "schema_version": 2,
                "source": "acoustic",
                "session": session.name,
                "timestamp_sec": round(timestamp, 6),
                "window_duration_sec": 0.5,
                "coordinate_frame": "uma16_array_local",
                "drone_probability": round(
                    probability, 6
                ),
                "drone_detected": bool(
                    probability >= THRESHOLD
                ),
                "raw_azimuth_deg": round(
                    azimuth, 4
                ),
                "azimuth_deg": (
                    round(result.bearing_deg, 4)
                    if result.bearing_deg is not None
                    else None
                ),
                "track_state": result.state,
                "bearing_residual_us": round(
                    residual, 4
                ),
                "direction_norm": round(
                    norm, 5
                ),
                "acoustic_cue_eligible": eligible,
                "reason": result.reason,
            }

            records.append(record)
            probabilities.append(probability)
            index += 1

    assert records, f"No windows for {session.name}"

    assert all(
        records[i]["timestamp_sec"]
        < records[i + 1]["timestamp_sec"]
        for i in range(len(records) - 1)
    )

    assert all(
        not r["acoustic_cue_eligible"]
        or (
            r["drone_detected"]
            and r["track_state"] == "TRACKING"
            and r["azimuth_deg"] is not None
        )
        for r in records
    )

    with output.open("w") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")

    detected = sum(
        r["drone_detected"] for r in records
    )

    eligible = sum(
        r["acoustic_cue_eligible"]
        for r in records
    )

    summary = {
        "session": session.name,
        "windows": len(records),
        "mean_probability": float(
            np.mean(probabilities)
        ),
        "positive_windows": detected,
        "cue_eligible_windows": eligible,
        "output": str(output),
    }

    print(f"\n===== {session.name} =====")
    print("Windows:", summary["windows"])
    print(
        "Mean P(drone):",
        round(summary["mean_probability"], 6)
    )
    print("Positive windows:", detected)
    print("Acoustic cue eligible:", eligible)
    print("Output:", output, flush=True)

    return summary


def main():
    print(
        "===== CHECKPOINT 9.4.7: "
        "NOVEMBER 19 ACOUSTIC INFERENCE =====",
        flush=True,
    )

    model = load_classifier()

    sessions = sorted(
        path for path in ROOT.glob("20261119_*")
        if (path / "uma16.wav").exists()
    )

    assert len(sessions) == 5, (
        f"Expected 5 sessions, found {len(sessions)}"
    )

    summaries = [
        export_session(session, model)
        for session in sessions
    ]

    print("\n===== ACOUSTIC SESSION COMPARISON =====")
    print(
        f"{'Session':<26} "
        f"{'Windows':>7} "
        f"{'Positive':>9} "
        f"{'Cue eligible':>12} "
        f"{'Mean P':>9}"
    )

    for row in summaries:
        label = row["session"].split("_", 2)[-1]

        print(
            f"{label:<26} "
            f"{row['windows']:7d} "
            f"{row['positive_windows']:9d} "
            f"{row['cue_eligible_windows']:12d} "
            f"{row['mean_probability']:9.4f}"
        )

    assert all(
        row["windows"] == 60
        for row in summaries
    )

    print(
        "\nPASS: Five matching acoustic event streams exported"
    )
    print(
        "NOTE: Cue eligibility is an offline observation, "
        "not a physical PTZ command."
    )


if __name__ == "__main__":
    main()
