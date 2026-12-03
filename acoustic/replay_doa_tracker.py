"""Offline 16-channel GCC-PHAT -> bearing tracker replay."""

from pathlib import Path
import csv
import sys

import numpy as np
import soundfile as sf

from acoustic.evaluate_doa import FS, estimate_azimuth
from acoustic.bearing_tracker import BearingTracker

OUT = Path("logs/doa_tracker_replay")
OUT.mkdir(parents=True, exist_ok=True)

FILES = [
    Path("data/raw/Labeled_Distances/q9s_15deg_10ft_0height.wav"),
    Path("data/raw/Labeled_Distances/q9s_45deg_15ft_3height.wav"),
]

WINDOW_SEC = 0.5
WINDOW_SAMPLES = int(FS * WINDOW_SEC)


def replay(path):
    tracker = BearingTracker(
        acquire_count=3,
        acquire_spread=12.0,
        max_jump=25.0,
        alpha=0.3,
        max_rejections=3,
        lost_after=10.0,
    )

    records = []
    previous_state = None

    print(f"\n===== {path.name} =====")
    print("Time | Raw | Tracked | State | PTZ")

    with sf.SoundFile(path) as wav:
        assert wav.samplerate == FS
        assert wav.channels == 16

        index = 0

        while True:
            audio = wav.read(
                WINDOW_SAMPLES,
                dtype="float64",
                always_2d=True,
            )

            if len(audio) < WINDOW_SAMPLES:
                break

            start = index * WINDOW_SEC
            timestamp = start + WINDOW_SEC / 2

            angle, norm, residual = estimate_azimuth(audio)
            result = tracker.update(timestamp, angle)

            ptz_bearing = (
                result.tracked_bearing
                if result.command_allowed
                else None
            )

            row = {
                "recording": path.name,
                "timestamp_sec": round(timestamp, 3),
                "raw_bearing_deg": round(angle, 4),
                "tracked_bearing_deg": (
                    round(result.tracked_bearing, 4)
                    if result.tracked_bearing is not None
                    else ""
                ),
                "direction_norm": round(norm, 4),
                "residual_us": round(residual, 4),
                "state": result.state,
                "command_allowed": result.command_allowed,
                "ptz_bearing_deg": (
                    round(ptz_bearing, 4)
                    if ptz_bearing is not None
                    else ""
                ),
                "reason": result.reason,
            }

            records.append(row)

            state_changed = result.state != previous_state

            # Show transitions and rejected commands.
            if state_changed or (
                index % 10 == 0
            ):
                tracked = (
                    f"{result.tracked_bearing:.2f}"
                    if result.tracked_bearing is not None
                    else "--"
                )
                ptz = (
                    f"{ptz_bearing:.2f}"
                    if ptz_bearing is not None
                    else "HOLD"
                )

                print(
                    f"{timestamp:5.2f} | "
                    f"{angle:+7.2f} | "
                    f"{tracked:>7} | "
                    f"{result.state:10} | "
                    f"{ptz}"
                )

            previous_state = result.state
            index += 1

    output = OUT / f"{path.stem}_tracker.csv"

    with output.open("w", newline="") as file:
        writer = csv.DictWriter(
            file, fieldnames=list(records[0])
        )
        writer.writeheader()
        writer.writerows(records)

    commands = sum(
        r["command_allowed"] for r in records
    )

    rejections = sum(
        r["reason"] == "Bearing jump rejected"
        for r in records
    )

    print("\n===== SUMMARY =====")
    print("Windows evaluated:", len(records))
    print("PTZ commands permitted:", commands)
    print("Sudden-jump rejections:", rejections)
    print("Final state:", tracker.state)
    print("CSV:", output)

    return records


def main():
    if len(sys.argv) > 1:
        paths = [Path(p) for p in sys.argv[1:]]
    else:
        paths = FILES

    for path in paths:
        if not path.exists():
            raise FileNotFoundError(path)
        replay(path)

    print("\nPASS: Timestamped GCC-PHAT tracker replay complete")


if __name__ == "__main__":
    main()
