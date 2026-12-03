"""Convert acoustic replay results into timestamped fusion events."""

import csv
import json
from pathlib import Path

from localization.detection_aware_tracker import DetectionAwareTracker

INPUT = Path("logs/acoustic_fused")
OUTPUT = Path("logs/acoustic_fusion_events")
OUTPUT.mkdir(parents=True, exist_ok=True)


def export_file(path):
    tracker = DetectionAwareTracker(
        threshold=0.5,
        coast_seconds=2.0,
    )

    output = OUTPUT / f"{path.stem}.jsonl"
    count = 0
    commands = 0
    previous_timestamp = None

    with path.open(newline="") as src, output.open("w") as dst:
        for row in csv.DictReader(src):
            timestamp = float(row["timestamp_sec"])
            probability = float(row["drone_probability"])
            raw_bearing = float(row["raw_bearing_deg"])

            if previous_timestamp is not None:
                assert timestamp > previous_timestamp
            previous_timestamp = timestamp

            result = tracker.update(
                timestamp,
                probability,
                raw_bearing,
            )

            # Only report an active bearing as a steering candidate.
            # COASTING retains historical bearing for fusion context.
            event = {
                "schema_version": 1,
                "source": "acoustic",
                "recording": path.stem,
                "timestamp_sec": timestamp,
                "window_duration_sec": 0.5,
                "coordinate_frame": "uma16_array_local",
                "drone_probability": probability,
                "drone_detected": probability >= 0.5,
                "raw_azimuth_deg": raw_bearing,
                "azimuth_deg": result.bearing_deg,
                "track_state": result.state,
                "bearing_residual_us": float(
                    row["residual_us"]
                ),
                "direction_norm": float(
                    row["direction_norm"]
                ),
                "steering_permitted": result.command_allowed,
                "reason": result.reason,
            }

            assert not (
                event["steering_permitted"]
                and (
                    not event["drone_detected"]
                    or event["track_state"] != "TRACKING"
                )
            )

            dst.write(json.dumps(event) + "\n")

            count += 1
            commands += int(result.command_allowed)

    print(
        f"{path.stem}: {count} events, "
        f"{commands} steering permissions"
    )

    return count


def main():
    paths = sorted(INPUT.glob("*.csv"))
    assert paths, "No fused replay CSVs found"

    print("===== CHECKPOINT 8.6.1: ACOUSTIC FUSION EVENTS =====")

    total = sum(export_file(path) for path in paths)

    print("\nRecordings exported:", len(paths))
    print("Total events:", total)

    example = OUTPUT / "q9s_45deg_15ft_3height.jsonl"

    with example.open() as f:
        events = [json.loads(line) for line in f]

    print("\n===== 45° RECORDING: KEY TRANSITIONS =====")

    previous = None

    for event in events:
        state = event["track_state"]

        if state != previous:
            print(
                f"t={event['timestamp_sec']:.2f}s | "
                f"state={state} | "
                f"P(drone)={event['drone_probability']:.4f} | "
                f"steering={event['steering_permitted']}"
            )
            previous = state

    print("\nPASS: Acoustic fusion event export complete")


if __name__ == "__main__":
    main()
