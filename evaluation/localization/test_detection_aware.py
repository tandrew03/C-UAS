import csv
from pathlib import Path
from collections import Counter

from localization.detection_aware_tracker import (
    DetectionAwareTracker
)

ROOT = Path("logs/acoustic_fused")
files = sorted(ROOT.glob("*.csv"))

assert len(files) >= 6, "Expected six fused replay CSVs"

print("===== CHECKPOINT 8.5.7: DETECTION-AWARE TRACKER =====")

total_background_commands = 0

for path in files:
    tracker = DetectionAwareTracker(
        threshold=0.5,
        coast_seconds=2.0,
    )

    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))

    states = Counter()
    commands = 0
    transitions = []
    previous = None

    for row in rows:
        timestamp = float(row["timestamp_sec"])
        probability = float(row["drone_probability"])
        bearing = float(row["raw_bearing_deg"])

        result = tracker.update(
            timestamp, probability, bearing
        )

        assert not (
            probability < 0.5 and result.command_allowed
        ), "Command permitted without drone detection"

        states[result.state] += 1
        commands += int(result.command_allowed)

        if result.state != previous:
            transitions.append(
                (timestamp, result.state)
            )
            previous = result.state

    print(f"\n===== {path.name} =====")
    print("Windows:", len(rows))
    print("Simulated PTZ permissions:", commands)
    print("States:", dict(states))
    print("Transitions:", transitions)

    if path.stem.startswith("background"):
        total_background_commands += commands

    if path.stem == "q9s_45deg_15ft_3height":
        assert any(
            state == "COASTING"
            for _, state in transitions
        ), "Expected COASTING transition"

        assert any(
            state == "LOST"
            for _, state in transitions
        ), "Expected LOST transition"

assert total_background_commands == 0, (
    "Unexpected background steering permission"
)

print("\nBackground PTZ permissions:",
      total_background_commands)
print("PASS: Detection-aware state replay complete")
