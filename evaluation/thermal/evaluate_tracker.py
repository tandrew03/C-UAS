"""Evaluate stronger thermal track confirmation on all five sessions."""

import os
from pathlib import Path
import numpy as np

import thermal.temporal_tracker as baseline

# Configurable evaluation output directory.
baseline.OUT = Path(
    os.environ.get(
        "THERMAL_EVAL_OUT",
        "logs/thermal_tracking_pts",
    )
)
baseline.OUT.mkdir(parents=True, exist_ok=True)

THRESHOLD = 60
MIN_HITS = 5
MIN_NET_PX = 8.0

class RevisedTrack(baseline.Track):
    def update(self, detection, frame):
        # Preserve only confirmation from OUR stronger rule.
        previously_confirmed = self.confirmed

        # Update bookkeeping; parent may apply its weaker rule.
        super().update(detection, frame)

        # Override the weaker confirmation decision.
        first = np.asarray(self.history[0])
        current = np.asarray(self.history[-1])
        net = float(np.linalg.norm(current - first))

        self.confirmed = bool(
            previously_confirmed or (
                self.hits >= MIN_HITS
                and net >= MIN_NET_PX
            )
        )

# Use revised confirmation inside the existing replay.
baseline.Track = RevisedTrack

sessions = [
    "20261119_135151_drone_hover_quiet",
    "20261119_135447_drone_hover_with_noise",
    "20261119_135543_drone_retreating",
    "20261119_135653_drone_approaching",
    "20261119_135943_background_noise_only",
]

print("===== CHECKPOINT 9.2.5: FIVE-SESSION EVALUATION =====")
print("Candidate threshold:", THRESHOLD)
print("Minimum matched observations:", MIN_HITS)
print("Minimum displacement:", MIN_NET_PX, "pixels")

results = []

for session in sessions:
    frames = baseline.load_frames(
        baseline.ROOT / session / "thermal.mkv"
    )

    label = session.split("_", 2)[-1]

    result = baseline.run_tracker(
        frames, THRESHOLD, session, label
    )
    results.append(result)

print("\n===== FIVE-SESSION COMPARISON =====")
print(
    f"{'Session':<25} "
    f"{'Tracks':>8} "
    f"{'Frames':>9}"
)
print("-" * 47)

for result in results:
    print(
        f"{result['label']:<25} "
        f"{result['confirmed_tracks']:8d} "
        f"{result['confirmed_frames']:9d}"
    )

print("\nPASS: Five-session tracker evaluation completed")
print(
    "NOTE: Tracks remain unverified thermal candidates, "
    "not ground-truth drone detections."
)
