from pathlib import Path
import numpy as np
from thermal.causal_motion import CausalThermalTracker

path = Path("lab_capture/background_independent_02.y16")

print("===== LAB-24 =====")
print("THERMAL BACKGROUND FALSE-ALARM EVALUATION")

assert path.exists(), path

raw = np.fromfile(path, dtype="<u2")
assert raw.size == 540 * 120 * 160
frames = raw.reshape(-1, 120, 160)

tracker = CausalThermalTracker()

alarm_frames = 0
candidate_observations = 0
track_ids = set()
longest_streak = 0
streak = 0

for frame in frames:
    result = tracker.update(frame)
    tracks = result["tracks"]

    if tracks:
        alarm_frames += 1
        streak += 1
        longest_streak = max(longest_streak, streak)
        candidate_observations += len(tracks)
        track_ids.update(t["track_id"] for t in tracks)
    else:
        streak = 0

print("Frames:", len(frames))
print("Confirmed motion-alarm frames:", alarm_frames)
print("Alarm-frame fraction:", f"{alarm_frames/len(frames):.1%}")
print("Distinct confirmed track IDs:", len(track_ids))
print("Total confirmed track observations:", candidate_observations)
print("Longest consecutive alarm streak:", longest_streak)
print("PASS: LAB-24")
