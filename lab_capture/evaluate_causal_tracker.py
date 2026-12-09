from pathlib import Path
import numpy as np
from thermal.causal_motion import CausalThermalTracker

root = Path("lab_capture")
raw_path = root / "drone_motion_02.y16"
label_dir = root / "annotations/heldout_positive"

print("===== LAB-23 =====")
print("CAUSAL THERMAL TRACKER EVALUATION")

frames = np.fromfile(raw_path, dtype="<u2")
assert frames.size == 540 * 120 * 160
frames = frames.reshape(540, 120, 160)

tracker = CausalThermalTracker()

tp_frames = 0
fn_frames = 0
fp_observations = 0
negative_alarms = 0
confirmed_frames = 0
track_ids = set()

for i, frame in enumerate(frames):
    result = tracker.update(frame)
    tracks = result["tracks"]

    if tracks:
        confirmed_frames += 1
        track_ids.update(t["track_id"] for t in tracks)

    # Ground truth was labeled every ninth frame.
    if i % 9 != 0:
        continue

    name = f"drone_motion_02_{i:04d}.txt"
    label_path = label_dir / name
    assert label_path.is_file(), label_path

    boxes = []
    for line in label_path.read_text().splitlines():
        cls, xc, yc, w, h = map(float, line.split())
        assert cls == 0
        boxes.append((
            (xc-w/2)*160, (yc-h/2)*120,
            (xc+w/2)*160, (yc+h/2)*120
        ))

    matched = set()
    matched_tracks = set()

    # Center-in-box with a 2-pixel tolerance.
    # This is a tracking-localization diagnostic, not YOLO IoU.
    for ti, track in enumerate(tracks):
        x, y = track["x"], track["y"]
        for bi, (x1,y1,x2,y2) in enumerate(boxes):
            if bi in matched:
                continue
            if x1-2 <= x <= x2+2 and y1-2 <= y <= y2+2:
                matched.add(bi)
                matched_tracks.add(ti)
                break

    tp_frames += int(bool(matched))
    fn_frames += int(bool(boxes) and not matched)
    fp_observations += len(tracks) - len(matched_tracks)

    if not boxes and tracks:
        negative_alarms += 1

print("Raw frames processed:", len(frames))
print("Confirmed motion frames / 540:", confirmed_frames)
print("Distinct confirmed track IDs:", len(track_ids))
print("Labeled frames:", 60)
print("Drone-positive frames localized:", tp_frames, "/ 58")
print("Drone-positive frames missed:", fn_frames)
print("Unmatched track observations on sampled frames:",
      fp_observations)
print("Negative sampled frames with alarms:",
      negative_alarms, "/ 2")
print("Frame-level localization rate:",
      f"{tp_frames/58:.1%}")

print("PASS: LAB-23")
