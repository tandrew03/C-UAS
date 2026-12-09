from pathlib import Path
from collections import Counter
import csv
import numpy as np
from ultralytics import YOLO
from thermal.causal_motion import CausalThermalTracker

ROOT = Path(r"C:\Users\andre\C-UAS")
BASE = ROOT / "lab_capture"

RAW = BASE / "drone_motion_02.y16"
IMAGES = BASE / "dataset_candidates/heldout_positive"
LABELS = BASE / "annotations/heldout_positive"
WEIGHTS = BASE / "thermal_training_runs/real_thermal_cpu_v1/weights/best.pt"
OUTPUT = BASE / "thermal_model_comparison"

CONFIDENCE = 0.10
IOU_THRESHOLD = 0.50
TOLERANCE = 2

def label_boxes(path):
    boxes = []
    for line in path.read_text().splitlines():
        cls, xc, yc, w, h = map(float, line.split())
        assert cls == 0
        boxes.append((
            (xc-w/2)*160, (yc-h/2)*120,
            (xc+w/2)*160, (yc+h/2)*120
        ))
    return boxes

def iou(a, b):
    x1 = max(a[0],b[0])
    y1 = max(a[1],b[1])
    x2 = min(a[2],b[2])
    y2 = min(a[3],b[3])
    inter = max(0,x2-x1)*max(0,y2-y1)
    area_a = max(0,a[2]-a[0])*max(0,a[3]-a[1])
    area_b = max(0,b[2]-b[0])*max(0,b[3]-b[1])
    union = area_a+area_b-inter
    return inter/union if union else 0

def point_in_box(x,y,b,margin=0):
    return (
        b[0]-margin <= x <= b[2]+margin
        and b[1]-margin <= y <= b[3]+margin
    )

print("===== LAB-27 =====")
print("OFFLINE HYBRID THERMAL EVALUATION")

assert RAW.is_file()
assert WEIGHTS.is_file()

images = sorted(IMAGES.glob("*.png"))
assert len(images) == 60

raw = np.fromfile(RAW,dtype="<u2")
assert raw.size == 540*120*160
frames = raw.reshape(540,120,160)

# Run temporal tracker on all 540 chronological frames.
tracker = CausalThermalTracker()
tracked = {}

for i, frame in enumerate(frames):
    result = tracker.update(frame)
    if i % 9 == 0:
        tracked[i] = result["tracks"]

# Run YOLO on the same 60 sampled images.
model = YOLO(str(WEIGHTS))
predicted = model.predict(
    source=str(IMAGES),
    imgsz=320,
    conf=0.001,
    device="cpu",
    verbose=False,
)

pred_by_name = {
    Path(result.path).name: result
    for result in predicted
}
assert len(pred_by_name) == 60

counts = Counter()
rows = []

for image in images:
    # Find the original raw frame represented by this PNG.
    frame_idx = int(image.stem.rsplit("_",1)[-1])
    assert frame_idx in tracked, image.name

    gt = label_boxes(LABELS / (image.stem+".txt"))
    tracks = tracked[frame_idx]

    result = pred_by_name[image.name]
    yolo_boxes = [
        (box,score)
        for box,score in zip(
            result.boxes.xyxy.cpu().tolist(),
            result.boxes.conf.cpu().tolist()
        )
        if score >= CONFIDENCE
    ]

    # Ground-truth matches for each method.
    tracker_hit = any(
        point_in_box(t["x"],t["y"],b,TOLERANCE)
        for t in tracks for b in gt
    )

    yolo_hit = any(
        iou(box,b) >= IOU_THRESHOLD
        for box,_ in yolo_boxes for b in gt
    )

    # Do the two methods support the same location?
    agreement = any(
        point_in_box(t["x"],t["y"],box,TOLERANCE)
        for t in tracks
        for box,_ in yolo_boxes
    )

    # A confirmed pair matches ground truth only when both
    # agree spatially and jointly localize a labeled target.
    confirmed_hit = any(
        point_in_box(t["x"],t["y"],box,TOLERANCE)
        and point_in_box(t["x"],t["y"],b,TOLERANCE)
        and iou(box,b) >= IOU_THRESHOLD
        for t in tracks
        for box,_ in yolo_boxes
        for b in gt
    )

    if gt:
        counts["positive"] += 1
        counts["tracker_hit"] += tracker_hit
        counts["yolo_hit"] += yolo_hit
        counts["union_hit"] += tracker_hit or yolo_hit
        counts["confirmed_hit"] += confirmed_hit

        if tracker_hit and yolo_hit:
            category = "BOTH_HIT"
        elif tracker_hit:
            category = "TRACKER_ONLY_HIT"
        elif yolo_hit:
            category = "YOLO_ONLY_HIT"
        else:
            category = "NEITHER_HIT"
    else:
        counts["negative"] += 1
        counts["negative_tracker_alarm"] += bool(tracks)
        counts["negative_yolo_alarm"] += bool(yolo_boxes)
        category = "NO_DRONE"

    counts[category] += 1
    counts["spatial_agreement_frames"] += agreement

    rows.append({
        "image":image.name,
        "raw_frame":frame_idx,
        "ground_truth_boxes":len(gt),
        "track_count":len(tracks),
        "yolo_count":len(yolo_boxes),
        "tracker_hit":int(tracker_hit),
        "yolo_hit":int(yolo_hit),
        "spatial_agreement":int(agreement),
        "confirmed_hit":int(confirmed_hit),
        "category":category,
    })

assert counts["positive"] == 58
assert counts["negative"] == 2

print("\n=== POSITIVE FRAME RESULTS ===")
for key in (
    "BOTH_HIT",
    "TRACKER_ONLY_HIT",
    "YOLO_ONLY_HIT",
    "NEITHER_HIT",
):
    print(f"{key}: {counts[key]}")

print("\n=== LOCALIZATION COVERAGE ===")
for key in (
    "tracker_hit",
    "yolo_hit",
    "union_hit",
    "confirmed_hit",
):
    n = counts[key]
    print(f"{key}: {n}/58 ({n/58:.1%})")

print("\n=== ASSOCIATION DIAGNOSTICS ===")
print("Frames with tracker/YOLO spatial agreement:",
      counts["spatial_agreement_frames"])
print("Negative frames with tracker alarms:",
      counts["negative_tracker_alarm"],"/2")
print("Negative frames with YOLO alarms:",
      counts["negative_yolo_alarm"],"/2")

OUTPUT.mkdir(parents=True,exist_ok=True)
csv_path = OUTPUT/"hybrid_evaluation.csv"

with csv_path.open("w",newline="") as f:
    writer = csv.DictWriter(
        f,fieldnames=rows[0].keys()
    )
    writer.writeheader()
    writer.writerows(rows)

print("\nSaved:",csv_path)
print("PASS: LAB-27")
