from pathlib import Path
from collections import Counter
import csv
import numpy as np
from PIL import Image
from ultralytics import YOLO
from thermal.causal_motion import CausalThermalTracker

ROOT = Path(r"C:\Users\andre\C-UAS")
BASE = ROOT / "lab_capture"
OUTPUT = BASE / "thermal_model_comparison"
WEIGHTS = BASE / (
    "thermal_training_runs/real_thermal_cpu_v1/weights/best.pt"
)

YOLO_CONF = 0.25
MATCH_MARGIN = 2
GT_IOU = 0.50

RECORDINGS = [
    ("drone_motion_02", "heldout_positive", True),
    ("background_indoor_01", "train_negative", False),
    ("background_independent_02", None, False),
]

def point_in_box(x, y, box, margin=0):
    return (
        box[0]-margin <= x <= box[2]+margin
        and box[1]-margin <= y <= box[3]+margin
    )

def iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0, x2-x1)*max(0, y2-y1)
    area_a = max(0, a[2]-a[0])*max(0, a[3]-a[1])
    area_b = max(0, b[2]-b[0])*max(0, b[3]-b[1])
    union = area_a+area_b-inter
    return inter/union if union else 0

def load_labels(path):
    assert path.is_file(), path
    boxes = []
    for line in path.read_text().splitlines():
        cls, xc, yc, w, h = map(float, line.split())
        assert cls == 0
        boxes.append((
            (xc-w/2)*160, (yc-h/2)*120,
            (xc+w/2)*160, (yc+h/2)*120
        ))
    return boxes

def thermal_to_rgb(frame):
    lo, hi = np.percentile(frame, (2, 98))
    if hi <= lo:
        gray = np.zeros(frame.shape, dtype=np.uint8)
    else:
        gray = np.clip(
            (frame.astype(np.float32)-lo) *
            (255.0/(hi-lo)), 0, 255
        ).astype(np.uint8)
    return np.repeat(gray[:, :, None], 3, axis=2)

def combine(tracks, boxes, scores):
    # Return evidence-aware candidates without using ground truth.
    candidates = [
        {
            "source": "MOTION",
            "x": float(t["x"]),
            "y": float(t["y"]),
            "box": None,
            "score": None,
            "track_id": t.get("track_id"),
        }
        for t in tracks
    ]

    used_tracks = set()

    for box, score in sorted(
        zip(boxes, scores),
        key=lambda item: item[1],
        reverse=True
    ):
        if score < YOLO_CONF:
            continue

        matching_tracks = [
            i for i, candidate in enumerate(candidates)
            if i not in used_tracks
            and candidate["source"] == "MOTION"
            and point_in_box(
                candidate["x"], candidate["y"],
                box, MATCH_MARGIN
            )
        ]

        if matching_tracks:
            i = matching_tracks[0]
            candidates[i]["source"] = "BOTH"
            candidates[i]["box"] = box
            candidates[i]["score"] = score
            used_tracks.add(i)
        else:
            candidates.append({
                "source": "YOLO",
                "x": (box[0]+box[2])/2,
                "y": (box[1]+box[3])/2,
                "box": box,
                "score": score,
                "track_id": None,
            })

    return candidates

def candidate_matches(candidate, gt):
    motion_match = (
        candidate["source"] in ("MOTION", "BOTH")
        and point_in_box(
            candidate["x"], candidate["y"],
            gt, MATCH_MARGIN
        )
    )

    yolo_match = (
        candidate["source"] in ("YOLO", "BOTH")
        and candidate["box"] is not None
        and iou(candidate["box"], gt) >= GT_IOU
    )

    return motion_match or yolo_match

def evaluate_candidates(candidates, truth):
    # One-to-one matching, so duplicate candidates count as false.
    matched_gt = set()
    tp = 0
    fp = 0

    for candidate in candidates:
        available = [
            i for i, gt in enumerate(truth)
            if i not in matched_gt
            and candidate_matches(candidate, gt)
        ]

        if available:
            matched_gt.add(available[0])
            tp += 1
        else:
            fp += 1

    fn = len(truth)-len(matched_gt)
    return tp, fp, fn

print("===== LAB-28 =====")
print("ACTUAL HYBRID THERMAL CANDIDATE POLICY")
print("YOLO threshold:", YOLO_CONF)
print("Match margin:", MATCH_MARGIN)

assert WEIGHTS.is_file(), WEIGHTS
model = YOLO(str(WEIGHTS))
OUTPUT.mkdir(parents=True, exist_ok=True)

rows = []
totals = {}

for recording, image_folder, has_gt in RECORDINGS:
    raw_path = BASE / f"{recording}.y16"
    assert raw_path.is_file(), raw_path

    raw = np.fromfile(raw_path, dtype="<u2")
    assert raw.size == 540*120*160, raw_path
    frames = raw.reshape(540,120,160)

    tracker = CausalThermalTracker()
    tracked = {}

    # Process every raw frame, chronologically.
    for i, frame in enumerate(frames):
        result = tracker.update(frame)
        if i % 9 == 0:
            tracked[i] = result["tracks"]

    # Use the original extracted PNGs where available.
    # Otherwise, reproduce the percentile stretch on raw frames.
    sources = []
    for i in range(0, 540, 9):
        if image_folder is not None:
            path = (
                BASE / "dataset_candidates" /
                image_folder / f"{recording}_{i:04d}.png"
            )
            assert path.is_file(), path
            sources.append(str(path))
        else:
            sources.append(thermal_to_rgb(frames[i]))

    results = model.predict(
        source=sources,
        imgsz=320,
        conf=0.001,
        device="cpu",
        verbose=False,
    )

    assert len(results) == 60

    stats = Counter()

    for sample, result in enumerate(results):
        frame_idx = sample*9
        tracks = tracked[frame_idx]

        boxes = result.boxes.xyxy.cpu().tolist()
        scores = result.boxes.conf.cpu().tolist()

        candidates = combine(tracks, boxes, scores)

        if has_gt:
            label_path = (
                BASE / "annotations/heldout_positive" /
                f"{recording}_{frame_idx:04d}.txt"
            )
            truth = load_labels(label_path)
        else:
            truth = []

        tp, fp, fn = evaluate_candidates(
            candidates, truth
        )

        stats["frames"] += 1
        stats["positive_frames"] += bool(truth)
        stats["negative_frames"] += not bool(truth)
        stats["tp"] += tp
        stats["fp"] += fp
        stats["fn"] += fn
        stats["frames_localized"] += bool(tp)
        stats["alarm_frames"] += bool(candidates)

        for candidate in candidates:
            stats[f"source_{candidate['source']}"] += 1

        rows.append({
            "recording": recording,
            "frame": frame_idx,
            "gt_count": len(truth),
            "candidate_count": len(candidates),
            "motion_count": sum(
                c["source"] == "MOTION"
                for c in candidates
            ),
            "yolo_count": sum(
                c["source"] == "YOLO"
                for c in candidates
            ),
            "both_count": sum(
                c["source"] == "BOTH"
                for c in candidates
            ),
            "tp": tp,
            "fp": fp,
            "fn": fn,
        })

    totals[recording] = stats

    print(f"\n=== {recording} ===")
    print("Sampled frames:", stats["frames"])
    print("Positive frames:", stats["positive_frames"])
    print("Negative frames:", stats["negative_frames"])
    print("TP:", stats["tp"])
    print("FP candidate observations:", stats["fp"])
    print("FN:", stats["fn"])
    print(
        "Positive frames localized:",
        stats["frames_localized"]
    )
    print(
        "Frames with candidate alarms:",
        stats["alarm_frames"]
    )
    print(
        "Candidate sources:",
        {
            k.replace("source_",""):v
            for k,v in stats.items()
            if k.startswith("source_")
        }
    )

positive = totals["drone_motion_02"]
recall = (
    positive["tp"] /
    (positive["tp"]+positive["fn"])
    if positive["tp"]+positive["fn"] else 0
)
precision = (
    positive["tp"] /
    (positive["tp"]+positive["fp"])
    if positive["tp"]+positive["fp"] else 0
)

print("\n=== HYBRID SUMMARY ===")
print("Distant drone recall:", f"{recall:.1%}")
print("Distant recording precision:", f"{precision:.1%}")
print(
    "Localized positive frames:",
    positive["frames_localized"], "/ 58"
)

for name in (
    "background_indoor_01",
    "background_independent_02",
):
    s = totals[name]
    print(
        f"{name} candidate alarm frames:",
        s["alarm_frames"], "/ 60"
    )

csv_path = OUTPUT / "hybrid_policy_metrics.csv"
with csv_path.open("w", newline="") as f:
    writer = csv.DictWriter(
        f, fieldnames=rows[0].keys()
    )
    writer.writeheader()
    writer.writerows(rows)

print("\nSaved:", csv_path)
print("PASS: LAB-28")
