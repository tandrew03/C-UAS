"""Initial YOLO evaluation on 15 real PureThermal preview frames."""

from pathlib import Path
from collections import defaultdict
import csv

import numpy as np
from PIL import Image, ImageDraw
import torch
from ultralytics import YOLO

ROOT = Path.cwd()
PREVIEWS = ROOT / "logs/thermal_previews"
WEIGHTS = ROOT / "runs/thermal/expanded_cpu_full/weights/best.pt"
OUTPUT = ROOT / "logs/thermal_inference"

OUTPUT.mkdir(parents=True, exist_ok=True)

torch.set_num_threads(2)

assert WEIGHTS.is_file(), f"Missing model: {WEIGHTS}"

paths = sorted(PREVIEWS.glob("20261119_*.png"))
assert len(paths) == 15, f"Expected 15 preview images, found {len(paths)}"

print("===== CHECKPOINT 9.1.3: THERMAL YOLO INFERENCE =====")
print("Model:", WEIGHTS)
print("Preview images:", len(paths))

model = YOLO(str(WEIGHTS))
print("Classes:", model.names)

rows = []
summary = defaultdict(lambda: {"frames": 0, "detected_010": 0, "detected_050": 0})

for path in paths:
    # Keep the same grayscale intensity in all three RGB channels.
    image = Image.open(path).convert("RGB")

    result = model.predict(
        source=np.asarray(image),
        imgsz=640,
        conf=0.10,
        iou=0.5,
        device="cpu",
        verbose=False,
    )[0]

    boxes = result.boxes
    scores = boxes.conf.cpu().numpy().tolist()
    xyxy = boxes.xyxy.cpu().numpy().tolist()

    n010 = len(scores)
    n050 = sum(p >= 0.50 for p in scores)
    max_conf = max(scores, default=0.0)

    # Session name is filename minus _05s/_15s/_25s.
    session = path.stem.rsplit("_", 1)[0]
    summary[session]["frames"] += 1
    summary[session]["detected_010"] += int(n010 > 0)
    summary[session]["detected_050"] += int(n050 > 0)

    annotated = image.resize((640, 480))
    draw = ImageDraw.Draw(annotated)

    for box, confidence in zip(xyxy, scores):
        x1, y1, x2, y2 = [v * 4 for v in box]

        color = (0, 255, 0) if confidence >= 0.5 else (255, 190, 0)

        draw.rectangle(
            (x1, y1, x2, y2),
            outline=color,
            width=2,
        )
        draw.text(
            (x1, max(0, y1 - 14)),
            f"{confidence:.2f}",
            fill=color,
        )

    annotated.save(OUTPUT / f"{path.stem}_pred.png")

    rows.append({
        "image": path.name,
        "session": session,
        "detections_conf010": n010,
        "detections_conf050": n050,
        "max_confidence": round(max_conf, 5),
    })

    print(
        f"{path.name} | "
        f"boxes@0.10={n010} | "
        f"boxes@0.50={n050} | "
        f"max_conf={max_conf:.4f}",
        flush=True,
    )

csv_path = OUTPUT / "preview_predictions.csv"

with csv_path.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

print("\n===== RESULTS BY SESSION =====")
print("Session | Frames | Detected @0.10 | Detected @0.50")

for session, data in sorted(summary.items()):
    print(
        f"{session} | "
        f"{data['frames']} | "
        f"{data['detected_010']} | "
        f"{data['detected_050']}"
    )

print("\nPrediction CSV:", csv_path)
print("Annotated images:", OUTPUT)
print("PASS: Initial real-world YOLO inference complete")
