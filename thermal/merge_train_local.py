from pathlib import Path
from collections import Counter, defaultdict
from shutil import copy2
import csv
import os

from ultralytics import YOLO
import torch

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = ROOT / "data/thermal/yolo"
NEGATIVES = ROOT / "data/thermal/hard_negatives_staging"
MERGED = ROOT / "data/thermal/yolo_expanded"
RUNS = ROOT / "runs/thermal"
SPLITS = ("train", "val", "test")

os.chdir(ROOT)

def report(message):
    print(message, flush=True)

report("===== 7.7.9 MERGING THERMAL DATASETS =====")

with (NEGATIVES / "manifest.csv").open(newline="") as f:
    records = list(csv.DictReader(f))

assert len(records) == 1500
counts = Counter()
groups = defaultdict(set)

for row in records:
    groups[row["video_id"]].add(row["split"])
    counts[row["split"]] += 1

assert len(groups) == 206
assert all(len(splits) == 1 for splits in groups.values())
assert [counts[s] for s in SPLITS] == [888, 306, 306]

expected = {
    "train": (1000, 888),
    "val": (450, 306),
    "test": (600, 306),
}

for split in SPLITS:
    for kind in ("images", "labels"):
        (MERGED / kind / split).mkdir(
            parents=True, exist_ok=True
        )

    original_images = sorted(
        (ORIGINAL / "images" / split).glob("*.jpg")
    )
    negative_images = sorted(
        (NEGATIVES / "images" / split).glob("*.jpg")
    )

    assert len(original_images) == expected[split][0]
    assert len(negative_images) == expected[split][1]

    for source, images_root, labels_root in (
        ("original", ORIGINAL / "images" / split,
         ORIGINAL / "labels" / split),
        ("negative", NEGATIVES / "images" / split,
         NEGATIVES / "labels" / split),
    ):
        files = original_images if source == "original" else negative_images

        for image in files:
            label = labels_root / (image.stem + ".txt")
            assert label.is_file(), f"Missing label: {label}"

            if source == "negative":
                assert not label.read_text().strip(), label

            dest_image = MERGED / "images" / split / image.name
            dest_label = MERGED / "labels" / split / label.name

            if dest_image.exists() or dest_label.exists():
                # Only reuse a previously copied file if identical.
                if not (
                    dest_image.is_file()
                    and dest_label.is_file()
                    and dest_image.read_bytes() == image.read_bytes()
                    and dest_label.read_bytes() == label.read_bytes()
                ):
                    raise RuntimeError(
                        f"File collision or changed source: {image.name}"
                    )
            else:
                copy2(image, dest_image)
                copy2(label, dest_label)

    actual_images = sorted(
        (MERGED / "images" / split).glob("*.jpg")
    )
    actual_labels = sorted(
        (MERGED / "labels" / split).glob("*.txt")
    )

    total = sum(expected[split])
    assert len(actual_images) == total, (
        split, len(actual_images), total
    )
    assert len(actual_labels) == total

    assert {p.stem for p in actual_images} == {
        p.stem for p in actual_labels
    }

    report(f"{split}: {total} images and labels verified")

# Absolute dataset path valid on AndrewsLaptop.
yaml_path = MERGED / "data.yaml"
yaml_path.write_text(
    f"path: {MERGED.resolve().as_posix()}\n"
    "train: images/train\n"
    "val: images/val\n"
    "test: images/test\n"
    "names:\n"
    "  0: drone\n"
)

report("Merged dataset: " + str(MERGED))
report("PASS: 7.7.9 dataset merge complete")

report("===== 7.7.10 FULL THERMAL CPU TRAINING =====")
report(f"PyTorch: {torch.__version__}")
report("Device: CPU")
report("Architecture: YOLOv8n")
report("Epochs: 50")
report("Input resolution: 640")
report("Batch size: 4")
report("Early stopping: disabled")
report("Training images: 1888")
report("Validation images: 756")
report("Held-out test images: 906")

model = YOLO("yolov8n.pt")

model.train(
    data=str(yaml_path),
    epochs=50,
    imgsz=640,
    batch=4,
    device="cpu",
    workers=0,
    optimizer="AdamW",
    lr0=0.001,
    patience=10,
    amp=False,
    save=True,
    save_period=5,
    project=str(RUNS),
    name="expanded_cpu_full",
    exist_ok=False,
    seed=42,
    plots=True,
)

report("PASS: 7.7.10 full thermal training completed")
