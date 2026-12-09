from pathlib import Path
import torch
from ultralytics import YOLO

ROOT = Path(r"C:\Users\andre\C-UAS")
DATA = ROOT / "lab_capture/thermal_yolo_finetune/data.yaml"
WEIGHTS = ROOT / "models/thermal/best.pt"
OUTPUT = ROOT / "lab_capture/thermal_training_runs"

def main():
    print("===== LAB-18 =====", flush=True)
    print("REAL PURETHERMAL YOLO FINE-TUNING", flush=True)

    assert DATA.is_file(), f"Missing dataset: {DATA}"
    assert WEIGHTS.is_file(), f"Missing checkpoint: {WEIGHTS}"

    print("PyTorch:", torch.__version__, flush=True)
    print("CUDA available:", torch.cuda.is_available(), flush=True)

    if not torch.cuda.is_available():
        raise SystemExit(
            "CUDA unavailable on this computer. "
            "Do not start CPU training. "
            "Transfer dataset to GPU desktop first."
        )

    print("GPU:", torch.cuda.get_device_name(0), flush=True)

    model = YOLO(str(WEIGHTS))

    model.train(
        data=str(DATA),
        epochs=30,
        imgsz=640,
        batch=8,
        device=0,
        workers=2,
        optimizer="AdamW",
        lr0=0.0001,
        patience=10,
        amp=True,
        seed=42,
        plots=True,
        save=True,
        save_period=5,
        project=str(OUTPUT),
        name="real_thermal_finetune_v1",
        exist_ok=False,
    )

    print("PASS: LAB-18 TRAINING COMPLETE", flush=True)

if __name__ == "__main__":
    main()
