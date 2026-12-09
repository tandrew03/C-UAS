from pathlib import Path
import time
import torch
from ultralytics import YOLO

ROOT = Path(r"C:\Users\andre\C-UAS")
DATA = ROOT / "lab_capture/thermal_yolo_finetune/data.yaml"
WEIGHTS = ROOT / "models/thermal/best.pt"
OUTPUT = ROOT / "lab_capture/thermal_training_runs"

def main():
    print("===== LAB-18B =====", flush=True)
    print("CPU THERMAL YOLO FINE-TUNING", flush=True)

    assert DATA.is_file(), f"Missing dataset: {DATA}"
    assert WEIGHTS.is_file(), f"Missing weights: {WEIGHTS}"

    print("PyTorch:", torch.__version__, flush=True)
    print("Threads:", torch.get_num_threads(), flush=True)
    print("Checkpoint:", WEIGHTS, flush=True)

    model = YOLO(str(WEIGHTS))

    started = time.perf_counter()

    model.train(
        data=str(DATA),
        epochs=12,
        imgsz=320,
        batch=4,
        device="cpu",
        workers=0,
        optimizer="AdamW",
        lr0=0.0005,
        patience=5,
        amp=False,
        seed=42,
        plots=True,
        save=True,
        save_period=3,
        project=str(OUTPUT),
        name="real_thermal_cpu_v1",
        exist_ok=False,
    )

    elapsed = time.perf_counter() - started
    print(f"Elapsed seconds: {elapsed:.1f}", flush=True)
    print("PASS: LAB-18B TRAINING COMPLETE", flush=True)

if __name__ == "__main__":
    main()
