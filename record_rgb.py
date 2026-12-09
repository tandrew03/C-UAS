import cv2
import numpy as np
import urllib.request
import time
import csv

url = "http://127.0.0.1:8000/api/v1/camera/frame"
duration = 60
fps = 5
writer = None
start = time.monotonic()
count = 0

with open("lab_capture/final_demo/rgb_timestamps.csv", "w", newline="") as f:
    log = csv.writer(f)
    log.writerow(["frame", "timestamp_sec", "elapsed_sec"])

    try:
        while time.monotonic() - start < duration:
            tick = time.monotonic()

            try:
                with urllib.request.urlopen(url, timeout=2) as response:
                    raw = response.read()

                frame = cv2.imdecode(
                    np.frombuffer(raw, dtype=np.uint8),
                    cv2.IMREAD_COLOR
                )

                if frame is None:
                    continue

                if writer is None:
                    h, w = frame.shape[:2]
                    writer = cv2.VideoWriter(
                        "lab_capture/final_demo/rgb.mp4",
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        fps, (w, h)
                    )

                writer.write(frame)
                log.writerow([count, time.time(), time.monotonic()-start])
                f.flush()
                count += 1

            except Exception as e:
                print(e)

            time.sleep(max(0, 1/fps - (time.monotonic()-tick)))

    finally:
        if writer is not None:
            writer.release()

print(f"Recording complete: {count} frames")
