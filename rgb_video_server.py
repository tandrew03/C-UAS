import cv2
import time
import threading
from fastapi import FastAPI
from fastapi.responses import Response

app = FastAPI()

cap = cv2.VideoCapture("lab_capture/final_demo/rgb.mp4")

if not cap.isOpened():
    raise RuntimeError("Cannot open RGB recording")

fps = cap.get(cv2.CAP_PROP_FPS) or 5
count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
start = time.monotonic()
lock = threading.Lock()

@app.get("/api/v1/camera/frame")
def frame():
    with lock:
        index = int((time.monotonic() - start) * fps) % count
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, image = cap.read()

        if not ok:
            return Response(status_code=503)

        cv2.putText(
            image, "RGB REPLAY", (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX, 1,
            (0, 255, 255), 2
        )

        ok, jpg = cv2.imencode(".jpg", image)

        if not ok:
            return Response(status_code=503)

        return Response(
            jpg.tobytes(),
            media_type="image/jpeg",
            headers={"Cache-Control": "no-store"}
        )

@app.post("/reset")
def reset():
    global start
    start = time.monotonic()
    return {"reset": True}
