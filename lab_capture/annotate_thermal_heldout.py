from pathlib import Path
import cv2

ROOT = Path(r"C:\Users\andre\C-UAS")
SOURCE = ROOT / "lab_capture/dataset_candidates/heldout_positive"
LABELS = ROOT / "lab_capture/annotations/heldout_positive"
LABELS.mkdir(parents=True, exist_ok=True)

images = sorted(SOURCE.glob("*.png"))
assert images, "No training images found"

scale = 4
boxes = []
start = None
drag = None

def on_mouse(event, x, y, flags, userdata):
    global start, drag, boxes
    x = max(0, min(x // scale, 159))
    y = max(0, min(y // scale, 119))

    if event == cv2.EVENT_LBUTTONDOWN:
        start = (x, y)
        drag = None

    elif event == cv2.EVENT_MOUSEMOVE and start is not None:
        drag = (x, y)

    elif event == cv2.EVENT_LBUTTONUP and start is not None:
        x1, y1 = start
        x2, y2 = x, y
        left, right = sorted((x1, x2))
        top, bottom = sorted((y1, y2))
        if right > left and bottom > top:
            boxes.append((left, top, right, bottom))
        start = None
        drag = None

def save_labels(path, items):
    lines = []
    for x1, y1, x2, y2 in items:
        xc = ((x1 + x2) / 2) / 160
        yc = ((y1 + y2) / 2) / 120
        w = (x2 - x1) / 160
        h = (y2 - y1) / 120
        lines.append(f"0 {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")

    path.write_text("\n".join(lines) + ("\n" if lines else ""))

cv2.namedWindow("Thermal Annotation", cv2.WINDOW_AUTOSIZE)
cv2.setMouseCallback("Thermal Annotation", on_mouse)

print("===== LAB-16 =====")
print("DRAG: draw drone box")
print("SPACE: save and next image")
print("N: save image with NO drone")
print("U: undo last box")
print("Q: quit safely; progress is preserved")

for i, path in enumerate(images):
    label_path = LABELS / (path.stem + ".txt")

    if label_path.exists():
        continue

    frame = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    assert frame is not None
    boxes = []
    start = None
    drag = None

    while True:
        display = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        display = cv2.resize(
            display, (640, 480),
            interpolation=cv2.INTER_NEAREST
        )

        for x1, y1, x2, y2 in boxes:
            cv2.rectangle(
                display,
                (x1*scale, y1*scale),
                (x2*scale, y2*scale),
                (0,255,0), 2
            )

        if start is not None and drag is not None:
            cv2.rectangle(
                display,
                (start[0]*scale, start[1]*scale),
                (drag[0]*scale, drag[1]*scale),
                (0,255,255), 1
            )

        cv2.putText(
            display,
            f"{i+1}/{len(images)} | boxes={len(boxes)}",
            (8,22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55, (0,255,255), 1
        )

        cv2.imshow("Thermal Annotation", display)
        key = cv2.waitKey(30) & 0xFF

        if key == ord("u"):
            if boxes:
                boxes.pop()

        elif key == ord("n"):
            save_labels(label_path, [])
            break

        elif key == 32:
            if boxes:
                save_labels(label_path, boxes)
                break
            else:
                print("Draw a box, or press N for no drone")

        elif key == ord("q"):
            cv2.destroyAllWindows()
            print("Stopped safely. Existing labels preserved.")
            raise SystemExit(0)

cv2.destroyAllWindows()

positive = 0
negative = 0

for path in images:
    label_path = LABELS / (path.stem + ".txt")
    if label_path.exists():
        if label_path.read_text().strip():
            positive += 1
        else:
            negative += 1

print("Labeled drone images:", positive)
print("Images marked no drone:", negative)
print("Total:", positive + negative)
print("PASS: LAB-16")
