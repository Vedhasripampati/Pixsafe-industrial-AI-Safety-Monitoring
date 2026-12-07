import csv
import time
from datetime import datetime
from pathlib import Path

import cv2
from ultralytics import YOLO

MODEL = "best.pt" if Path("best.pt").exists() else "yolo11n.pt"
SOURCE = 0                      # 0 = webcam, or "site.mp4"
ZONE = (300, 100, 640, 500)    # x1, y1, x2, y2
HOLD_SECONDS = 2
COOLDOWN_SECONDS = 30
MISSING_PPE = {"no-hardhat", "no-safety vest"}  # match your model's class names

model = YOLO(MODEL)
print("Model classes:", model.names)

Path("snapshots").mkdir(exist_ok=True)
log = Path("violations.csv")
if not log.exists():
    log.write_text("time,type,image\n")

first_seen, last_saved = {}, {}
cap = cap = cv2.VideoCapture(SOURCE, cv2.CAP_DSHOW)
if not cap.isOpened():
    raise SystemExit("Cannot open camera or video. Check SOURCE.")

while True:
    ok, frame = cap.read()
    if not ok:
        break

    result = model(frame, conf=0.5, verbose=False)[0]
    view = result.plot()
    found = set()

    for box in result.boxes:
        name = model.names[int(box.cls)]
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        if name.lower() in MISSING_PPE:
            found.add(name)
        if name.lower() == "person":
            foot_x = (x1 + x2) // 2
            if ZONE[0] <= foot_x <= ZONE[2] and ZONE[1] <= y2 <= ZONE[3]:
                found.add("Danger zone entry")

    cv2.rectangle(view, ZONE[:2], ZONE[2:], (0, 255, 255), 2)

    now = time.time()
    first_seen = {kind: first_seen.get(kind, now) for kind in found}
    for i, kind in enumerate(sorted(found)):
        if now - first_seen[kind] < HOLD_SECONDS:
            continue
        cv2.putText(view, f"ALERT: {kind}", (20, 40 + 35 * i),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        if now - last_saved.get(kind, 0) >= COOLDOWN_SECONDS:
            stamp = datetime.now()
            image = f"snapshots/{stamp:%Y%m%d_%H%M%S}_{kind.replace(' ', '_')}.jpg"
            cv2.imwrite(image, view)
            with log.open("a", newline="") as f:
                csv.writer(f).writerow([f"{stamp:%Y-%m-%d %H:%M:%S}", kind, image])
            last_saved[kind] = now

    cv2.imshow("PixSafe", view)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()