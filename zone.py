import cv2
import numpy as np
from ultralytics import YOLO

model = YOLO("yolo26n.pt")
last_seen = {}
frame_no = 0
GRACE = 5 
zone = None

for result in model.track(source="people-detection.mp4", classes=[0], device=0, stream=True, verbose=False):
    frame_no += 1
    frame = result.plot()

    if zone is None: # right half of the frame
        h, w = frame.shape[:2]
        zone = np.array([[w//2, 0], [w-1, 0], [w-1, h-1], [w//2, h-1]], np.int32)

    now = set()
    if result.boxes.id is not None:
        for box, pid in zip(result.boxes.xyxy.tolist(), result.boxes.id.int().tolist()):
            x1, y1, x2, y2 = box
            feet = ((x1 + x2) / 2, y2)
            if cv2.pointPolygonTest(zone, feet, False) >= 0:
                now.add(pid)

    for pid in now:
        if pid not in last_seen:
            print(f"ID {pid} entered")
        last_seen[pid] = frame_no

    for pid, seen in list(last_seen.items()):
        if frame_no - seen > GRACE:
            print(f"ID {pid} left")
            del last_seen[pid]
    inside = now

    cv2.polylines(frame, [zone], True, (0, 0, 255), 2)
    cv2.imshow("zone", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cv2.destroyAllWindows()