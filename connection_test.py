'''import cv2
cap = cv2.VideoCapture('rtsp://192.168.137.157:8080/h264_ulaw.sdp')
ret, frame = cap.read()
print('Frame shape:', frame.shape if ret else 'FAILED')
cap.release()'''

'''from ultralytics import YOLO
model = YOLO('yolov8n.pt')  # downloads ~6MB on first run
print('Model loaded:', model.info())'''

'''import cv2
from ultralytics import YOLO
import time

model = YOLO('yolov8n.pt')
cap = cv2.VideoCapture('rtsp://192.168.137.157:8080/h264_ulaw.sdp')

for i in range(10):
    ret, frame = cap.read()
    if not ret: break
    t0 = time.time()
    results = model.predict(frame, classes=[0], conf=0.5, verbose=False)
    ms = (time.time() - t0) * 1000
    boxes = results[0].boxes
    print(f'Frame {i}: {len(boxes)} persons detected in {ms:.1f}ms')

cap.release()'''

'''import torch
print(torch.cuda.is_available(), torch.cuda.get_device_name(0))'''

'''import cv2, time
from ultralytics import YOLO

model = YOLO('yolov8s.pt')  # use 's' on GPU, not 'n'
cap = cv2.VideoCapture('rtsp://192.168.24.155:8080/h264_ulaw.sdp')

for i in range(10):
    ret, frame = cap.read()
    t0 = time.time()
    results = model.predict(frame, classes=[0], conf=0.5, 
                            device='cuda:0', half=True, verbose=False)
    ms = (time.time() - t0) * 1000
    print(f'Frame {i}: {ms:.1f}ms on GPU')

cap.release()'''

# smoke_test.py — run this to verify everything works end-to-end
import cv2, json, time
from ultralytics import YOLO
from shapely.geometry import Point, Polygon
from collections import deque
from dotenv import dotenv_values

config = dotenv_values(".env")
RTSP  = config["RTSP_URL"]
MODEL = config.get("YOLO_MODEL", "yolov8n.pt")
SKIP  = int(config.get("FRAME_SKIP", "3"))

# Load zone
zones_cfg = json.load(open("config/zones.json"))
zone_poly  = Polygon(zones_cfg["zones"][0]["polygon"])

model  = YOLO(MODEL)
cap    = cv2.VideoCapture(RTSP)
buffer = deque(maxlen=300)
frame_n = 0

print(f"Smoke test started. RTSP: {RTSP}")
print("Walk in front of the camera. Press Ctrl+C to stop.\n")

while True:
    ret, frame = cap.read()
    if not ret:
        print("[WARN] Frame read failed — stream may have dropped")
        time.sleep(1); continue

    buffer.append(frame.copy())
    frame_n += 1

    if frame_n % SKIP != 0:
        continue

    results = model.predict(frame, classes=[0], conf=0.5, verbose=False)
    boxes   = results[0].boxes

    for box in boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        cx = (x1 + x2) / 2
        cy = y2  # feet

        if zone_poly.contains(Point(cx, cy)):
            ts = time.strftime("%H:%M:%S")
            conf = box.conf[0].item()
            print(f"[{ts}] *** INTRUSION DETECTED *** conf={conf:.2f} feet=({cx:.0f},{cy:.0f})")
            # Phase 4 will save snapshot + clip here

cap.release()