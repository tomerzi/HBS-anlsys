"""Pose of the shooter on every frame from the run-up to the follow-through, from the sharpened clip."""
import pickle, sys, cv2, numpy as np
from ultralytics import YOLO
SR, PER_PKL, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
TID, K0, K1 = 129, 215, 290
m = YOLO('/tmp/claude-0/s/997614822721/scratchpad/yolo/yolo11m-pose.pt')
per = pickle.load(open(PER_PKL, 'rb'))
boxes = {}
for k in range(K0, K1):
    b = next((x for x in per[k] if x[0] == TID and x[4] is not None), None)
    if b: boxes[k] = np.array(b[4], float)
ks = sorted(boxes)
def box_at(k):
    if k in boxes: return boxes[k]
    lo = [j for j in ks if j < k]; hi = [j for j in ks if j > k]
    if lo and hi:
        a, b = lo[-1], hi[0]; w = (k - a) / (b - a); return boxes[a] * (1 - w) + boxes[b] * w
    return boxes[lo[-1]] if lo else boxes[hi[0]]
cap = cv2.VideoCapture(SR); out = {}; k = 0
while True:
    ok, f = cap.read()
    if not ok or k >= K1: break
    if k >= K0:
        x1, y1, x2, y2 = box_at(k); w, h = x2 - x1, y2 - y1; cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        half = max(h, w) * 1.1
        cx1, cy1, cx2, cy2 = int(max(cx - half, 0)), int(max(cy - half, 0)), int(min(cx + half, 1920)), int(min(cy + half, 1080))
        crop = f[cy1:cy2, cx1:cx2]; sc = 448 / crop.shape[0]
        c = cv2.resize(crop, (int(crop.shape[1] * sc), 448), interpolation=cv2.INTER_CUBIC)
        r = m.predict(c, imgsz=448, conf=0.1, verbose=False)[0]
        if len(r.boxes):
            bx = r.boxes.xyxy.cpu().numpy() / sc + [cx1, cy1, cx1, cy1]
            d = [np.hypot((b[0] + b[2]) / 2 - cx, (b[1] + b[3]) / 2 - cy) for b in bx]
            j = int(np.argmin(d))
            if d[j] < h:
                kp = r.keypoints.data.cpu().numpy()[j].copy()
                kp[:, 0] = kp[:, 0] / sc + cx1; kp[:, 1] = kp[:, 1] / sc + cy1
                out[k] = dict(box=bx[j], kp=kp, track_box=box_at(k), crop=(cx1, cy1, cx2, cy2))
    k += 1
pickle.dump(out, open(OUT, 'wb')); print('frames with pose', len(out), 'of', K1 - K0)
