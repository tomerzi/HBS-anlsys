"""Pose on each tracked player: crop around its box from the 720p frame, enlarge, run the pose model.
Output per frame: {tid: (box1920, kp17x3 in 1920 coords)} for the best person in each crop."""
import sys, pickle, cv2, numpy as np
from ultralytics import YOLO
m = YOLO('yolo11m-pose.pt')
per = pickle.load(open(sys.argv[2], 'rb'))
cap = cv2.VideoCapture(sys.argv[1]); out = []; k = 0
S = 1.5; H = 320
while True:
    ok, f = cap.read()
    if not ok or k >= len(per): break
    crops, meta = [], []
    for tid, tm, u, d, box, wh, seen in per[k]:
        if box is None or not seen: continue
        x1, y1, x2, y2 = [v / S for v in box]; w, h = x2 - x1, y2 - y1
        cx1, cy1 = int(max(x1 - 0.6 * w, 0)), int(max(y1 - 0.25 * h, 0))
        cx2, cy2 = int(min(x2 + 0.6 * w, 1280)), int(min(y2 + 0.15 * h, 720))
        if cx2 - cx1 < 4 or cy2 - cy1 < 4: continue
        sc = H / (cy2 - cy1)
        c = cv2.resize(f[cy1:cy2, cx1:cx2], (max(int((cx2 - cx1) * sc), 8), H), interpolation=cv2.INTER_CUBIC)
        crops.append(c); meta.append((tid, cx1, cy1, sc, (x1, y1, x2, y2)))
    res = {}
    if crops:
        rs = m.predict(crops, imgsz=320, conf=0.2, verbose=False)
        for r, (tid, cx1, cy1, sc, bb) in zip(rs, meta):
            if not len(r.boxes): continue
            bx = r.boxes.xyxy.cpu().numpy() / sc + [cx1, cy1, cx1, cy1]
            # the person that best matches the tracked box
            def iou(a, b):
                ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1])); i = ix * iy
                return i / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i + 1e-6)
            j = int(np.argmax([iou(b, bb) for b in bx]))
            if iou(bx[j], bb) < 0.3: continue
            kp = r.keypoints.data.cpu().numpy()[j].copy()
            kp[:, 0] = (kp[:, 0] / sc + cx1) * S; kp[:, 1] = (kp[:, 1] / sc + cy1) * S
            res[tid] = (bx[j] * S, kp)
    out.append(res); k += 1
    if k % 50 == 0: print(k, flush=True)
pickle.dump(out, open('pose_crops.pkl', 'wb')); print('done', len(out))
