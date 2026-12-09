"""Second look for players the tracker lost: search again where each one should be.

A player cannot jump far between frames. So for every frame where a track has no detection (a gap inside the
track, or up to EXT frames after it ends / before it starts) we predict where the player is on the pitch,
project that into the picture, and run the person detector again on an enlarged crop around it. The crop
grows with the number of frames since the player was last seen (he may have moved further), and a hit is
kept only if it is close to the prediction: within what a sprinting player covers in that time.

Output: extra detections per frame, [x1, y1, x2, y2, conf, 0] in the 1280x720 clip, to add to YOLO's.
"""
import math

import cv2, numpy as np

SC = 1.5
EXT = 20            # frames searched past each end of a track
VMAX = 8.0          # m/s, a sprint
CROP_H = 320        # crop height after enlarging


def _proj(W2I, u, d):
    p = W2I @ np.array([u, d, 1.0]); return p[0] / p[2], p[1] / p[2]


def targets(per, tracks, state_at, t_start, fps):
    """(k, tid, predicted foot (x, y) in 1920 px, box w, h, frames since last seen)."""
    out = []
    n = len(per)
    for tk in tracks:
        ks = tk['k']; seen = set(ks)
        w = float(np.median([b[2] - b[0] for b in tk['box']])); h = float(np.median([b[3] - b[1] for b in tk['box']]))
        # inside the track: interpolate on the pitch
        for a, b in zip(ks, ks[1:]):
            for k in range(a + 1, b):
                f = (k - a) / (b - a)
                i, j = ks.index(a), ks.index(b)
                u = tk['u'][i] + f * (tk['u'][j] - tk['u'][i]); d = tk['d'][i] + f * (tk['d'][j] - tk['d'][i])
                out.append((k, tk['id'], u, d, w, h, min(k - a, b - k)))
        # past the ends: run on with the recent velocity
        for side in (1, -1):
            idx = list(range(len(ks)))[::side][:6]
            k0 = ks[idx[0]]
            if len(idx) >= 3:
                dk = ks[idx[-1]] - k0 or 1
                vu = (tk['u'][idx[-1]] - tk['u'][idx[0]]) / dk; vd = (tk['d'][idx[-1]] - tk['d'][idx[0]]) / dk
            else:
                vu = vd = 0.0
            sp = math.hypot(vu, vd) * fps
            if sp > VMAX:
                vu, vd = vu * VMAX / sp, vd * VMAX / sp
            for j in range(1, EXT + 1):
                k = k0 + side * j
                if not (0 <= k < n) or k in seen:
                    continue
                out.append((k, tk['id'], tk['u'][idx[0]] + side * vu * j, tk['d'][idx[0]] + side * vd * j, w, h, j))
    res = []
    for k, tid, u, d, w, h, g in out:
        st = state_at(t_start + k / fps)
        if st is None:
            continue
        x, y = _proj(st['W2I'], u, d)
        if -w < x < 1920 + w and 0 < y < 1080 + h * 0.3:
            res.append((k, tid, (x, y), w, h, g, u, d))
    return res


def search(video, tg, model, state_at, t_start, fps, log=None):
    """Run the detector on a crop around each target. Returns {k: [[x1, y1, x2, y2, conf, 0], ...]} in 720p px."""
    by_k = {}
    for t in tg:
        by_k.setdefault(t[0], []).append(t)
    cap = cv2.VideoCapture(video); extra = {}; k = 0; done = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if k in by_k:
            st = state_at(t_start + k / fps); I2W = np.linalg.inv(st['W2I'])
            crops, meta = [], []
            for _, tid, (x, y), w, h, g, u, d in by_k[k]:
                grow = 1.0 + 0.12 * g                                   # the window widens with the gap
                hw, hh = w * (1.0 * grow), h * (0.75 * grow)
                x1, y1 = max(int((x - hw) / SC), 0), max(int((y - h - hh * 0.6) / SC), 0)
                x2, y2 = min(int((x + hw) / SC), 1280), min(int((y + hh * 0.6) / SC), 720)
                if x2 - x1 < 6 or y2 - y1 < 6:
                    continue
                s = CROP_H / (y2 - y1)
                crops.append(cv2.resize(f[y1:y2, x1:x2], (max(int((x2 - x1) * s), 16), CROP_H), interpolation=cv2.INTER_CUBIC))
                meta.append((x1, y1, s, u, d, g, x, y, w, h))
            if crops:
                rs = model.predict(crops, imgsz=416, conf=0.05, classes=[0], verbose=False)
                for r, (x1, y1, s, u, d, g, px, py, w, h) in zip(rs, meta):
                    best = None
                    for bx, cf in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                        b = bx / s + [x1, y1, x1, y1]
                        bh = (b[3] - b[1]) * SC
                        if not (0.55 * h < bh < 1.6 * h):                 # about the size of this player
                            continue
                        fx, fy = (b[0] + b[2]) / 2 * SC, b[3] * SC
                        p = I2W @ np.array([fx, fy, 1.0]); fu, fd = p[0] / p[2], p[1] / p[2]
                        lim = 1.0 + VMAX * g / fps                        # metres a sprinter covers in the gap
                        dist = math.hypot(fu - u, fd - d)
                        if dist <= lim and (best is None or dist - cf < best[0]):
                            best = (dist - cf, [*b, float(cf), 0.0])
                    if best:
                        extra.setdefault(k, []).append(best[1])
            done += 1
            if log and done % 50 == 0:
                log(f'{done}/{len(by_k)} frames')
        k += 1
    return {k: np.array(v) for k, v in extra.items()}
