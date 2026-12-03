#!/usr/bin/env python3
"""Re-detect only the ball in an existing detections file (detect_match.py output), with trained ball models.

Players, teams and camera views are kept as they are; only frame['balls'] is replaced.  The video is read once,
in order, and only the frames already in the file are passed to the model(s).

  python redo_balls.py game.mp4 full_detections.pkl.gz --model A=model_A/best.pt --model B=model_B/best.pt --out balls
writes balls/detections_A.pkl.gz, balls/detections_B.pkl.gz (same format as the input).
"""
import argparse, gzip, os, pickle, time
import cv2


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('video'); ap.add_argument('detections')
    ap.add_argument('--model', action='append', required=True, help='NAME=path/best.pt (repeat for several models)')
    ap.add_argument('--imgsz', type=int, default=1536); ap.add_argument('--conf', type=float, default=0.1)
    ap.add_argument('--out', default='balls')
    ap.add_argument('--within', help='CSV with start,end columns (seconds): detect only inside these intervals, other frames get no balls')
    a = ap.parse_args()
    from ultralytics import YOLO
    models = {k: YOLO(v) for k, v in (m.split('=', 1) for m in a.model)}
    data = pickle.load(gzip.open(a.detections))
    frames = data['frames']
    cap = cv2.VideoCapture(a.video); vfps = cap.get(cv2.CAP_PROP_FPS) or data['meta'].get('fps', 30)
    iv = None
    if a.within:
        import csv
        iv = [(float(r['start']), float(r['end'])) for r in csv.DictReader(open(a.within))]
    want = {}
    for i, f in enumerate(frames):
        if iv is not None and not any(s <= f['t'] <= e for s, e in iv):
            continue
        want.setdefault(int(round(f['t'] * vfps)), []).append(i)
    last = max(want); out = {k: [None] * len(frames) for k in models}
    fi, done, t0 = 0, 0, time.time()
    while fi <= last:
        if fi not in want:
            if not cap.grab(): break
            fi += 1; continue
        ok, img = cap.read()
        if not ok: break
        for k, m in models.items():
            r = m.predict(img, imgsz=a.imgsz, conf=a.conf, verbose=False)[0]
            b = [(*x, float(c)) for x, c in zip(r.boxes.xyxy.cpu().numpy().tolist(), r.boxes.conf.cpu().numpy())]
            for i in want[fi]: out[k][i] = b
        done += 1; fi += 1
        if done % (2000 if not a.within else 500) == 0:
            print(f'{done}/{len(want)} frames, video {fi / vfps / 60:.1f} min, {time.time() - t0:.0f}s', flush=True)
    os.makedirs(a.out, exist_ok=True)
    for k in models:
        miss = sum(b is None for b in out[k])
        nf = [dict(f, balls=b if b is not None else []) for f, b in zip(frames, out[k])]
        meta = dict(data['meta'], ball_model=a.model, ball_conf=a.conf)
        p = os.path.join(a.out, f'detections_{k}.pkl.gz')
        pickle.dump(dict(meta=meta, frames=nf), gzip.open(p, 'wb'))
        print(k, '->', p, 'frames without a read:', miss, flush=True)


if __name__ == '__main__':
    main()
