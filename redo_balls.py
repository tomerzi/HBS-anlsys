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
    ap.add_argument('--every', type=int, default=500, help='progress print / checkpoint interval (frames)')
    ap.add_argument('--resume', action='store_true', help='checkpoint every 500 frames and continue from the last one')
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
    os.makedirs(a.out, exist_ok=True)
    ck = {k: os.path.join(a.out, f'partial_{k}.pkl.gz') for k in models}
    if a.resume and all(os.path.exists(c) for c in ck.values()):
        parts = {k: pickle.load(gzip.open(c)) for k, c in ck.items()}
        for k in models:
            for i, b in parts[k].items():
                out[k][i] = b
        for f_ in [f_ for f_ in want if all(out[k][i] is not None for k in models for i in want[f_])]:
            del want[f_]; done += 1
        if want:
            fi = min(want); cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        print(f'resumed: {done} frames already done, from video {fi / vfps / 60:.1f} min', flush=True)
        done_total = done + len(want)
    else:
        done_total = len(want)
    def checkpoint():
        if a.resume:
            for k in models:
                pickle.dump({i: b for i, b in enumerate(out[k]) if b is not None}, gzip.open(ck[k] + '.tmp', 'wb'))
                os.replace(ck[k] + '.tmp', ck[k])
    while want and fi <= last:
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
        if done % a.every == 0:
            checkpoint()
            print(f'{done}/{done_total} frames, video {fi / vfps / 60:.1f} min, {time.time() - t0:.0f}s', flush=True)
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
