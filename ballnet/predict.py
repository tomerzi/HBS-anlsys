#!/usr/bin/env python3
"""Run the ball network on a stretch of video: per video frame the heatmap peak (x, y in 1920x1080 px) and its score.

  python ballnet/predict.py game.mp4 --weights results/ballnet/run1/best.pt --out pred.csv     (whole video)
  python ballnet/predict.py game.mp4 --weights results/ballnet/run1/best.pt --start 2400 --end 2412 --out pred.csv
  ... --video-out clip.mp4   also writes a clip: yellow ring = network (score >= --thr), blue = old tracker (if a
                             --tracker csv t,x,y is given), green dot = human label

Input per frame f: frames f-2, f, f+2 resized to 960x544, as in data.py.  --step 3 = the analysis rate (10 fps).
"""
import argparse, csv, os, sys
import cv2, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D
from model import TrackNetLite, peak


def predict(video, weights, start, end, step=1, bs=8, log=print):
    """[(frame, t, x, y, score)] for the video frames in [start, end] seconds."""
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = TrackNetLite().to(dev); model.load_state_dict(torch.load(weights, map_location=dev)); model.eval()
    cap = cv2.VideoCapture(video); fps = cap.get(cv2.CAP_PROP_FPS)
    if end is None:
        end = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
    f0, f1 = int(round(start * fps)), int(round(end * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0 + D.OFFS[0]); buf = {}; out = []; batch = []

    def flush():
        if not batch:
            return
        inp = torch.from_numpy(np.stack([b[1] for b in batch])).to(dev)
        with torch.no_grad(), torch.autocast(dev.type, enabled=dev.type == 'cuda'):
            pk = peak(model(inp)).tolist()
        for (f, _), (x, y, s) in zip(batch, pk):
            out.append((f, f / fps, x * D.SX, y * D.SY, s))
        batch.clear()

    for f in range(f0 + D.OFFS[0], f1 + D.OFFS[-1] + 1):
        ok, img = cap.read()
        if not ok:
            break
        buf[f] = cv2.resize(img, (D.W, D.H), interpolation=cv2.INTER_AREA)
        c = f - D.OFFS[-1]                                  # the frame whose three inputs are now all read
        if f0 <= c <= f1 and (c - f0) % step == 0 and all(c + o in buf for o in D.OFFS):
            batch.append((c, np.concatenate([buf[c + o].astype(np.float32) for o in D.OFFS], 2).transpose(2, 0, 1) / 255.0))
            if len(batch) == bs:
                flush(); log(f'  {len(out)} frames', flush=True)
        buf.pop(f - 6, None)
    flush()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('video'); ap.add_argument('--weights', required=True)
    ap.add_argument('--start', type=float, default=0.0); ap.add_argument('--end', type=float, help='seconds; default = end of video')
    ap.add_argument('--step', type=int, default=1); ap.add_argument('--out', required=True)
    ap.add_argument('--video-out'); ap.add_argument('--thr', type=float, default=0.5); ap.add_argument('--tracker')
    a = ap.parse_args()
    res = predict(a.video, a.weights, a.start, a.end, a.step)
    with open(a.out, 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['frame', 't', 'x', 'y', 'score'])
        w.writerows([f, round(t, 3), round(x, 1), round(y, 1), round(s, 3)] for f, t, x, y, s in res)
    print(f'{len(res)} frames -> {a.out}; score >= {a.thr}: {sum(r[4] >= a.thr for r in res)}')
    if not a.video_out:
        return
    labels = {}
    for p, ok in ((D.SEQ_CSV, ('ok', 'point')), (os.path.join(os.path.dirname(D.SEQ_CSV), 'ball_truth_labels.csv'), ('ok', 'cand', 'point'))):
        for r in csv.DictReader(open(p)):
            if r['verdict'] in ok and r['x'] and r['frame']:
                labels.setdefault(int(r['frame']), (float(r['x']), float(r['y'])))
    trk = [(float(r['t']), float(r['x']), float(r['y'])) for r in csv.DictReader(open(a.tracker))] if a.tracker else []
    cap = cv2.VideoCapture(a.video); fps = cap.get(cv2.CAP_PROP_FPS); cap.set(cv2.CAP_PROP_POS_FRAMES, res[0][0])
    vw = cv2.VideoWriter(a.video_out, cv2.VideoWriter_fourcc(*'mp4v'), fps / a.step, (1280, 720)); k = 1920 / 1280
    hit = n = thit = 0
    for f, t, x, y, s in res:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f) if a.step > 1 else None
        ok, img = cap.read()
        if not ok:
            break
        img = cv2.resize(img, (1280, 720), interpolation=cv2.INTER_AREA)
        near = min(trk, key=lambda r: abs(r[0] - t), default=None)
        tb = near[1:] if near and abs(near[0] - t) <= 0.06 else None
        if tb:
            cv2.circle(img, (int(tb[0] / k), int(tb[1] / k)), 9, (255, 120, 0), 2)
        if s >= a.thr:
            cv2.circle(img, (int(x / k), int(y / k)), 14, (0, 255, 255), 2)
        if f in labels:
            lx, ly = labels[f]; cv2.circle(img, (int(lx / k), int(ly / k)), 3, (0, 255, 0), -1); n += 1
            hit += s >= a.thr and np.hypot(x - lx, y - ly) <= D.HIT_PX
            thit += bool(tb) and np.hypot(tb[0] - lx, tb[1] - ly) <= D.HIT_PX
        cv2.rectangle(img, (0, 0), (560, 30), (0, 0, 0), -1)
        m, sec = divmod(t, 60)
        cv2.putText(img, f'{int(m // 60)}:{int(m % 60):02d}:{sec:05.2f}   network score {s:.2f}' + ('' if s >= a.thr else '  (no ball)'),
                    (8, 21), 0, 0.6, (0, 255, 255) if s >= a.thr else (160, 160, 160), 2)
        vw.write(img)
    vw.release()
    print(f'{a.video_out}: labelled frames {n}, network hit {hit}, tracker hit {thit}')


if __name__ == '__main__':
    main()
