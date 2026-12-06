#!/usr/bin/env python3
"""Network + motion model: pick the ball among several candidates using time, instead of taking the single
strongest heatmap peak per frame.

For every Anlys action (41 frames) from the given source recordings:
  1. the trained network (best.pt) gives a heatmap per frame; keep the top-K peaks (candidates) with their score
  2. a Viterbi pass over the action picks one candidate per frame (or 'no ball') minimising
        -log(score)  +  (jump between frames / SIGMA)^2   (jumps above V_MAX px per frame are forbidden)
     i.e. the ball must move continuously -- a spare ball on the other side of the pitch is not reachable
  3. both choices are scored against the labels (same hit rule as training: max(18 px, half the ball))

  python claude_runpod/multi/candidates_physics.py --weights claude_runpod/multi/runpod_run/best.pt \
      --video ANLYS_SELECTED_ACTIONS_LONG.mp4 --anlys /path/to/Anlys --sources VIDEO-2026-04-27-19-04-22.mp4
"""
import argparse, csv, math, os, sys, time
import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'ballnet'))
from model import TrackNetLite

W, H = 544, 960                     # network input for the 1080x1920 Anlys video (as in training)
S = 1080 / W                        # network px -> video px
K, MIN_SCORE = 5, 0.03
SIGMA, V_MAX, NONE_COST = 40.0, 160.0, 4.0     # video px per frame; cost of saying 'no ball'


def candidates(logits):
    p = torch.sigmoid(logits[0, 0].float())
    m = (p == F.max_pool2d(p[None, None], 9, 1, 4)[0, 0]) & (p > MIN_SCORE)
    ys, xs = torch.nonzero(m, as_tuple=True); sc = p[ys, xs]
    o = torch.argsort(sc, descending=True)[:K]
    return [(float(xs[i]) * S, float(ys[i]) * S, float(sc[i])) for i in o]


def viterbi(C):
    """C: list over frames of candidate lists.  Returns chosen (x, y, score) or None per frame."""
    states = [c + [None] for c in C]
    cost = [[(-math.log(max(s[2], 1e-6)) if s else NONE_COST) for s in st] for st in states]
    back = []
    for t in range(1, len(states)):
        prev, cur = states[t - 1], states[t]; nc, bk = [], []
        for j, b in enumerate(cur):
            best, arg = 1e18, 0
            for i, a in enumerate(prev):
                if a is None or b is None:
                    tr = 0.5
                else:
                    d = math.hypot(b[0] - a[0], b[1] - a[1])
                    tr = 1e9 if d > V_MAX else (d / SIGMA) ** 2
                v = cost[t - 1][i] + tr
                if v < best:
                    best, arg = v, i
            nc.append(best + cost[t][j]); bk.append(arg)
        cost[t] = nc; back.append(bk)
    j = int(np.argmin(cost[-1])); path = [j]
    for bk in reversed(back):
        j = bk[j]; path.append(j)
    path.reverse()
    return [states[t][j] for t, j in enumerate(path)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--weights', required=True); ap.add_argument('--video', required=True)
    ap.add_argument('--anlys', required=True); ap.add_argument('--sources', nargs='+', required=True)
    ap.add_argument('--labels', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ball_labels_all.csv'))
    ap.add_argument('--out', default='candidates_physics.csv')
    a = ap.parse_args()
    src = {int(r['long_video_frame']): r['source_video'] for r in
           csv.DictReader(open(os.path.join(a.anlys, 'all_ball_tracking_frames_FINAL_MANUAL_MERGED.csv'), encoding='utf-8-sig'))}
    lab = {int(r['frame']): r for r in csv.DictReader(open(a.labels)) if r['video_id'] == 'anlys_actions'}
    starts = sorted({f - f % 41 for f, s in src.items() if s in a.sources})
    model = TrackNetLite(); model.load_state_dict(torch.load(a.weights, map_location='cpu')); model.eval()
    cap = cv2.VideoCapture(a.video); rows = []; t0 = time.time()
    for k, st in enumerate(starts):
        cap.set(cv2.CAP_PROP_POS_FRAMES, st)
        fr = [cv2.resize(cap.read()[1], (W, H), interpolation=cv2.INTER_AREA) for _ in range(41)]
        T = list(range(2, 39)); C = []
        with torch.no_grad():
            for t in T:
                x = np.concatenate([fr[t - 2], fr[t], fr[t + 2]], 2).transpose(2, 0, 1)[None].astype(np.float32) / 255
                C.append(candidates(model(torch.from_numpy(x))))
        path = viterbi(C)
        for t, c, p in zip(T, C, path):
            f = st + t; r = lab.get(f)
            if r is None or r['ball'] != '1':
                continue
            lx, ly = float(r['x']), float(r['y']); hit = max(18, 0.5 * max(float(r['w'] or 0), float(r['h'] or 0)))
            top = c[0] if c else None
            ok = lambda q: q is not None and math.hypot(q[0] - lx, q[1] - ly) <= hit
            rows.append(dict(frame=f, source=src[f], split=r['split'], trust=r['trust'], label_x=lx, label_y=ly,
                             n_cand=len(c), any_ok=int(any(ok(q) for q in c)), top_ok=int(ok(top)), path_ok=int(ok(p)),
                             top_x=top and round(top[0]), top_y=top and round(top[1]), path_x=p and round(p[0]), path_y=p and round(p[1])))
        print(f'action {k + 1}/{len(starts)}  {time.time() - t0:.0f} s', flush=True)
    with open(a.out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, rows[0].keys()); w.writeheader(); w.writerows(rows)
    for name, R in (('all', rows), ('val', [r for r in rows if r['split'] == 'val'])):
        if R:
            print(f'{name:4s} {len(R)} labelled frames | strongest peak {np.mean([r["top_ok"] for r in R]):.1%} | '
                  f'motion-model path {np.mean([r["path_ok"] for r in R]):.1%} | ball among the {K} candidates {np.mean([r["any_ok"] for r in R]):.1%}')


if __name__ == '__main__':
    main()
