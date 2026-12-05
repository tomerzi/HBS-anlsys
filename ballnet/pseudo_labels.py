#!/usr/bin/env python3
"""Pseudo-labels for the ball network: frames where the tracker is sure, as extra (automatic) training data.

  python ballnet/pseudo_labels.py results/full_match/detections_ballA.pkl.gz --out results/ballnet/pseudo.csv

"Sure" = the model found exactly one ball in the frame and the tracker picked that detection (not filled in).
Only frames inside the analysed goal-view stretches of live play (no warm-up, half-time or after the final whistle),
every --step-th analysed frame, and none within 0.5 s of a human label (those are the honest labels).
Columns: t, frame (video frame number), x, y (1920x1080 px).
"""
import argparse, bisect, csv, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import analyze_events as ae
from ball_truth import load_truth

FPS = 30000 / 1001


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('detections'); ap.add_argument('--out', default='results/ballnet/pseudo.csv')
    ap.add_argument('--step', type=int, default=3)
    a = ap.parse_args()
    truth = load_truth(); ae.ANCHORS = truth or None; tk = sorted(truth)
    data = ae.load(a.detections)
    data['frames'] = [f for f in data['frames'] if f['t'] < ae.MATCH_END]
    rows, n = [], 0
    for st in ae.stretches(data['frames']):
        g = ae.stretch_goal(st)
        if not g:
            continue
        for f, b in zip(st, ae.build(st, g)):
            ball = b and b['ball']
            if not (ball and ball[4] and len(f['balls']) == 1):
                continue
            n += 1
            if n % a.step:
                continue
            t = f['t']; j = bisect.bisect_left(tk, t - 0.5)
            if j < len(tk) and abs(tk[j] - t) < 0.5:
                continue
            rows.append((round(t, 3), int(round(t * FPS)), round(ball[2], 1), round(ball[3], 1)))
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    with open(a.out, 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['t', 'frame', 'x', 'y']); w.writerows(rows)
    print(f'{len(rows)} pseudo-labels ({n} sure frames) -> {a.out}')


if __name__ == '__main__':
    main()
