#!/usr/bin/env python3
"""Tune the ball tracker (ball_track.py / analyze_events.build) on the human ball labels.

  python tune_ball_track.py results/full_match/detections_ballA.pkl.gz

Scores every parameter setting by how many labelled frames (results/ball_models/ball_truth_labels.csv) get the
labelled ball (within 18 px) - WITHOUT anchors, so the score says how good the tracker is on its own.
Prints the table and the best setting; --anchored shows the score with the labels used as anchors.
"""
import argparse, bisect, itertools, math, time
import analyze_events as ae, ball_track as bt
from ball_truth import load_truth

GRID = dict(PITCH_MARGIN=[0.0, 15.0, 40.0], OFF_PITCH_COST=[0.5, 1.5, 3.0], W_CONF=[2.0, 4.0], W_NEAR=[0.4, 1.0])


def score(sts, truth, anchors=None):
    tk = sorted(truth); ok = n = 0
    for st, g in sts:
        b = ae.build(st, g, anchors=anchors or {})
        for f, o in zip(st, b):
            j = bisect.bisect_left(tk, f['t'] - 0.03)
            if j >= len(tk) or abs(tk[j] - f['t']) > 0.03:
                continue
            a = truth[tk[j]]; ball = o['ball'] if o else None
            if a is None:
                continue                                   # 'no ball' frames: not scored (the hold keeps a ball)
            n += 1; ok += bool(ball and math.hypot(ball[2] - a[0], ball[3] - a[1]) < 18)
    return ok, n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('detections'); ap.add_argument('--anchored', action='store_true')
    a = ap.parse_args()
    truth = load_truth()
    data = ae.load(a.detections); tk = sorted(truth)
    sts = []
    for st in ae.stretches([f for f in data['frames'] if f['t'] < ae.MATCH_END]):
        j = bisect.bisect_left(tk, st[0]['t'] - 0.03)
        if j < len(tk) and tk[j] <= st[-1]['t'] + 0.03:
            g = ae.stretch_goal(st)
            if g:
                sts.append((st, g))
    print(len(sts), 'stretches with labels')
    t0 = time.time(); base = score(sts, truth); print('current', base, f'{time.time() - t0:.0f}s')
    res = []
    for vals in itertools.product(*GRID.values()):
        p = dict(zip(GRID, vals))
        for k, v in p.items():
            setattr(ae if k.startswith(('STATIC', 'PITCH', 'OFF_')) else bt, k, v)
        res.append((score(sts, truth)[0], p)); print(res[-1], flush=True)
    res.sort(key=lambda r: -r[0])
    print('best', res[0])
    if a.anchored:
        for k, v in res[0][1].items():
            setattr(ae if k.startswith(('STATIC', 'PITCH', 'OFF_')) else bt, k, v)
        print('anchored', score(sts, truth, anchors=truth))


if __name__ == '__main__':
    main()
