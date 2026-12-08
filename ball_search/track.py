#!/usr/bin/env python3
"""Follow the ball through each stretch with the trained search model, and score it against the hand labels.

  python ball_search/track.py            # ~1-2 minutes; writes ball_search/tracks.json + report_track.txt

How a track is built (no labels are used here, only the detector's candidates):
  * from a chosen ball, the next ball is looked for up to MAX_GAP frames ahead, in the 3x3 grid around it; the NEAR
    model scores every candidate there (which square, how far from the straight continuation, does it keep the
    direction, the detector's confidence);
  * PHYSICS, as a hard rule: a step faster than VMAX px per frame is not allowed, whatever the score;
  * only when the ball has been lost for more than MAX_GAP frames does the FAR model search the whole picture;
  * the best chain of choices over the whole stretch wins (dynamic programming), so one tempting candidate cannot
    pull the track away if the frames after it do not continue from there;
  * holes of up to MAX_GAP frames between two chosen balls are filled on the straight line between them.

Scoring: at every hand-labelled frame of the split, is the track within TRACK_HIT px of the label (or "no ball" where
the labeller saw none)?  The same frames are scored for the two existing trackers (v1 = `b`, v2 = `b2` in ball.json).
Frames that were approved in the review page are reported apart: they were chosen BECAUSE v1 / v2 was right there.
"""
import json
import math
import os
import sys

import joblib
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

TRACK_HIT = 18.0                       # px, as in the pixel network's score


def logit(p, thr):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p)) - math.log(thr / (1 - thr))


def track(s, M):
    """One stretch -> per frame None or (x, y, state): state 1 = a detector candidate was chosen, 2 = filled in."""
    cn, cf = C.cols('near'), C.cols('far'); Cs = s['c']; n = len(Cs)
    best = [np.full(len(c), -np.inf) for c in Cs]; back = [[None] * len(c) for c in Cs]
    lost_best, lost_arg = 0.0, None                     # best chain that ended more than MAX_GAP frames ago
    run = []                                            # (score, (frame, cand)) of finished chains, by frame
    for i in range(n):
        c = Cs[i]
        if i - C.MAX_GAP - 1 >= 0 and len(Cs[i - C.MAX_GAP - 1]):
            q = i - C.MAX_GAP - 1; k = int(np.argmax(best[q]))
            if best[q][k] > lost_best:
                lost_best, lost_arg = float(best[q][k]), (q, k)
        if not c:
            continue
        F = np.array(C.features(c), dtype=float)        # FAR: the ball was lost, or the stretch starts here
        sc = logit(M['far'].predict_proba(F[:, cf])[:, 1], M['thr_far'])
        for j in range(len(c)):
            best[i][j] = lost_best + sc[j]; back[i][j] = lost_arg
        rows, who = [], []
        for g in range(1, C.MAX_GAP + 1):               # NEAR: continue from a ball chosen up to MAX_GAP frames ago
            q = i - g
            if q < 0:
                break
            for k, p in enumerate(Cs[q]):
                if not np.isfinite(best[q][k]):
                    continue
                bp = back[q][k]; before = gb = None
                if bp is not None and q - bp[0] <= C.MAX_GAP:
                    before, gb = Cs[bp[0]][bp[1]][:2], q - bp[0]
                fs = C.features(c, (p[0], p[1]), g, before, gb or 1)
                for j, f in enumerate(fs):
                    if math.hypot(c[j][0] - p[0], c[j][1] - p[1]) / g > C.VMAX:
                        continue                         # physics: too fast to be the same ball
                    rows.append(f); who.append((j, q, k))
        if rows:
            R = np.array(rows, dtype=float); sn = logit(M['near'].predict_proba(R[:, cn])[:, 1], M['thr_near'])
            for (j, q, k), v in zip(who, sn):
                tot = best[q][k] + v
                if tot > best[i][j]:
                    best[i][j] = tot; back[i][j] = (q, k)
    end, val = None, 0.0                                # the best chain anywhere in the stretch (an empty track scores 0)
    for i in range(n):
        if len(Cs[i]):
            k = int(np.argmax(best[i]))
            if best[i][k] > val:
                val, end = float(best[i][k]), (i, k)
    out = [None] * n; cur = end
    while cur is not None:
        i, k = cur; out[i] = (Cs[i][k][0], Cs[i][k][1], 1); cur = back[i][k]
    last = None
    for i in range(n):                                   # fill short holes on the straight line
        if out[i] is None:
            continue
        if last is not None and 1 < i - last <= C.MAX_GAP:
            a, b = out[last], out[i]
            for m in range(last + 1, i):
                u = (m - last) / (i - last); out[m] = (round(a[0] + (b[0] - a[0]) * u, 1), round(a[1] + (b[1] - a[1]) * u, 1), 2)
        last = i
    return out


def right(pred, lab):
    if not pred:                                         # None, or 0 in ball.json = the tracker shows no ball
        return not lab['ball']
    if not lab['ball']:
        return False
    return math.hypot(pred[0] - lab['x'], pred[1] - lab['y']) <= TRACK_HIT


def main():
    M = joblib.load(os.path.join(C.HERE, 'model.joblib')); S, T = C.load_truth(); L = []
    say = lambda *a: (print(*a), L.append(' '.join(str(v) for v in a)))
    tracks = {}
    for s in S:
        if s['id'] in T or '--all' in sys.argv:
            tracks[s['id']] = track(s, M)
    json.dump({k: [None if p is None else [p[0], p[1], p[2]] for p in v] for k, v in tracks.items()}, open(os.path.join(C.HERE, 'tracks.json'), 'w'))
    say(f'tracks for {len(tracks)} stretches; correct = within {TRACK_HIT:.0f} px of the hand label, or "no ball" where the labeller saw none')
    say(f"{'':58s}{'frames':>7s}{'search model':>14s}{'tracker v1':>12s}{'tracker v2':>12s}")
    by = {s['id']: s for s in S}
    for sp in ('train', 'valid', 'test'):
        for name, sel in (('labelled on their own (fair comparison)', lambda l: not l['from_review']),
                          ('  of them: marked by hand', lambda l: not l['from_review'] and l['manual']),
                          ('  of them: ball in the air', lambda l: not l['from_review'] and l['air']),
                          ('  of them: no ball in view', lambda l: not l['from_review'] and not l['ball']),
                          ('approved in the review page (v1 / v2 right by choice)', lambda l: l['from_review'])):
            n = a = b = c = 0
            for sid, labs in T.items():
                for i, lab in labs.items():
                    if lab['split'] != sp or not sel(lab):
                        continue
                    n += 1; a += right(tracks[sid][i], lab); b += right(by[sid]['b'][i], lab); c += right(by[sid]['b2'][i], lab)
            if n:
                say(f"  {sp:5s} {name:50s} {n:6d} {100 * a / n:11.1f}% {100 * b / n:10.1f}% {100 * c / n:10.1f}%" + ('   (seen in training)' if sp == 'train' else ''))
    open(os.path.join(C.HERE, 'report_track.txt'), 'w').write('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
