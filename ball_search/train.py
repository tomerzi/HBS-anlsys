#!/usr/bin/env python3
"""Train the "search like the labeller" ball model on the hand labels and score single decisions.

  python ball_search/train.py            # a few seconds on a laptop CPU; writes ball_search/model.joblib + report_train.txt

One training example = one detector candidate on a labelled frame, with the answer "this is the ball" / "it is not".
Two classifiers, for the two ways the labeller looked:
  NEAR  the ball's place a moment ago is known: the 3x3 grid around it and the path decide.  No absolute position.
  FAR   the ball is lost: search the whole picture, by confidence and by where in the frame the candidate is.  Frames the labeller struggled
with weigh more (common.weight_of).  Split by 10-minute blocks: train / valid / test (common.split_of).
valid picks the settings (trees, and the score below which the model says "no ball"); test is read once, at the end.
"""
import os
import sys

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

NEG_W = 0.0        # weight of a "wrong start" example (see wrong_starts); 0 = off.  Tried 0.5: valid NEAR decisions fell 97.8% -> 78.5%, valid tracking 51% -> 55%


def build():
    """Rows (X, y, weight) and the decisions they belong to.  A decision = one labelled frame seen one way:
    ctx = True  -> with the place the ball was a moment ago (only when the labels give one);
    ctx = False -> without it (every labelled frame)."""
    S, T = C.load_truth(); X, y, w, frames = [], [], [], []
    for s in S:
        labs = T.get(s['id'], {})
        for i, lab in labs.items():
            cands = s['c'][i]; tgt = C.target(cands, lab)
            last, gap, before, gb = C.context(labs, i)
            for ctx in ([(last, gap, before, gb)] if last else []) + [(None, 1, None, 1)]:
                a = len(X)
                for j, f in enumerate(C.features(cands, *ctx)):
                    X.append(f); y.append(1 if j == tgt else 0); w.append(lab['w'])
                frames.append(dict(key=(s['id'], i), t=lab['t'], split=lab['split'], hard=lab['hard'], manual=lab['manual'], air=lab['air'],
                                   ball=lab['ball'], tgt=tgt, rows=(a, len(X)), ctx=ctx[0] is not None, cands=cands,
                                   last=ctx[0], from_review=lab['from_review'], w=lab['w']))
    return np.array(X, dtype=float).reshape(-1, len(C.FEATURES)), np.array(y), np.array(w), frames


def wrong_starts(S, T, split='train'):
    """Extra NEAR examples for training only: "a moment ago" is a candidate the labeller's answer shows was NOT the
    ball (a spare ball, a sock, a line mark).  Nothing continues from there, so every candidate gets the answer 0.
    Without these the model only ever sees true paths, and in a free-running track it happily follows a still object.
    Returns rows (X, y, w)."""
    X, y, w = [], [], []
    for s in S:
        labs = T.get(s['id'], {})
        for i, lab in labs.items():
            if lab['split'] != split or not s['c'][i]:
                continue
            for g in range(1, C.MAX_GAP + 1):
                prev = labs.get(i - g)
                if prev is None:
                    continue
                tp = C.target(s['c'][i - g], prev)
                bad = sorted((k for k in range(len(s['c'][i - g])) if k != tp), key=lambda k: -s['c'][i - g][k][2])[:3]
                for k in bad:
                    p = s['c'][i - g][k]; before = gb = None
                    for g2 in range(1, C.MAX_GAP + 1):          # the same wrong object a little earlier, if it was there
                        q = i - g - g2
                        if q >= 0 and s['c'][q]:
                            m = min(s['c'][q], key=lambda c: (c[0] - p[0]) ** 2 + (c[1] - p[1]) ** 2)
                            if (m[0] - p[0]) ** 2 + (m[1] - p[1]) ** 2 <= (C.VMAX * g2) ** 2 and (labs.get(q) is None or C.target([m], labs[q]) is None):
                                before, gb = (m[0], m[1]), g2; break
                    for f in C.features(s['c'][i], (p[0], p[1]), g, before, gb or 1):
                        X.append(f); y.append(0); w.append(lab['w'] * NEG_W)
    return np.array(X, dtype=float).reshape(-1, len(C.FEATURES)), np.array(y), np.array(w)


def decide(p, thr):
    """Model's answer for one frame: index of the candidate, or None = "the ball is not among them"."""
    if len(p) == 0:
        return None
    j = int(np.argmax(p))
    return j if p[j] >= thr else None


def score(frames, P, thr, pick=None):
    """Share of frames answered like the labeller.  pick = a baseline rule instead of the model."""
    ok = n = 0
    for f in frames:
        a, b = f['rows']; ans = pick(f) if pick else decide(P[a:b], thr)
        n += 1; ok += ans == f['tgt']
    return ok, n


def top_conf(f):                                   # baseline 1: the detector's most confident candidate
    c = f['cands']
    return max(range(len(c)), key=lambda j: c[j][2]) if c else None


def nearest(f):                                    # baseline 2: the candidate closest to where the ball was
    c = f['cands']
    if not c:
        return None
    if not f['last']:
        return top_conf(f)
    return min(range(len(c)), key=lambda j: (c[j][0] - f['last'][0]) ** 2 + (c[j][1] - f['last'][1]) ** 2)


def fit(X, y, w, frames, mode, say):
    """One classifier for one way of looking (mode = 'near' / 'far').  Trains on train, picks settings on valid."""
    cols = C.cols(mode); want = mode == 'near'                # 'far' and 'return' both learn from the frames without a last place
    pick = lambda sp: [f for f in frames if f['split'] == sp and f['ctx'] == want]
    rows = lambda fr: np.concatenate([np.arange(*f['rows']) for f in fr]) if fr else np.array([], int)
    tr = rows(pick('train')); best = None
    Xt, yt, wt = X[tr], y[tr], w[tr]
    if want and NEG_W > 0:
        S, T = C.load_truth(); Xn, yn, wn = wrong_starts(S, T)
        Xt, yt, wt = np.vstack([Xt, Xn]), np.concatenate([yt, yn]), np.concatenate([wt, wn])
        say(f'  near: {len(tr)} candidate rows from true paths + {len(Xn)} rows that start from a wrong object')
    for depth, iters, lr in ((3, 150, 0.1), (4, 200, 0.06), (6, 300, 0.05)):
        m = HistGradientBoostingClassifier(max_depth=depth, max_iter=iters, learning_rate=lr, l2_regularization=1.0, random_state=0)
        m.fit(Xt[:, cols], yt, sample_weight=wt); P = m.predict_proba(X[:, cols])[:, 1]
        for thr in (0.2, 0.3, 0.4, 0.5):
            ok, n = score(pick('valid'), P, thr)
            if best is None or ok > best[0]:
                best = (ok, n, m, thr, (depth, iters, lr), P)
    ok, n, model, thr, hp, P = best
    say(f'  {mode}: depth {hp[0]}, {hp[1]} trees, lr {hp[2]}, "no ball" below {thr}  (valid {ok}/{n})')
    return model, thr, P


def main():
    X, y, w, frames = build(); L = []
    say = lambda *a: (print(*a), L.append(' '.join(str(v) for v in a)))
    say('labelled frames that have detector candidates, by split:')
    for sp in ('train', 'valid', 'test'):
        fr = [f for f in frames if f['split'] == sp and not f['ctx']]
        say(f"  {sp:5s} {len(fr):5d} frames | marked by hand {sum(f['manual'] for f in fr):4d} | in the air {sum(f['air'] for f in fr):4d} | "
            f"no ball in view {sum(not f['ball'] for f in fr):3d} | ball seen by the detector {sum(f['tgt'] is not None for f in fr):5d} | "
            f"with the place a moment ago {sum(1 for g in frames if g['split'] == sp and g['ctx']):5d} | mean weight {np.mean([f['w'] for f in fr]):.2f}")
    say('\nsettings picked on valid:')
    near, thr_near, Pn = fit(X, y, w, frames, 'near', say)
    far, thr_far, Pf = fit(X, y, w, frames, 'far', say)
    ret, thr_ret, Pr = fit(X, y, w, frames, 'return', say)
    say('\nsingle decisions: share of frames where the answer equals the labeller\'s (the same candidate, or "not among them")')
    say(f"{'':52s}{'model':>14s}{'top confidence':>17s}{'nearest to last':>17s}")
    for sp in ('train', 'valid', 'test'):
        for name, sel, P, thr in (('NEAR: with the place a moment ago', lambda f: f['ctx'], Pn, thr_near),
                                  ('NEAR, hard frames (by hand or in the air)', lambda f: f['ctx'] and f['hard'], Pn, thr_near),
                                  ('FAR: search in the whole picture', lambda f: not f['ctx'], Pf, thr_far),
                                  ('FAR, hard frames (by hand or in the air)', lambda f: not f['ctx'] and f['hard'], Pf, thr_far),
                                  ('RETURN: confidence only', lambda f: not f['ctx'], Pr, thr_ret),
                                  ('RETURN, hard frames (by hand or in the air)', lambda f: not f['ctx'] and f['hard'], Pr, thr_ret)):
            fr = [f for f in frames if f['split'] == sp and sel(f)]
            if not fr:
                continue
            a = score(fr, P, thr); b = score(fr, P, thr, top_conf); c = score(fr, P, thr, nearest)
            say(f"  {sp:5s} {name:44s} {a[0]:4d}/{a[1]:<4d} {100 * a[0] / a[1]:5.1f}%        {100 * b[0] / b[1]:5.1f}%          {100 * c[0] / c[1]:5.1f}%" + ('   (seen in training)' if sp == 'train' else ''))
    joblib.dump(dict(near=near, far=far, thr_near=thr_near, thr_far=thr_far, **{'return': ret, 'thr_return': thr_ret}, features=C.FEATURES, cell=C.CELL, hit=C.HIT), os.path.join(C.HERE, 'model.joblib'))
    open(os.path.join(C.HERE, 'report_train.txt'), 'w').write('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
