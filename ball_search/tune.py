#!/usr/bin/env python3
"""Fit the tracker's settings to the hand labels.

  python ball_search/tune.py            # ~15-30 min on 2 CPUs; writes settings.json + report_tune.txt

The hand labels are the truth.  A setting (track.P0) is changed one at a time, and a change is kept only when the
track then agrees with MORE of the train labels (every hand label of the train split: the ones labelled on their own
and the ones approved in the review page).  Two passes over all settings.  valid is computed for every trial but
never used to choose; test is read once, for the final settings only.

The rule "look only around the last ball" is kept throughout (restart < 0).  What a new chain anywhere after a loss
would give (restart >= 0) is reported apart, not adopted.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')     # one thread per process: OpenMP threads do not survive fork (the pool hangs)
import json
import multiprocessing as mp
import sys
import time

import joblib
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import track as K

GRID = dict(
    grid_k=[0.8, 1.0, 1.3, 1.6],
    reach=[200.0, 375.0, 600.0],
    long=[50, 150, 300],
    line=[0, 1],
    b_near=[-2.0, -1.0, 0.0, 1.0, 2.0],
    b_ret=[-2.0, -1.0, 0.0, 1.0],
    b_start=[-2.0, -1.0, 0.0, 1.0],
    fill=[0, 5, 10],
    park=[0, 1],
    park_n=[6, 10, 15],
    seed=[0, 1],
)
W = {}


def init():
    W['M'] = joblib.load(os.path.join(C.HERE, 'model.joblib')); W['S'], W['T'] = C.load_truth()


def evaluate(P):
    """Share of hand labels the track agrees with, per split: {split: (right, n), split + '_own': (right, n)}."""
    S, T = W['S'], W['T']
    tracks, _ = K.track_all(S, W['M'], P=P, only=set(T))
    r = {}
    for sid, labs in T.items():
        for i, lab in labs.items():
            ok = K.right(tracks[sid][i], lab)
            for key in (lab['split'], lab['split'] + ('_review' if lab['from_review'] else '_own')):
                a, n = r.get(key, (0, 0)); r[key] = (a + ok, n + 1)
    return r


DONE = os.path.join(C.HERE, 'data', 'tune_trials.jsonl')     # every finished trial, so a restart resumes


def done():
    D = {}
    if os.path.exists(DONE):
        for line in open(DONE):
            try:
                x = json.loads(line); D[json.dumps(x['P'], sort_keys=True)] = {k: tuple(v) for k, v in x['r'].items()}
            except Exception:
                pass
    return D


def evaluate_saved(P):
    k = json.dumps(P, sort_keys=True); D = done()
    if k in D:
        return D[k]
    r = evaluate(P)
    with open(DONE, 'a') as fh:
        fh.write(json.dumps(dict(P=P, r=r)) + '\n')
    return r


def pct(r, k):
    a, n = r.get(k, (0, 0))
    return 100.0 * a / n if n else float('nan')


def main():
    L = []
    say = lambda *a: (print(time.strftime('%H:%M:%S'), *a, flush=True), L.append(' '.join(str(v) for v in a)))
    init(); P = dict(K.P0); t0 = time.time()
    base = evaluate_saved(P); best = base['train'][0]
    say(f'start (hand-picked settings): train {pct(base, "train"):.1f}%  valid {pct(base, "valid"):.1f}%   [{time.time() - t0:.0f} s]')
    trials = [(dict(P), base)]
    with mp.get_context('fork').Pool(2, initializer=lambda: None) as pool:     # workers inherit the warm score cache
        for rnd in (1, 2):
            changed = False
            for name, values in GRID.items():
                cands = [dict(P, **{name: v}) for v in values if v != P[name]]
                res = pool.map(evaluate_saved, cands)
                trials += list(zip(cands, res))
                for q, r in zip(cands, res):
                    say(f'  pass {rnd}  {name}={q[name]!s:6s} train {pct(r, "train"):5.1f}%  valid {pct(r, "valid"):5.1f}%')
                top = max(range(len(cands)), key=lambda k: res[k]['train'][0])
                if res[top]['train'][0] > best:
                    best = res[top]['train'][0]; P = cands[top]; changed = True
                    say(f'  -> keep {name}={P[name]}  (train {pct(res[top], "train"):.1f}%)')
            if not changed:
                break
        final = pool.apply(evaluate_saved, (P,))
        rs = pool.map(evaluate_saved, [dict(P, restart=v) for v in (0.0, 4.0, 8.0)])
    say('\nfitted settings: ' + json.dumps({k: P[k] for k in GRID}))
    say('\nagreement with the hand labels (within %.0f px, or "no ball" where you saw none):' % K.TRACK_HIT)
    say(f"{'':38s}{'hand-picked':>13s}{'fitted':>10s}")
    for k, name in (('train', 'train, all hand labels'), ('train_own', 'train, labelled on their own'), ('train_review', 'train, approved in the review page'),
                    ('valid', 'valid, all hand labels'), ('valid_own', 'valid, labelled on their own'), ('valid_review', 'valid, approved in the review page'),
                    ('test', 'test, all hand labels'), ('test_own', 'test, labelled on their own')):
        if k in final:
            say(f"  {name:36s} {pct(base, k):10.1f}%  {pct(final, k):8.1f}%   ({final[k][1]} frames)")
    say('\nnot adopted: a new chain anywhere after the ball is lost (breaks "look only around the last ball"):')
    for v, r in zip((0.0, 4.0, 8.0), rs):
        say(f'  restart cost {v}: train {pct(r, "train"):.1f}%  valid {pct(r, "valid"):.1f}%  test {pct(r, "test"):.1f}%')
    json.dump(dict(settings={k: P[k] for k in GRID}, train=pct(final, 'train'), valid=pct(final, 'valid'), test=pct(final, 'test')),
              open(K.SETTINGS, 'w'), indent=1)
    open(os.path.join(C.HERE, 'report_tune.txt'), 'w').write('\n'.join(L) + '\n')


if __name__ == '__main__':
    if '--smoke' in sys.argv:                       # short check: one trial on a third of the groups
        init(); G = np.load(K.GEOM); grp = K.groups(W['S'], G); keep = {s['id'] for g in grp[:len(grp) // 3] for s in g}
        W['T'] = {k: v for k, v in W['T'].items() if k in keep}; t0 = time.time(); r = evaluate(dict(K.P0))
        print('smoke:', {k: f'{pct(r, k):.1f}% of {r[k][1]}' for k in sorted(r)}, f'{time.time() - t0:.0f} s'); t0 = time.time()
        r = evaluate(dict(K.P0, b_near=1.0)); print('second trial (cache warm):', f'{time.time() - t0:.0f} s')
    else:
        main()
