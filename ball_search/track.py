#!/usr/bin/env python3
"""Follow the ball through each stretch with the trained search model, and score it against the hand labels.

  python ball_search/track.py            # about a minute; writes ball_search/tracks.json + report_track.txt

THE RULE: after the first ball of a stretch, a ball is looked for ONLY where the previous ball allows it.
  1. NEAR, up to MAX_GAP frames after a chosen ball: the 3x3 grid around it; the NEAR model scores each candidate
     (which square, distance from the straight continuation, same direction as the last step, confidence).
     Hard rule: a candidate outside the nine squares (more than 1.5 * CELL px per frame from the last ball, in x
     or in y) is not looked at at all, however sure the detector is of it.
  2. LOST, the ball not seen for longer (up to LONG frames): still only around the last ball, within REACH px of it,
     measured in the calibration frame so that the camera's pan does not count as movement.
  3. OUT OF PLAY: when the last ball was at or beyond a line of the pitch (a touchline or the goal line), the new
     ball comes back from that line, anywhere along it (throw-in, corner, goal kick).  So the search also covers a
     band along the WHOLE of that line: BAND_IN m into the pitch, BAND_OUT m outside it.
  In 2 and 3 the candidates inside the allowed area are ranked by the RETURN scorer (the detector's confidence only).
  There is no search over the whole picture, except for the very first ball of a stretch (FAR model), and only when
  no stretch ends where this one starts.  A stretch that follows another continues from that one's ball (seed_from),
  so a ball lying outside the pitch cannot be picked up at the cut between two stretches.
  4. A candidate OUTSIDE the lines that does not move (a spare ball beside the pitch) is never looked at: parked_outside.
The best chain of choices over the whole stretch wins (dynamic programming); holes of up to MAX_GAP frames between
two chosen balls are filled on the straight line between them.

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
LONG = 300                             # frames (30 s): how long a lost ball is still waited for
REACH = 375.0                          # px in the calibration frame (about 12 m near the box) around the last ball
PITCH = (-36.0, 34.8, -0.8)            # m: left touchline, right touchline, goal line (ball_review/track_px.PITCH)
EDGE_M, BAND_IN, BAND_OUT = 2.0, 8.0, 4.0
PARK_PX, PARK_N, PARK_WIN = 12.0, 10, 30   # a candidate outside the lines that stays put: see parked_outside
SEED = 30                              # frames of the stretch before that a following stretch may continue from
GEOM = os.path.join(C.HERE, 'data', 'geometry.npz')


def logit(p, thr):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p)) - math.log(thr / (1 - thr))


def proj(M, xy):
    """(n, 2) points through the 3x3 matrix M."""
    v = np.c_[xy, np.ones(len(xy))] @ M.T
    return v[:, :2] / v[:, 2:3]


def lines_of(g):
    """(n, 2) pitch metres -> (n, 3) booleans: at or beyond the left touchline, the right touchline, the goal line."""
    return np.c_[g[:, 0] <= PITCH[0] + EDGE_M, g[:, 0] >= PITCH[1] - EDGE_M, g[:, 1] <= PITCH[2] + EDGE_M]


def bands_of(g):
    """(n, 2) pitch metres -> (n, 3) booleans: inside the band along each of the three lines (its whole length)."""
    return np.c_[(g[:, 0] >= PITCH[0] - BAND_OUT) & (g[:, 0] <= PITCH[0] + BAND_IN),
                 (g[:, 0] <= PITCH[1] + BAND_OUT) & (g[:, 0] >= PITCH[1] - BAND_IN),
                 (g[:, 1] >= PITCH[2] - BAND_OUT) & (g[:, 1] <= PITCH[2] + BAND_IN)]


def seed_from(prev, prev_track, prev_I2W, t_start):
    """The ball the track of the stretch before ended on, for a stretch that starts where that one stops (or inside
    it).  Returns (candidates, I2W) of its last SEED frames before t_start: the chosen ball is the only candidate
    of its frame, a frame without a chosen ball is empty.  None when that track holds no ball there."""
    idx = [i for i, t in enumerate(prev['t']) if t < t_start - 0.02][-SEED:]
    if not idx or t_start - prev['t'][idx[-1]] > 0.15:
        return None
    cs = []
    for i in idx:
        p = prev_track[i]; c = None
        if p and p[2] == 1:
            c = min(prev['c'][i], key=lambda q: (q[0] - p[0]) ** 2 + (q[1] - p[1]) ** 2)
        cs.append([list(c)] if c else [])
    return (cs, prev_I2W[idx]) if any(cs) else None


def track(s, M, I2W, REF, use_line=True, use_lost=True, seed=None):
    """One stretch -> per frame None or (x, y, state): 1 = a detector candidate was chosen, 2 = filled in.
    seed = seed_from(...) of the stretch before: the track then continues from that ball and may not start anywhere
    else, so nothing far from the previous ball can be picked up at the cut between two stretches."""
    cn, cf, cr = C.cols('near'), C.cols('far'), C.cols('return'); Cs = s['c']; pre = 0
    if seed:
        pre = len(seed[0]); Cs = seed[0] + list(Cs); I2W = np.concatenate([seed[1], I2W])
    n = len(Cs)
    best = [np.full(len(c), -np.inf) for c in Cs]; back = [[None] * len(c) for c in Cs]
    ref, out_line, band = [None] * n, [None] * n, [None] * n
    for i in range(n):
        if Cs[i]:
            xy = np.array([c[:2] for c in Cs[i]], dtype=float); ok = not np.isnan(I2W[i][0, 0])
            g = proj(I2W[i], xy) if ok else np.full((len(xy), 2), np.nan)
            ref[i] = proj(REF @ I2W[i], xy) if ok else np.full((len(xy), 2), np.nan)
            out_line[i] = lines_of(g) if ok else np.zeros((len(xy), 3), bool); band[i] = bands_of(g) if ok else np.zeros((len(xy), 3), bool)
    for i in range(n):
        c = Cs[i]
        if not c:
            continue
        F = np.array(C.features(c), dtype=float)
        start = logit(M['far'].predict_proba(F[:, cf])[:, 1], M['thr_far'])          # the first ball of the stretch
        ret = logit(M['return'].predict_proba(F[:, cr])[:, 1], M['thr_return'])      # a ball that comes back
        if not pre or i < pre:                           # with a seed, a chain may start only on the seed's ball
            for j in range(len(c)):
                best[i][j] = start[j] if not pre else 0.0
        for q in range(max(0, i - LONG), i - C.MAX_GAP):                              # LOST / OUT OF PLAY
            if not Cs[q] or not (use_lost or use_line):
                continue
            live = np.isfinite(best[q])
            if not live.any():
                continue
            d = np.hypot(ref[i][:, None, 0] - ref[q][None, :, 0], ref[i][:, None, 1] - ref[q][None, :, 1])      # (cands now, cands then)
            allowed = (d <= REACH) if use_lost else np.zeros_like(d, bool)
            if use_line:
                allowed |= (band[i][:, None, :] & out_line[q][None, :, :]).any(axis=2)
            allowed &= live[None, :]
            if not allowed.any():
                continue
            v = np.where(allowed, best[q][None, :], -np.inf); k = v.argmax(axis=1); top = v[np.arange(len(c)), k]
            for j in range(len(c)):
                if top[j] + ret[j] > best[i][j]:
                    best[i][j] = top[j] + ret[j]; back[i][j] = (q, int(k[j]))
        rows, who = [], []
        for g in range(1, C.MAX_GAP + 1):                                             # NEAR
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
                    if C.cell_of(c[j][0] - p[0], c[j][1] - p[1], C.CELL * g) is None:
                        continue                                                      # outside the nine squares around the last ball: not looked at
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
    return out[pre:]


def parked_outside(s, I2W, REF):
    """Candidates that are OUTSIDE the lines and DO NOT MOVE: a spare ball beside the pitch, a lamp behind the goal.
    Outside = more than BAND_OUT m beyond a touchline or the goal line (as a point on the ground).  Not moving = in
    the calibration frame, where the camera's pan is cancelled, the same spot (PARK_PX) holds a candidate in at least
    PARK_N of the PARK_WIN frames around.  A ball in the air also projects outside the lines, but it moves.
    Returns the stretch's candidate lists without them, and how many were removed."""
    n = len(s['c']); ref, out = [None] * n, [None] * n
    for i, c in enumerate(s['c']):
        if c and not np.isnan(I2W[i][0, 0]):
            xy = np.array([q[:2] for q in c], dtype=float); g = proj(I2W[i], xy); ref[i] = proj(REF @ I2W[i], xy)
            out[i] = (g[:, 0] < PITCH[0] - BAND_OUT) | (g[:, 0] > PITCH[1] + BAND_OUT) | (g[:, 1] < PITCH[2] - BAND_OUT)
    keep, gone = [], 0
    for i, c in enumerate(s['c']):
        if ref[i] is None or not out[i].any():
            keep.append(c); continue
        seen = np.zeros(len(c), int)
        for q in range(max(0, i - PARK_WIN // 2), min(n, i + PARK_WIN // 2 + 1)):
            if q != i and ref[q] is not None:
                d = np.hypot(ref[i][:, None, 0] - ref[q][None, :, 0], ref[i][:, None, 1] - ref[q][None, :, 1])
                seen += (d <= PARK_PX).any(axis=1)
        drop = out[i] & (seen >= PARK_N); gone += int(drop.sum())
        keep.append([q for q, x in zip(c, drop) if not x])
    return keep, gone


def track_all(S, M, **kw):
    """Every stretch, in order of time.  A stretch that starts where the one before stops (or inside it), with the
    same goal in view, continues from that one's ball."""
    G = np.load(GEOM); tracks, seeded = {}, []; S = [dict(s) for s in S]; removed = 0
    for s in S:
        s['c'], gone = parked_outside(s, G[s['id'] + '_I2W'], G[s['id'] + '_REF']); removed += gone
    track_all.removed = removed
    for k, s in enumerate(S):
        seed = None
        if k and s['t'][0] <= S[k - 1]['t'][-1] + 0.11 and np.allclose(G[s['id'] + '_REF'], G[S[k - 1]['id'] + '_REF']):
            p = S[k - 1]; seed = seed_from(p, tracks[p['id']], G[p['id'] + '_I2W'], s['t'][0])
            if seed:
                seeded.append(s['id'])
        tracks[s['id']] = track(s, M, G[s['id'] + '_I2W'], G[s['id'] + '_REF'], seed=seed, **kw)
    return tracks, seeded


def right(pred, lab):
    if not pred:                                         # None, or 0 in ball.json = the tracker shows no ball
        return not lab['ball']
    if not lab['ball']:
        return False
    return math.hypot(pred[0] - lab['x'], pred[1] - lab['y']) <= TRACK_HIT


def main():
    M = joblib.load(os.path.join(C.HERE, 'model.joblib')); S, T = C.load_truth(); L = []
    say = lambda *a: (print(*a), L.append(' '.join(str(v) for v in a)))
    tracks, seeded = track_all(S, M)
    json.dump({k: [None if p is None else [p[0], p[1], p[2]] for p in v] for k, v in tracks.items()}, open(os.path.join(C.HERE, 'tracks.json'), 'w'))
    say(f'tracks for {len(tracks)} stretches, {len(seeded)} of them continue from the stretch before ({" ".join(seeded)}); {track_all.removed} candidates parked outside the lines were not looked at; correct = within {TRACK_HIT:.0f} px of the hand label, or "no ball" where the labeller saw none')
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
