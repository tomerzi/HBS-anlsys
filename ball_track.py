#!/usr/bin/env python3
"""Offline ball tracker for one stretch of play: picks the game ball among the per-frame candidates and fills
short gaps, instead of trusting single detections.

Why offline: the whole stretch is known, so the best path through all frames can be chosen at once (Viterbi),
not frame by frame.  A spare ball, a shoe or an ad board that is 'a ball' for a few frames does not pull the
track away, because jumping to it and back costs more than staying on the ball that moves with the play.

Per frame the ball is either one of the candidates or not seen.  Cost of a path:
  - every detection used gives a reward (higher for confident ones and for ones at a player's feet)
  - consecutive detections must be physically reachable: apparent speed <= MAX_SPEED m/s (ground projection of a
    ball in the air looks faster than the ball), with a small cost per m/s
  - a gap of up to MAX_GAP_S between two detections of the same path is allowed (ball hidden by a player)
  - starting a new path (the ball 'teleports') costs JUMP
Gaps inside one path are filled: by a quadratic fit through the detections around the gap (a ball in the air
follows a parabola in the image; on the ground it is close to a straight line), else linearly.
"""
import math

MAX_SPEED = 45.0      # m/s, apparent (ground-projected) speed
SPEED_COST = 0.015    # per m/s between two detections
MAX_GAP_S = 1.0       # s without a detection inside one path
JUMP = 1.5            # cost of starting a new path (tuned on the human labels, tune_ball_track.py)
NEAR_M = 2.5          # 'at a player's feet'
BASE, W_CONF, W_NEAR = 0.6, 2.0, 0.4   # reward of a detection: BASE + W_CONF * confidence (+ W_NEAR at a player's feet)


def reward(c):
    """c = (u, d, conf, px, py, near_player_m[, bonus]).  bonus: a human-labelled ball (anchor) - large, so the
    best path must pass through it."""
    return BASE + W_CONF * c[2] + (W_NEAR if c[5] <= NEAR_M else 0.0) + (c[6] if len(c) > 6 else 0.0)


def track(ts, cands):
    """ts: frame times; cands[k]: candidates of frame k.  Returns per frame None or (u, d, px, py, detected)."""
    n = len(ts)
    # best[k][j]: lowest cost of a path ending with candidate j of frame k; back[k][j] = (k', j') or None (new path)
    best = [[0.0] * len(c) for c in cands]
    back = [[None] * len(c) for c in cands]
    any_best = [0.0] * (n + 1)          # any_best[k+1]: lowest cost of frames 0..k, whatever the ball is doing
    for k in range(n):
        for j, c in enumerate(cands[k]):
            cost, bk = any_best[k] + JUMP, None
            k2 = k - 1
            while k2 >= 0 and ts[k] - ts[k2] <= MAX_GAP_S + 1e-6:
                dt = ts[k] - ts[k2]
                for i, p in enumerate(cands[k2]):
                    dist = math.hypot(c[0] - p[0], c[1] - p[1])
                    if dist > MAX_SPEED * dt + 1.5:
                        continue
                    v = dist / max(dt, 1e-3)
                    x = best[k2][i] + SPEED_COST * v
                    if x < cost:
                        cost, bk = x, (k2, i)
                k2 -= 1
            best[k][j] = cost - reward(c); back[k][j] = bk
        any_best[k + 1] = min([any_best[k]] + best[k])
    # backtrack from the end: follow the cheapest path ends, frame by frame
    out = [None] * n; links = {}
    k = n - 1
    while k >= 0:
        if any_best[k + 1] == any_best[k] or not cands[k]:
            k -= 1; continue
        j = min(range(len(cands[k])), key=lambda j: best[k][j])
        while True:                                       # one path
            out[k] = (k, j)
            b = back[k][j]
            if b is None:
                break
            links[b[0]] = k; k, j = b
        k -= 1
    res = [None] * n
    for k, kj in enumerate(out):
        if kj:
            c = cands[k][kj[1]]
            res[k] = (c[0], c[1], c[3], c[4], True)
    # fill gaps inside a path
    for k0, k1 in links.items():
        if k1 - k0 > 1:
            fill(ts, res, k0, k1, links)
    return res


def fill(ts, res, k0, k1, links):
    """Frames between detections k0 and k1 of one path: quadratic through up to 2 detections on each side."""
    rev = {v: u for u, v in links.items()}
    pts = [k0, k1]
    if k0 in rev: pts.insert(0, rev[k0])
    if k1 in links: pts.append(links[k1])
    for k in range(k0 + 1, k1):
        vals = []
        for q in range(4):
            if len(pts) >= 3:
                vals.append(quad(ts, res, pts, q, ts[k]))
            else:
                a = (ts[k] - ts[k0]) / (ts[k1] - ts[k0])
                vals.append(res[k0][q] + a * (res[k1][q] - res[k0][q]))
        res[k] = (*vals, False)


def quad(ts, res, pts, q, t):
    """Least-squares parabola through the points (exact for 3) - no numpy needed for a handful of points."""
    xs = [ts[p] - ts[pts[0]] for p in pts]; ys = [res[p][q] for p in pts]; t -= ts[pts[0]]
    s = [sum(x ** e for x in xs) for e in range(5)]
    b = [sum(y * x ** e for x, y in zip(xs, ys)) for e in range(3)]
    m = [[s[0], s[1], s[2]], [s[1], s[2], s[3]], [s[2], s[3], s[4]]]
    det = lambda a: (a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
                     + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]))
    D = det(m)
    if abs(D) < 1e-9:
        return ys[0] + (ys[-1] - ys[0]) * t / max(xs[-1], 1e-6)
    co = []
    for c in range(3):
        mc = [row[:] for row in m]
        for r in range(3): mc[r][c] = b[r]
        co.append(det(mc) / D)
    return co[0] + co[1] * t + co[2] * t * t
