#!/usr/bin/env python3
"""Ball tracker that fuses YOLO detections, next-position physics, a 30-px search window, out-of-play restarts
and the hand labels.

Per analysed frame (10 fps, detections_ballA_fixed.pkl.gz) the candidates are the YOLO ball boxes (centre, conf).
A beam of hypotheses (position, velocity, frames unseen, state) is carried from frame to frame:

  prediction   constant velocity in image pixels (ballnet/traj.py: 93% of hand-labelled 10-fps steps land within
               18 px of it; learned models and constant acceleration did no better)
  search       a candidate is reachable only within R0 = 30 px of the prediction; +10 px per unseen frame, at most
               90 px.  A player's feet within 40 px of the ball = a kick may change the direction: 90 px that step
  unseen       the hypothesis coasts on the prediction; after MAX_MISS frames it is lost
  out of play  a hypothesis lost right after the ball was within 3 m of / beyond a touchline or goal line (pitch
               position from the frame's homography) becomes OUT on that line: a new track may then start only
               from a candidate within 3 m of that line (throw-in, goal kick, corner) or from a hand label
  births       a new track can start from a YOLO candidate with conf >= BIRTH_CONF (cost BIRTH)
  hand labels  hard anchors: at a labelled frame the label is the only candidate ('none' = no ball), and every
               hypothesis that cannot reach it is replaced by a track restarted at the label

Output per analysed frame: t, frame, x, y, state (label / detected / predicted / lost / out), conf.

  python ballnet/fuse_track.py --balls D/detections_ballA_fixed.pkl.gz --players D/detections_players.pkl.gz \
      --holdout --out results/ballnet/fused_holdout      # anchors = training labels; scored on held-out labels
  python ballnet/fuse_track.py ... --out results/ballnet/fused                  # all labels as anchors
"""
import argparse, bisect, collections, csv, gzip, math, os, pickle, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D
from labels import load_labels
from evaluate import verdict

R0, R_STEP, R_MAX = 30.0, 10.0, 90.0
KICK_PX = 40.0
MAX_MISS = 10
SIGMA = 12.0                  # px: spread of the step around the prediction
MISS_COST = 2.5
CONF_W = 2.0
BIRTH, BIRTH_CONF = 8.0, 0.5
LINE_M = 3.0
PITCH = (-36.0, 34.8, -0.8, 60.0)       # u (along the goal line), d (from the goal line) in the view's goal frame
BEAM = 12
OUT_MAX = 150                 # frames (15 s): after that a new ball may appear anywhere


def project(H, x, y):
    q = H @ np.array([x, y, 1.0])
    return q[0] / q[2], q[1] / q[2]


def line_of(f, x, y):
    """Which pitch line the point is near or beyond (None = well inside), from the frame's goal view."""
    H = f['views'].get(f['goal']) if f.get('goal') else None
    if H is None:
        return None
    u, d = project(H, x, y)
    if d < PITCH[2] + LINE_M:
        return ('goal', f['goal'])
    if u < PITCH[0] + LINE_M:
        return ('touch', f['goal'], -1)
    if u > PITCH[1] - LINE_M:
        return ('touch', f['goal'], 1)
    return None


def near_line(f, x, y, line):
    H = f['views'].get(line[1])
    if H is None:
        return False
    u, d = project(H, x, y)
    if line[0] == 'goal':
        return abs(d - PITCH[2]) <= LINE_M and PITCH[0] - LINE_M <= u <= PITCH[1] + LINE_M
    edge = PITCH[0] if line[2] < 0 else PITCH[1]
    return abs(u - edge) <= LINE_M


def kick(f, x, y):
    for p in f['persons']:
        fx, fy = (p[0] + p[2]) / 2, p[3]
        if abs(fx - x) <= KICK_PX + (p[2] - p[0]) / 2 and -KICK_PX <= fy - y <= (p[3] - p[1]) * 0.5 + KICK_PX:
            return True
    return False


STATIC_S, STATIC_M, STATIC_FRAC, STATIC_COST = 20, 1.0, 0.8, 3.0


def mark_static(frames):
    """Per frame, per YOLO box: True when a ball sits at the same pitch spot (within STATIC_M) in at least
    STATIC_FRAC of the frames within +-STATIC_S analysed frames: a spare ball by the line, not the game ball."""
    pos = []
    for f in frames:
        H = f['views'].get(f['goal']) if f.get('goal') else None
        pos.append([project(H, (b[0] + b[2]) / 2, (b[1] + b[3]) / 2) if H is not None else None for b in f['balls']])
    for k, f in enumerate(frames):
        flags = []
        for p in pos[k]:
            if p is None:
                flags.append(False); continue
            lo, hi = max(0, k - STATIC_S), min(len(frames), k + STATIC_S + 1)
            hit = sum(1 for j in range(lo, hi) if any(q is not None and abs(q[0] - p[0]) <= STATIC_M and abs(q[1] - p[1]) <= STATIC_M for q in pos[j]))
            flags.append(hit >= STATIC_FRAC * (hi - lo) and hi - lo > STATIC_S)
        f['static'] = flags


Hyp = collections.namedtuple('Hyp', 'cost x y vx vy miss state line parent node')


def track(frames, anchors):
    """frames: analysed frames (t, goal, views, persons, balls).  anchors: {k: ('ball', x, y) | ('none',)}.
    Returns [(t, x, y, state, conf)] per frame."""
    nodes = []           # per frame: list of (parent_node_index, x, y, state, conf)
    beam = [Hyp(0.0, None, None, 0.0, 0.0, MAX_MISS + 1, 'lost', None, -1, -1)]
    for k, f in enumerate(frames):
        an = anchors.get(k)
        if an:
            cands = [(an[1], an[2], 1.0, 'label')] if an[0] == 'ball' else []
        else:
            cands = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, b[4] - (STATIC_COST / CONF_W if f['static'][i] else 0), 'detected')
                     for i, b in enumerate(f['balls'])]
        new = []
        for h in beam:
            alive = h.state not in ('lost', 'out')
            if alive:
                px, py = h.x + h.vx, h.y + h.vy
                r = min(R0 + R_STEP * h.miss, R_MAX)
                if kick(f, h.x, h.y):
                    r = R_MAX
                for i, (cx, cy, cf, st) in enumerate(cands):
                    dd = math.hypot(cx - px, cy - py)
                    if dd > r and cf >= BIRTH_CONF and st != 'label':
                        new.append(Hyp(h.cost + BIRTH - CONF_W * cf, cx, cy, 0.0, 0.0, 0, st, None, h.node, i))
                    if dd <= r:
                        c = h.cost + 0.5 * (dd / (SIGMA if r <= R0 else SIGMA * 3)) ** 2 - CONF_W * cf
                        new.append(Hyp(c, cx, cy, cx - h.x if h.miss == 0 else (cx - h.x) / (h.miss + 1),
                                       cy - h.y if h.miss == 0 else (cy - h.y) / (h.miss + 1), 0, st, None, h.node, i))
                if an is None or an[0] == 'none':                     # not seen this frame: coast
                    if h.miss + 1 <= MAX_MISS:
                        new.append(Hyp(h.cost + MISS_COST, px, py, h.vx * 0.9, h.vy * 0.9, h.miss + 1, 'predicted',
                                       None, h.node, -1))
                    else:
                        ln = line_of(f, h.x, h.y)
                        new.append(Hyp(h.cost + MISS_COST, None, None, 0, 0, h.miss + 1, 'out' if ln else 'lost',
                                       ln, h.node, -2))
            else:
                if an is None or an[0] == 'none':
                    gone = h.miss + 1
                    st = 'lost' if h.state == 'out' and gone > MAX_MISS + OUT_MAX else h.state
                    new.append(h._replace(cost=h.cost + MISS_COST * 0.4, miss=gone, state=st, parent=h.node, node=-2))
                for i, (cx, cy, cf, st) in enumerate(cands):             # births
                    if st == 'label' or (cf >= BIRTH_CONF and (h.state != 'out' or near_line(f, cx, cy, h.line))):
                        new.append(Hyp(h.cost + (0 if st == 'label' else BIRTH) - CONF_W * cf, cx, cy, 0.0, 0.0, 0,
                                       st, None, h.node, i))
        if an and an[0] == 'ball':                                      # hard anchor: only tracks at the label
            new = [h for h in new if h.node == 0 and h.state == 'label']
            if not new:
                best = min(beam, key=lambda h: h.cost)
                new = [Hyp(best.cost + BIRTH, an[1], an[2], 0.0, 0.0, 0, 'label', None, best.node, 0)]
        # keep the best hypothesis per (candidate) and the beam
        best = {}
        for h in new:
            key = (h.node, h.state) if h.node >= 0 else ('miss', round(h.x or -1), round(h.y or -1), h.state)
            if key not in best or h.cost < best[key].cost:
                best[key] = h
        beam = sorted(best.values(), key=lambda h: h.cost)[:BEAM]
        lvl = []
        for h in beam:
            conf = cands[h.node][2] if h.node >= 0 else 0.0
            lvl.append((h.parent, h.x, h.y, h.state, conf))
        nodes.append(lvl)
        m = min(h.cost for h in beam)
        beam = [h._replace(cost=h.cost - m, parent=None, node=j) for j, h in enumerate(beam)]
    # backtrack from the best final hypothesis
    out = [None] * len(frames); j = 0
    for k in range(len(frames) - 1, -1, -1):
        p, x, y, st, cf = nodes[k][j]
        out[k] = (frames[k]['t'], x, y, st, cf)
        j = p if p is not None and p >= 0 else 0
    return out


def frame_index(frames, labs):
    ts = [f['t'] for f in frames]; idx = {}
    for r in labs:
        k = min(bisect.bisect_left(ts, r['t']), len(ts) - 1)
        if k and abs(ts[k - 1] - r['t']) < abs(ts[k] - r['t']):
            k -= 1
        if abs(ts[k] - r['t']) < 0.02:
            idx[id(r)] = k
    return idx


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--balls', required=True); ap.add_argument('--players', required=True)
    ap.add_argument('--holdout', action='store_true', help='anchor only on training labels, score the held-out ones')
    ap.add_argument('--out', default='results/ballnet/fused')
    a = ap.parse_args()
    fb = pickle.load(gzip.open(a.balls))['frames']
    fp = pickle.load(gzip.open(a.players))['frames']
    tp = [f['t'] for f in fp]
    for f in fb:                                   # players from the player file (same analysed frames)
        k = min(bisect.bisect_left(tp, f['t']), len(tp) - 1)
        f['persons'] = fp[k]['persons'] if abs(tp[k] - f['t']) < 0.02 else []
    fb = [f for f in fb if D.in_play(f['t'])]
    mark_static(fb)
    print(f"static boxes: {sum(sum(f['static']) for f in fb)} of {sum(len(f['balls']) for f in fb)}", flush=True)
    labs = load_labels()
    held = lambda r: r['src'] == 'review' or D.is_val(r['t'])
    idx = frame_index(fb, labs)
    anchors = {}
    for r in labs:
        if r['kind'] == 'not_here' or id(r) not in idx or (a.holdout and held(r)):
            continue
        anchors[idx[id(r)]] = ('ball', r['x'], r['y']) if r['kind'] == 'ball' else ('none',)
    print(f'{len(fb)} analysed frames in play, {len(anchors)} anchor frames', flush=True)
    res = track(fb, anchors)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, 'track.csv'), 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['t', 'x', 'y', 'state', 'conf'])
        for t, x, y, st, cf in res:
            w.writerow([round(t, 3), '' if x is None else round(x, 1), '' if y is None else round(y, 1), st, round(cf, 3)])
    states = collections.Counter(r[3] for r in res)
    # score against labels that were not anchors (all labels in --holdout, else none are independent)
    rows = []
    yolo = lambda k: max(fb[k]['balls'], key=lambda b: b[4], default=None)
    for r in labs:
        if id(r) not in idx or (a.holdout and not held(r)):
            continue
        k = idx[id(r)]; t, x, y, st, cf = res[k]
        pt = (x, y, 1.0) if x is not None and st in ('label', 'detected', 'predicted') else (0, 0, 0.0)
        yb = yolo(k); yp = ((yb[0] + yb[2]) / 2, (yb[1] + yb[3]) / 2, yb[4]) if yb else (0, 0, 0.0)
        rows.append((r, verdict(r, pt, 0.5), verdict(r, yp, 0.5), st))
    net = {}
    if os.path.exists('results/ballnet/eval/pred.csv'):
        for q in csv.DictReader(open('results/ballnet/eval/pred.csv')):
            net[(q['src'], int(q['frame']))] = q['verdict']
    lines = [f'# Fused ball tracker{" (held-out labels only)" if a.holdout else ""}', '',
             f'{len(fb)} analysed frames in play (10 fps), {len(anchors)} hand-labelled anchor frames.', '',
             'States: ' + ', '.join(f'{k} {v}' for k, v in states.most_common()), '']
    if rows:
        def rate(sel, col):
            b = [x for x in rows if sel(x[0]) and x[0]['kind'] == 'ball']; n = [x for x in rows if sel(x[0]) and x[0]['kind'] == 'none']
            hb = sum(col(x) == 'hit' for x in b); hn = sum(col(x) == 'right' for x in n)
            return f'{hb}/{len(b)} ({hb / max(len(b), 1):.0%}) | {hn}/{len(n)} ({hn / max(len(n), 1):.0%})'
        groups = [('ball_review (never anchored)', lambda r: r['src'] == 'review'),
                  ('validation blocks', lambda r: r['src'] != 'review' and D.is_val(r['t']))] if a.holdout else \
                 [('all labels (anchored: sanity check)', lambda r: True)]
        lines += ['| labels | method | ball frames hit | no-ball frames right |', '|---|---|---|---|']
        for g, sel in groups:
            lines.append(f'| {g} | fused tracker | {rate(sel, lambda x: x[1])} |')
            lines.append(f'| {g} | YOLO best box | {rate(sel, lambda x: x[2])} |')
            if net:
                lines.append(f'| {g} | ball network run1 | {rate(sel, lambda x: net.get((x[0]["src"], x[0]["frame"]), ""))} |')
        st = collections.Counter((x[3], x[1]) for x in rows if x[0]['kind'] == 'ball')
        lines += ['', 'Ball frames by tracker state: ' + ', '.join(f'{s}/{v} {c}' for (s, v), c in sorted(st.items()))]
    open(os.path.join(a.out, 'report.md'), 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
