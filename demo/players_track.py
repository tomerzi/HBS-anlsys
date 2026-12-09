"""Players on every video frame of the clip, so nobody blinks out.

The match file has players only 10 times a second and a player missed in one of those frames is gone from the
picture.  Here: a person detector (YOLO, every frame of the 30 fps clip) -> each box's feet put on the pitch with
the camera of that moment -> tracks matched frame to frame on the pitch (Hungarian, metres) -> short gaps (up to
0.5 s, at a running pace) filled in by interpolation on the pitch -> team per track by vote: the team of the match file's player
whose box overlaps, else the nearest shirt colour among the labelled boxes.

  dets = pickle of per-frame arrays [x1, y1, x2, y2, conf, cls] in the 1280x720 clip
"""
import math, pickle

import cv2, numpy as np
from scipy.optimize import linear_sum_assignment

SC = 1920 / 1280            # clip pixels -> picture pixels
MAX_GAP = 15                # frames (0.5 s) a track may be unseen and still be filled in
MIN_LEN = 10                # frames: shorter tracks are noise (unless the VLM saw them twice)
STITCH = 30                 # frames: a track that ends may be continued by one that starts this soon after
TILE_Y = (308, 411)         # the VLM's tile edges (rows of 720 px: 0-411 and 308-720), where a person can be cut
SEEN_GAP = 3                # frames: a gap this short between sightings (the VLM runs every 3rd frame) counts as seen


def merge_vlm(arr):
    """VLM boxes (x1, y1, x2, y2, conf) from overlapping tiles: drop boxes inside others, join a person cut at a tile edge."""
    bs = [list(map(float, b[:4])) for b in arr]
    changed = True
    while changed:
        changed = False
        for i in range(len(bs)):
            for j in range(len(bs)):
                if i == j:
                    continue
                a, b = bs[i], bs[j]
                xo = max(0, min(a[2], b[2]) - max(a[0], b[0])) / max(min(a[2] - a[0], b[2] - b[0]), 1e-6)
                gap = max(a[1], b[1]) - min(a[3], b[3])
                u = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                if inside(a, b) > 0.7 or iou(a, b) > 0.5 or (xo > 0.6 and -6 < gap < 8 and (u[3] - u[1]) < 4.5 * (u[2] - u[0]) and
                                                                  any(abs(e - y) < 6 for e in (min(a[3], b[3]), max(a[1], b[1])) for y in TILE_Y)):
                    bs[j] = u if not inside(a, b) > 0.7 else b
                    del bs[i]; changed = True; break
            if changed:
                break
    return bs


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x2 - x1) * max(0, y2 - y1)
    return i / max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i, 1e-6)


def inside(a, b):
    """Share of box a that lies inside box b."""
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    return max(0, x2 - x1) * max(0, y2 - y1) / max((a[2] - a[0]) * (a[3] - a[1]), 1e-6)


def same_spot(o, q):
    """Two boxes over one person: feet within 1 m on the pitch and mostly the same columns of the picture."""
    a, b = o['box'], q['box']
    xo = max(0, min(a[2], b[2]) - max(a[0], b[0])) / max(min(a[2] - a[0], b[2] - b[0]), 1e-6)
    return math.hypot(o['u'] - q['u'], o['d'] - q['d']) < 1.0 and xo > 0.6


def shirt(img, box):
    """Colour of the upper body: hue/saturation histogram of the middle of the box's top half."""
    x1, y1, x2, y2 = [int(v / SC) for v in box]
    h, w = y2 - y1, x2 - x1
    roi = img[max(y1 + int(h * 0.15), 0):max(y1 + int(h * 0.5), 1), max(x1 + int(w * 0.25), 0):max(x1 + int(w * 0.75), 1)]
    if roi.size == 0:
        return None
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    m = ((hsv[..., 1] > 50) & (hsv[..., 2] > 50)).astype(np.uint8)       # skip grass-dark and white
    hist = cv2.calcHist([hsv], [0, 1], m, [18, 4], [0, 180, 0, 256]).ravel()
    white = float(((hsv[..., 1] < 50) & (hsv[..., 2] > 150)).mean())
    v = np.append(hist / max(hist.sum(), 1), white)
    return v


def build(video, dets, t_start, fps, state_at, U=(-38, 38), D=(-4, 70), vlm=None):
    """Returns per frame k a list of (tid, team, u, d, box, seen) and the tracks."""
    cap = cv2.VideoCapture(video)
    obs = []                                   # per frame: list of dict(u, d, box, team_hint, feat)
    for k, arr in enumerate(dets):
        ok, img = cap.read()
        if not ok:
            break
        st = state_at(t_start + k / fps)
        if st is None:
            obs.append([]); continue
        I2W = np.linalg.inv(st['W2I'])
        old = [(tm, box) for _, tm, u, d, box in st['players']]
        cur = []
        vb = merge_vlm(vlm[k]) if vlm and k in vlm else []
        src = [(b, 0.9, True) for b in vb]
        src += [(a[:4], a[4], False) for a in arr if all(iou(a[:4], b) < 0.3 and inside(a[:4], b) < 0.6 for b in vb)]
        for (x1, y1, x2, y2), conf, isv in src:
            box = [x1 * SC, y1 * SC, x2 * SC, y2 * SC]
            if box[3] - box[1] < 22:
                continue
            p = I2W @ np.array([(box[0] + box[2]) / 2, box[3], 1.0]); u, d = p[0] / p[2], p[1] / p[2]
            if not (U[0] <= u <= U[1] and D[0] <= d <= D[1]):
                continue
            hint = max(((iou(box, ob), tm) for tm, ob in old), default=(0, None))
            cur.append(dict(u=u, d=d, box=box, conf=float(conf), hint=hint[1] if hint[0] > 0.3 else None,
                            feat=shirt(img, box), vlm=isv))
        # two boxes on one player: keep the surer one (the VLM's boxes first: it separates players standing close)
        cur.sort(key=lambda o: (not o['vlm'], -(o['box'][3] - o['box'][1])))
        keep = []
        for o in cur:
            if all(iou(o['box'], q['box']) < 0.5 and inside(o['box'], q['box']) < 0.6 and
                   (o['vlm'] and q['vlm'] or not same_spot(o, q)) for q in keep):
                keep.append(o)
        obs.append(keep)
    # tracking on the pitch
    tracks, live = [], []
    for k, cur in enumerate(obs):
        live = [tk for tk in live if k - tk['k'][-1] <= MAX_GAP]
        if live and cur:
            C = np.full((len(live), len(cur)), 1e6)
            for i, tk in enumerate(live):
                gap = k - tk['k'][-1]
                # predict with the track's recent velocity
                if len(tk['k']) >= 4:
                    j = max(0, len(tk['k']) - 6)
                    dt = tk['k'][-1] - tk['k'][j]
                    vu = (tk['u'][-1] - tk['u'][j]) / max(dt, 1); vd = (tk['d'][-1] - tk['d'][j]) / max(dt, 1)
                else:
                    vu = vd = 0.0
                pu, pd = tk['u'][-1] + vu * min(gap, 15), tk['d'][-1] + vd * min(gap, 15)
                gate = 0.9 + 0.12 * gap
                for j2, o in enumerate(cur):
                    dist = math.hypot(o['u'] - pu, o['d'] - pd)
                    if dist <= min(gate, 4.0):
                        C[i, j2] = dist + (2.0 if (o['hint'] and tk['votes'] and
                                                   max(tk['votes'], key=tk['votes'].get) != o['hint']) else 0)
            ri, ci = linear_sum_assignment(C)
            used = set()
            for i, j2 in zip(ri, ci):
                if C[i, j2] < 1e5:
                    add(live[i], k, cur[j2]); used.add(j2)
            new = [o for j2, o in enumerate(cur) if j2 not in used]
        else:
            new = cur
        for o in new:
            tk = dict(id=len(tracks), k=[], u=[], d=[], box=[], votes={}, feats=[], nv=0)
            add(tk, k, o); tracks.append(tk); live.append(tk)
    # stitch: a track that ends, continued by one that starts soon after, close enough for a run
    tracks.sort(key=lambda tk: tk['k'][0])
    for tk in tracks:
        tk['alive'] = True
    for b in tracks:
        best = None
        for a in tracks:
            if a is b or not a['alive'] or a['k'][-1] >= b['k'][0] or b['k'][0] - a['k'][-1] > STITCH:
                continue
            gap = b['k'][0] - a['k'][-1]
            dist = math.hypot(b['u'][0] - a['u'][-1], b['d'][0] - a['d'][-1])
            if dist > 1.0 + 7.0 * gap / 30:
                continue
            va, vb_ = a['votes'], b['votes']
            if va and vb_ and max(va, key=va.get) != max(vb_, key=vb_.get):
                continue
            if best is None or dist < best[0]:
                best = (dist, a)
        if best:
            a = best[1]
            for kk, u, d, bx in zip(b['k'], b['u'], b['d'], b['box']):
                a['k'].append(kk); a['u'].append(u); a['d'].append(d); a['box'].append(bx)
            for t_, n_ in b['votes'].items():
                a['votes'][t_] = a['votes'].get(t_, 0) + n_
            a['feats'] = (a['feats'] + b['feats'])[:60]; a['nv'] += b['nv']
            b['alive'] = False
    tracks = [tk for tk in tracks if tk['alive'] and (len(tk['k']) >= MIN_LEN or tk['nv'] >= 2)]
    # team: vote of overlapping match-file players, else nearest shirt colour
    lab = [(f, max(tk['votes'], key=tk['votes'].get)) for tk in tracks if tk['votes'] for f in tk['feats']]
    if lab:
        F = np.array([f for f, _ in lab]); L = [t for _, t in lab]
    for tk in tracks:
        if tk['votes'] and sum(tk['votes'].values()) >= 3:
            tk['team'] = max(tk['votes'], key=tk['votes'].get)
        elif lab and tk['feats']:
            score = {}
            for f in tk['feats']:
                dd = np.abs(F - f).sum(1); nn = np.argsort(dd)[:15]
                for j in nn:
                    score[L[j]] = score.get(L[j], 0) + 1
            tk['team'] = max(score, key=score.get)
        else:
            tk['team'] = 'other'
    # every frame: seen boxes as they are; gaps filled on the pitch, smoothed
    n = len(obs); per = [[] for _ in range(n)]
    for tk in tracks:
        ks = np.array(tk['k']); us = np.array(tk['u']); ds = np.array(tk['d'])
        ws = np.array([b[2] - b[0] for b in tk['box']]); hs = np.array([b[3] - b[1] for b in tk['box']])
        full = np.arange(ks[0], ks[-1] + 1)
        U_, D_ = np.interp(full, ks, us), np.interp(full, ks, ds)
        k5 = np.ones(5) / 5
        if len(full) > 5:
            U_ = np.convolve(np.pad(U_, 2, mode='edge'), k5, 'valid'); D_ = np.convolve(np.pad(D_, 2, mode='edge'), k5, 'valid')
        W_, H_ = np.interp(full, ks, ws), np.interp(full, ks, hs)
        seen = dict(zip(tk['k'], tk['box']))
        near = set(tk['k'])                              # short gaps between sightings count as seen
        for a, b in zip(ks, ks[1:]):
            if b - a <= SEEN_GAP:
                near.update(range(a, b))
        ok = np.ones(len(full), bool)                    # a gap is filled only if the jump across it is a run
        for a, b in zip(range(len(ks) - 1), range(1, len(ks))):
            gap = ks[b] - ks[a]
            if gap > 1 and math.hypot(us[b] - us[a], ds[b] - ds[a]) / (gap / 30) > 8.0 + 15.0 / gap:
                ok[ks[a] + 1 - ks[0]:ks[b] - ks[0]] = False
        for kk, u, d, w, h, good in zip(full, U_, D_, W_, H_, ok):
            if not good:
                continue
            per[kk].append((tk['id'], tk['team'], float(u), float(d), seen.get(kk), (float(w), float(h)), kk in near))
    # a filled-in player where a seen one already stands is the same player twice: drop it
    for k, P in enumerate(per):
        keep = [p for p in P if p[6]]
        for p in sorted((p for p in P if not p[6]), key=lambda p: p[0]):
            if all(math.hypot(p[2] - q[2], p[3] - q[3]) > 1.6 for q in keep):
                keep.append(p)
        for tm in ('red', 'green'):                     # never more than 10 outfield players a team
            mine = [p for p in keep if p[1] == tm]
            if len(mine) > 10:
                drop = sorted(mine, key=lambda p: p[6])[:len(mine) - 10]
                keep = [p for p in keep if p not in drop]
        per[k] = keep
    return bridge(per), tracks


def bridge(per, R=1.5, LOOK=8):
    """A player gone for a few frames and back in the same place (often another track id): fill the gap.
    Matching is on the pitch, with the distance a runner can cover growing with the gap."""
    per = [list(f) for f in per]
    for k in range(1, len(per) - 1):
        for p in per[k - 1]:
            if any(math.hypot(p[2] - q[2], p[3] - q[3]) < R for q in per[k]):
                continue
            for j in range(1, LOOK + 1):
                if k + j >= len(per):
                    break
                lim = R + 8.0 * j / 30
                m = [q for q in per[k + j] if math.hypot(p[2] - q[2], p[3] - q[3]) < lim and (q[1] == p[1] or 'other' in (p[1], q[1]))]
                if m:
                    q = min(m, key=lambda q: math.hypot(p[2] - q[2], p[3] - q[3]))
                    for i in range(j):
                        f = (i + 1) / (j + 1)
                        per[k + i].append((p[0], p[1], p[2] + f * (q[2] - p[2]), p[3] + f * (q[3] - p[3]), None,
                                           (p[5][0] + f * (q[5][0] - p[5][0]), p[5][1] + f * (q[5][1] - p[5][1])), True))
                    break
    return per


def add(tk, k, o):
    tk['k'].append(k); tk['u'].append(o['u']); tk['d'].append(o['d']); tk['box'].append(o['box'])
    tk['nv'] += o.get('vlm', False)
    if o['hint']:
        tk['votes'][o['hint']] = tk['votes'].get(o['hint'], 0) + 1
    if o['feat'] is not None and len(tk['feats']) < 40:
        tk['feats'].append(o['feat'])


def place(per_k, W2I, seen_flag=False):
    """Players of one frame as (tid, team, u, d, box[, seen]): a filled-in player gets a box at its projected feet."""
    out = []
    for tid, tm, u, d, box, (w, h), seen in per_k:
        if box is None:
            p = W2I @ np.array([u, d, 1.0]); x, y = p[0] / p[2], p[1] / p[2]
            box = [x - w / 2, y - h, x + w / 2, y]
        out.append((tid, tm, u, d, box, seen) if seen_flag else (tid, tm, u, d, box))
    return out
