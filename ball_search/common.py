"""Shared by ball_search/train.py and ball_search/track.py: the data, the split, the weights and the features.

THE IDEA.  The labeller found the ball the way a person does: start from where the ball was a moment ago, look in the
squares around that place, prefer the square the ball was already heading to, and take the detection that sits there
even when the detector was unsure about it.  When there was no "moment ago" he searched the whole picture.
This model does the same over the detector's candidates:

  * the 3x3 grid: nine squares around the last known ball position (the middle one = "it stayed").  One square is
    CELL px per frame of gap, so the grid reaches 1.5 * CELL px per frame in every direction;
  * each candidate is described by the square it falls in, how far it is from the straight continuation of the
    path, whether it keeps the direction of the previous step, and the detector's confidence;
  * a small classifier, trained on the labeller's own answers, says how likely that candidate is THE ball.

Everything is in the pixels of the 1920x1080 frame, 10 analysed frames per second (as in the labelling tools).
"""
import bisect
import csv
import json
import math
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.join(ROOT, 'ball_search')
BALL_JSON = os.path.join(ROOT, 'ball_review', 'page', 'ball.json')
LABELS = os.path.join(ROOT, 'ball_review', 'train_hbs_human', 'ball_labels_all.csv')
META = os.path.join(HERE, 'data', 'label_meta.csv')

CELL = 50.0        # px per frame of gap: one square of the 3x3 grid (labels: 95% of steps <= 43 px ground, 73 px air)
HIT = 15.0         # px: a candidate this close to the label IS the labelled ball; a track this close is correct
MAX_GAP = 5        # frames (0.5 s): how far back "where the ball was a moment ago" may be
VMAX = 170.0       # px per frame: faster than this is not a ball (the labelling tool's own physics check)

FEATURES = ['conf', 'conf_rank', 'n_cands', 'conf_margin', 'x', 'y', 'has_prev', 'gap', 'dist', 'dist_rank', 'in_grid',
            'cell_0', 'cell_1', 'cell_2', 'cell_3', 'cell_4', 'cell_5', 'cell_6', 'cell_7', 'cell_8',
            'has_vel', 'off_path', 'cos_turn', 'speed_ratio', 'same_cell']
NAN = float('nan')
NEAR_DROP = ('x', 'y')             # with a known last position, where in the frame the ball is says nothing (the camera pans)


def cols(mode):
    """Feature columns of the NEAR model (ball's last place known), the FAR model (first ball of a stretch, whole
    picture) and the RETURN scorer (a lost ball coming back inside the allowed area)."""
    if mode == 'near':
        return [k for k, n in enumerate(FEATURES) if n not in NEAR_DROP]
    if mode == 'return':               # a ball that comes back inside the allowed area: the place is already decided
        return [k for k, n in enumerate(FEATURES) if n in ('conf', 'conf_rank', 'n_cands', 'conf_margin')]
    return [k for k, n in enumerate(FEATURES) if n in ('conf', 'conf_rank', 'n_cands', 'conf_margin', 'x', 'y')]


def split_of(t):
    """10-minute blocks of the match, as in the pixel network's split: block 4 = test (the same 245 frames it was
    scored on), block 3 = valid, blocks 0-2 = train.  Whole blocks, so neighbouring frames never straddle a split."""
    b = int(t // 600) % 5
    return 'test' if b == 4 else 'valid' if b == 3 else 'train'


def load_stretches():
    d = json.load(open(BALL_JSON))
    return d['stretches']


def load_meta():
    """t (rounded) -> how hard the frame was for the labeller: marked by hand, height, seconds spent."""
    M = {}
    if not os.path.exists(META):
        return M
    for r in csv.DictReader(open(META)):
        k = round(float(r['t']), 2); m = M.setdefault(k, dict(manual=False, height='', seconds=0.0, unsure=False))
        if r['verdict'] in ('point', 'cand') and r['how'] != 'accept-fill' and r['how'] != 'accept-sug':
            m['manual'] = True
        if r['verdict'] == 'skip':
            m['unsure'] = True
        if r['height']:
            m['height'] = 'air' if 'air' in (r['height'], m['height']) else r['height'] if not m['height'] else m['height']
        if r['seconds']:
            m['seconds'] = max(m['seconds'], float(r['seconds']))
    return M


def weight_of(m):
    """Balls the labeller struggled with count more.  1 = an ordinary frame he approved with one tap."""
    w = 1.0
    if m.get('manual'):
        w *= 3.0                      # he had to mark the ball himself: the tracker's suggestion was wrong or missing
    if m.get('height') == 'air':
        w *= 2.0                      # a ball in the air: 32% marked by hand, against 7% on the ground
    elif m.get('height') == 'unsure':
        w *= 1.5
    if m.get('seconds', 0) >= 3.0:
        w *= 1.5                      # he took his time: the median for an easy frame is 0.6 s
    return min(w, 8.0)


def load_truth():
    """Hand labels on frames that have detector candidates.  Returns {stretch id: {frame index: label}} where a
    label is dict(t, ball (bool), x, y, source, w, hard, split).  Only trust = human; later sources win."""
    S = load_stretches(); M = load_meta()
    ts = sorted((t, s['id'], i) for s in S for i, t in enumerate(s['t'])); tt = [a[0] for a in ts]

    def find(t):
        j = bisect.bisect_left(tt, t - 0.051)
        for q in (j, j + 1):
            if q < len(tt) and abs(tt[q] - t) <= 0.051:
                return ts[q][1], ts[q][2]
        return None

    rows = []
    for r in csv.DictReader(open(LABELS)):
        if r['trust'] != 'human' or r['video_id'] != 'hbs_match':
            continue
        rows.append(dict(t=float(r['t']), ball=r['ball'] == '1', x=float(r['x']) if r['ball'] == '1' else None,
                         y=float(r['y']) if r['ball'] == '1' else None, source=r['source']))
    if os.path.exists(META):                                    # answers of sequence pages not yet in the labels table
        have = {round(r['t'], 2) for r in rows}
        for r in csv.DictReader(open(META)):
            if r['page'].startswith(('seq_', 'check_')) and round(float(r['t']), 2) not in have and r['verdict'] in ('ok', 'point', 'none'):
                ball = r['verdict'] != 'none'
                rows.append(dict(t=float(r['t']), ball=ball, x=float(r['x']) if ball else None, y=float(r['y']) if ball else None,
                                 source=r['page'] + ':' + r['verdict'] + ':' + (r['height'] or '-')))
    T = {}
    for r in rows:
        hit = find(r['t'])
        if hit is None:
            continue
        m = dict(M.get(round(r['t'], 2), {}))
        src = r['source']
        if not m:                                                # no page record: read the hardness off the source name
            m = dict(manual=src.split(':')[1] in ('point', 'cand') if ':' in src else False,
                     height=src.split(':')[2] if src.count(':') >= 2 and src.split(':')[2] in ('air', 'ground', 'unsure') else '')
        r['w'] = weight_of(m); r['hard'] = bool(m.get('manual') or m.get('height') == 'air')
        r['manual'] = bool(m.get('manual')); r['air'] = m.get('height') == 'air'
        r['split'] = split_of(r['t']); r['from_review'] = src.startswith('ball_review')
        T.setdefault(hit[0], {})[hit[1]] = r
    return S, T


def cell_of(dx, dy, r):
    """Which of the nine squares around the last position: 0..8, row by row from top-left; 4 = stayed.  None = outside."""
    if abs(dx) > 1.5 * r or abs(dy) > 1.5 * r:
        return None
    col = 0 if dx < -0.5 * r else 2 if dx > 0.5 * r else 1
    row = 0 if dy < -0.5 * r else 2 if dy > 0.5 * r else 1
    return row * 3 + col


def features(cands, last=None, gap=1, before=None, gap_before=1):
    """One row of FEATURES per candidate.  cands = [[x, y, conf], ...]; last = (x, y) of the ball `gap` frames ago;
    before = (x, y) of the ball `gap_before` frames before that.  Missing context -> NaN (the trees handle it)."""
    n = len(cands); order = sorted(range(n), key=lambda j: -cands[j][2]); rank = {j: k for k, j in enumerate(order)}
    dists = [math.hypot(c[0] - last[0], c[1] - last[1]) for c in cands] if last else None
    drank = {j: k for k, j in enumerate(sorted(range(n), key=lambda j: dists[j]))} if last else None
    out = []
    for j, c in enumerate(cands):
        other = max([cands[k][2] for k in range(n) if k != j], default=0.0)
        f = [c[2], rank[j], n, c[2] - other, c[0] / 1920.0, c[1] / 1080.0, 1.0 if last else 0.0, gap if last else NAN]
        if last:
            r = CELL * gap; dx, dy = c[0] - last[0], c[1] - last[1]; ce = cell_of(dx, dy, r)
            f += [dists[j] / r, drank[j], 0.0 if ce is None else 1.0] + [1.0 if ce == q else 0.0 for q in range(9)]
            if before:
                vx, vy = (last[0] - before[0]) / gap_before, (last[1] - before[1]) / gap_before        # px per frame
                px, py = last[0] + vx * gap, last[1] + vy * gap                                        # straight continuation
                sp, st = math.hypot(vx, vy), math.hypot(dx, dy) / gap
                cos = (vx * dx + vy * dy) / (sp * math.hypot(dx, dy)) if sp > 2 and math.hypot(dx, dy) > 2 else NAN
                prev_cell = cell_of(vx, vy, CELL)
                f += [1.0, math.hypot(c[0] - px, c[1] - py) / r, cos, st / max(sp, 5.0),
                      1.0 if ce is not None and ce == prev_cell else 0.0]
            else:
                f += [0.0, NAN, NAN, NAN, NAN]
        else:
            f += [NAN, NAN, NAN] + [NAN] * 9 + [0.0, NAN, NAN, NAN, NAN]
        out.append(f)
    return out


def context(labels, i):
    """Where the ball was before frame i, from the labels: (last, gap, before, gap_before) or (None, ...)."""
    last = gap = before = gb = None
    for g in range(1, MAX_GAP + 1):
        a = labels.get(i - g)
        if a and a['ball']:
            last, gap = (a['x'], a['y']), g
            for g2 in range(1, MAX_GAP + 1):
                b = labels.get(i - g - g2)
                if b and b['ball']:
                    before, gb = (b['x'], b['y']), g2; break
            break
    return last, gap or 1, before, gb or 1


def target(cands, lab):
    """Index of the candidate that is the labelled ball, or None (no ball in view, or the detector did not see it)."""
    if not lab['ball'] or not cands:
        return None
    d = [math.hypot(c[0] - lab['x'], c[1] - lab['y']) for c in cands]; j = min(range(len(d)), key=d.__getitem__)
    return j if d[j] <= HIT else None
