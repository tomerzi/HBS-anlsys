#!/usr/bin/env python3
"""Score the ball network and the tracker on the same labelled sequence frames.

  python ballnet/compare.py --net results/ballnet/h2/net.csv --tracker results/ballnet/h2/trk.csv --round 5
  python ballnet/compare.py --net results/ballnet/val_seq/net.csv --tracker results/ballnet/val_seq/trk.csv \
      --round 4 --seq 10 11 12 13 14 17

--net      csv(s) from ballnet/predict.py (frame,t,x,y,score); a point counts when score >= --thr
--tracker  csv t,x,y of the tracker run WITHOUT label anchors (a tracker fed the labels scores itself)
Labels: results/ball_models/ball_seq_labels.csv.  ok / point = ball at x,y; none / out = no game ball; skip ignored.
A frame with a ball is right when the method's point is within --px of the label; a no-ball frame is right when
the method gives no point.  Only frames where both methods could answer (prediction csv covers the time) count.
"""
import argparse, bisect, collections, csv, math, os

HERE = os.path.dirname(os.path.abspath(__file__))
LABELS = os.path.join(HERE, '..', 'results', 'ball_models', 'ball_seq_labels.csv')


def load_net(paths, thr):
    rows = sorted((float(r['t']), float(r['x']), float(r['y']), float(r['score']))
                  for p in paths for r in csv.DictReader(open(p)))
    ts = [r[0] for r in rows]

    def at(t):
        """(covered, point or None)"""
        j = bisect.bisect_left(ts, t)
        c = [rows[k] for k in (j - 1, j) if 0 <= k < len(rows)]
        q = min(c, key=lambda q: abs(q[0] - t)) if c else None
        if not q or abs(q[0] - t) > 0.03:
            return False, None
        return True, (q[1], q[2]) if q[3] >= thr else None
    return at


def load_tracker(path, gap=0.25):
    rows = sorted((float(r['t']), float(r['x']), float(r['y'])) for r in csv.DictReader(open(path)))
    ts = [r[0] for r in rows]

    def at(t):
        if not rows or t < ts[0] - 1 or t > ts[-1] + 1:
            return False, None
        j = bisect.bisect_left(ts, t)
        if j < len(rows) and abs(ts[j] - t) < 0.02:
            return True, rows[j][1:]
        if 0 < j < len(rows) and ts[j] - ts[j - 1] <= gap:
            a, b = rows[j - 1], rows[j]
            k = (t - a[0]) / (b[0] - a[0])
            return True, (a[1] + k * (b[1] - a[1]), a[2] + k * (b[2] - a[2]))
        return True, None
    return at


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--net', nargs='+', required=True)
    ap.add_argument('--tracker', required=True)
    ap.add_argument('--round', required=True)
    ap.add_argument('--seq', nargs='*')
    ap.add_argument('--thr', type=float, default=0.5)
    ap.add_argument('--px', type=float, default=18)
    ap.add_argument('--out', help='per-frame csv')
    a = ap.parse_args()
    net, trk = load_net(a.net, a.thr), load_tracker(a.tracker)
    tab = collections.defaultdict(collections.Counter)
    out = []
    for r in csv.DictReader(open(LABELS)):
        if r['round'] != a.round or (a.seq and r['seq'] not in a.seq) or r['verdict'] == 'skip':
            continue
        t = float(r['t'])
        (cn, pn), (ct, pt) = net(t), trk(t)
        if not (cn and ct):
            tab['not covered']['n'] += 1
            continue
        if r['x']:
            x, y = float(r['x']), float(r['y'])
            ok = [p is not None and math.hypot(p[0] - x, p[1] - y) <= a.px for p in (pn, pt)]
            kind = r['height'] or 'unsure'
        else:
            ok = [pn is None, pt is None]
            kind = 'no ball'
        both = 'both' if all(ok) else 'only network' if ok[0] else 'only tracker' if ok[1] else 'neither'
        for key in ('ALL', kind, 'seq ' + r['seq']):
            c = tab[key]
            c['n'] += 1; c['net'] += ok[0]; c['trk'] += ok[1]; c[both] += 1
        out.append([r['id'], r['seq'], t, kind, int(ok[0]), int(ok[1])])
    print(f"{'':12}{'frames':>7}{'network':>9}{'tracker':>9}{'both':>6}{'only net':>9}{'only trk':>9}{'neither':>8}")
    for key in sorted(tab, key=lambda k: (k != 'ALL', k.startswith('seq'), k)):
        c = tab[key]
        if key == 'not covered':
            print(f'{key:12}{c["n"]:>7}')
            continue
        print(f"{key:12}{c['n']:>7}{c['net']:>9}{c['trk']:>9}{c['both']:>6}{c['only network']:>9}"
              f"{c['only tracker']:>9}{c['neither']:>8}")
    if a.out:
        with open(a.out, 'w', newline='') as fh:
            w = csv.writer(fh); w.writerow(['id', 'seq', 't', 'kind', 'network_ok', 'tracker_ok']); w.writerows(out)


if __name__ == '__main__':
    main()
