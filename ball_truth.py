#!/usr/bin/env python3
"""Phone ball-check answers -> ground-truth ball positions (results/ball_models/ball_truth_labels.csv).

  python ball_truth.py <answers dir from the artifact db> [--frames tools/ball_check/frames.json]

The person always marked the GAME ball (not spare balls off the pitch), so these rows are the truth the tracker
is tuned and anchored on (analyze_events.build(..., anchors=...)).  They are NOT training data for the model.
Columns: id, name, t (video s), frame (video frame index), verdict, x, y (video pixels, empty when no ball),
had_box (a model detection was on the real ball), tracker_x, tracker_y (old tracker's choice), tracker_ok.
verdict: ok = tracker was right, cand = another model detection, point = real ball without a model box,
none = no ball visible, skip = not sure (no position).
"""
import argparse, csv, glob, json, math, os

VIDEO_W, FPS = 1920, 30000 / 1001
OUT = 'results/ball_models/ball_truth_labels.csv'


def load_truth(path=OUT):
    """{t: (x, y) in video pixels | None (no ball)} - skipped frames left out."""
    out = {}
    for r in csv.DictReader(open(path)):
        if r['verdict'] == 'none':
            out[float(r['t'])] = None
        elif r['x']:
            out[float(r['t'])] = (float(r['x']), float(r['y']))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('answers'); ap.add_argument('--frames', default='tools/ball_check/frames.json')
    a = ap.parse_args()
    fr = {f['id']: f for f in json.load(open(a.frames))}
    rows = []
    for p in sorted(glob.glob(os.path.join(a.answers, '*.json'))):
        d = json.load(open(p)); d = d.get('data', d)
        f = fr[d['id']]; s = VIDEO_W / f['w']; v = d['verdict']
        x = y = None
        if v in ('ok', 'cand', 'point') and d.get('x') is not None:
            x, y = d['x'] * s, d['y'] * s
        tr = f['tracked']; tx, ty = (tr[0] * s, tr[1] * s) if tr else (None, None)
        had = x is not None and any(math.hypot(c[0] * s - x, c[1] * s - y) < 18 for c in f['cands'])
        ok = '' if v == 'skip' else int((x is None and tr is None) if v == 'none' else
                                         (tr is not None and x is not None and math.hypot(tx - x, ty - y) < 18))
        rows.append([d['id'], f['name'], f['t'], round(f['t'] * FPS), v, '' if x is None else round(x, 1),
                     '' if y is None else round(y, 1), int(had), '' if tx is None else round(tx, 1),
                     '' if ty is None else round(ty, 1), ok])
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, 'w', newline='') as fo:
        w = csv.writer(fo)
        w.writerow(['id', 'name', 't', 'frame', 'verdict', 'x', 'y', 'had_box', 'tracker_x', 'tracker_y', 'tracker_ok'])
        w.writerows(rows)
    judged = [r for r in rows if r[-1] != '']
    print(len(rows), 'labels ->', OUT, '| old tracker right on', sum(r[-1] for r in judged), 'of', len(judged))


if __name__ == '__main__':
    main()
