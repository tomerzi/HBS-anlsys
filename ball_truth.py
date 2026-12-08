#!/usr/bin/env python3
"""Phone ball-check answers -> ground-truth ball positions (results/ball_models/ball_truth_labels.csv).

  python ball_truth.py <round-1 answers dir>:tools/ball_check/frames.json <round-2 answers dir>:tools/ball_check_red/frames.json

Each argument: a folder of answers read from one phone page's db (one json per frame) and that page's frames.json.

The person always marked the GAME ball (not spare balls off the pitch), so these rows are the truth the tracker
is tuned and anchored on (analyze_events.build(..., anchors=...)).  They are NOT training data for the model.
Columns: round, id, name, t (video s), frame (video frame index), verdict, x, y (video pixels, empty when no ball),
had_box (a model detection was on the real ball), tracker_x, tracker_y (old tracker's choice), tracker_ok.
verdict: ok = tracker was right, cand = another model detection, point = real ball without a model box,
none = no ball visible, skip = not sure (no position).
"""
import argparse, csv, glob, json, math, os

VIDEO_W, FPS = 1920, 30000 / 1001
OUT = 'results/ball_models/ball_truth_labels.csv'


SEQ = 'results/ball_models/ball_seq_labels.csv'     # round 4+: sequence labels with ball height (make_ball_seq.py)


def load_truth(path=OUT, seq=SEQ):
    """{t: (x, y) in video pixels | None (no ball / out of play)} - skipped frames left out.
    Single-frame rounds first, then the sequence labels (a frame labelled in both keeps the newer sequence label)."""
    out = {}
    for p in (path, seq):
        if not p or not os.path.exists(p):
            continue
        for r in csv.DictReader(open(p)):
            if r['verdict'] in ('none', 'out'):
                out[float(r['t'])] = None
            elif r['x']:
                out[float(r['t'])] = (float(r['x']), float(r['y']))
    return out


def load_net_anchors(paths, thr=0.9, truth=None):
    """{t: (x, y)}: the ball network's confident points (ballnet/predict.py csv files, score >= thr) as extra
    anchors.  Human labels win: network points within 0.05 s of a label in `truth` are dropped, then truth is merged.
    On the second-half round-5 labels this lifted the tracker from 55 to 88 of 94 right (first-half sequences
    unchanged at 165 of 172)."""
    import bisect
    truth = truth or {}
    tk = sorted(truth); out = {}
    for p in paths:
        for r in csv.DictReader(open(p)):
            if float(r['score']) < thr:
                continue
            t = float(r['t']); j = bisect.bisect_left(tk, t)
            if any(0 <= k < len(tk) and abs(tk[k] - t) <= 0.05 for k in (j - 1, j)):
                continue
            out[t] = (float(r['x']), float(r['y']))
    out.update(truth)
    return out


def load_heights(seq=SEQ):
    """{t: 'ground' | 'air' | 'unsure'} from the sequence labels."""
    if not os.path.exists(seq):
        return {}
    return {float(r['t']): r['height'] for r in csv.DictReader(open(seq)) if r['height']}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('rounds', nargs='+', help='answers_dir:frames.json, one per labelling round')
    a = ap.parse_args()
    rows = []
    for rnd, arg in enumerate(a.rounds, 1):
        ans, frames = arg.rsplit(':', 1)
        rows += read_round(rnd, ans, frames)
    write(rows)


def read_round(rnd, answers, frames):
    fr = {f['id']: f for f in json.load(open(frames))}
    rows = []
    for p in sorted(glob.glob(os.path.join(answers, '*.json'))):
        d = json.load(open(p)); d = d.get('data', d)
        f = fr[d['id']]; s = VIDEO_W / f['w']; v = d['verdict']
        x = y = None
        if v in ('ok', 'cand', 'point') and d.get('x') is not None:
            x, y = d['x'] * s, d['y'] * s
        tr = f['tracked']; tx, ty = (tr[0] * s, tr[1] * s) if tr else (None, None)
        had = x is not None and any(math.hypot(c[0] * s - x, c[1] * s - y) < 18 for c in f['cands'])
        ok = '' if v == 'skip' else int((x is None and tr is None) if v == 'none' else
                                         (tr is not None and x is not None and math.hypot(tx - x, ty - y) < 18))
        rows.append([rnd, d['id'], f['name'], f['t'], round(f['t'] * FPS), v, '' if x is None else round(x, 1),
                     '' if y is None else round(y, 1), int(had), '' if tx is None else round(tx, 1),
                     '' if ty is None else round(ty, 1), ok])
    return rows


def write(rows):
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, 'w', newline='') as fo:
        w = csv.writer(fo)
        w.writerow(['round', 'id', 'name', 't', 'frame', 'verdict', 'x', 'y', 'had_box', 'tracker_x', 'tracker_y', 'tracker_ok'])
        w.writerows(rows)
    for rnd in sorted({r[0] for r in rows}):
        rr = [r for r in rows if r[0] == rnd]; judged = [r for r in rr if r[-1] != '']
        print(f'round {rnd}: {len(rr)} labels, tracker shown on the page right on', sum(r[-1] for r in judged), 'of', len(judged))
    print('->', OUT)


if __name__ == '__main__':
    main()
