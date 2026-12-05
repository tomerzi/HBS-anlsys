#!/usr/bin/env python3
"""Sequence-tool answers -> results/ball_models/ball_seq_labels.csv (read by ballnet/data.py).

  python ballnet/import_seq_labels.py tools/ball_seq_r4/frames.json answers.json [more answer files ...]

Answer files: the tool's database documents (a JSON list, or one JSON document per line), or the text the tool's
"send" box shows (first line BS1, then id,verdict,x,y,height,checked).  Later files win for the same frame.
Columns: id, round, seq, k, t, frame, verdict (ok / point / none / out / skip), x, y (1920x1080 video px),
height (ground / air / unsure), checked (1 = the labeller confirmed a frame the physics check flagged).
"""
import csv, json, os, sys

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'ball_models', 'ball_seq_labels.csv')
COLS = ['id', 'round', 'seq', 'k', 't', 'frame', 'verdict', 'x', 'y', 'height', 'checked']


def read_answers(path):
    txt = open(path).read().strip()
    if txt.startswith('BS1'):
        for line in txt.splitlines()[1:]:
            i, v, x, y, h, c = (line.split(',') + [''] * 6)[:6]
            yield dict(id=i, verdict=v, x=float(x) if x else None, y=float(y) if y else None, h=h or None, checked=bool(c))
        return
    docs = json.loads(txt) if txt.startswith('[') else [json.loads(l) for l in txt.splitlines() if l.strip()]
    for d in docs:
        yield d.get('data', d)


def main():
    frames = {f['id']: f for f in json.load(open(sys.argv[1]))}
    rnd = os.path.basename(os.path.dirname(os.path.abspath(sys.argv[1]))).split('_r')[-1]
    rows = {}
    if os.path.exists(OUT):
        rows = {(r['round'], r['id']): r for r in csv.DictReader(open(OUT))}
    n = 0
    for p in sys.argv[2:]:
        for a in read_answers(p):
            f = frames.get(a.get('id'))
            if not f:
                continue
            ball = a.get('x') is not None and a.get('verdict') in ('ok', 'point')
            rows[(rnd, f['id'])] = dict(id=f['id'], round=rnd, seq=f['seq'], k=f['k'], t=f['t'], frame=f['frame'],
                                        verdict=a['verdict'], x=round(a['x'] * f['s'], 1) if ball else '',
                                        y=round(a['y'] * f['s'], 1) if ball else '', height=a.get('h') or '',
                                        checked=1 if a.get('checked') else '')
            n += 1
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, 'w', newline='') as fh:
        w = csv.DictWriter(fh, COLS); w.writeheader()
        w.writerows(sorted(rows.values(), key=lambda r: (str(r['round']), r['id'])))
    print(f'{n} answers read, {len(rows)} rows -> {OUT}')


if __name__ == '__main__':
    main()
