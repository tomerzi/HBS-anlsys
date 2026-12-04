#!/usr/bin/env python3
"""Check the label corridor honestly: anchor on every other round-2 label, score on the ones left out.

  python tune_corridor.py results/full_match/detections_ballA.pkl.gz
"""
import bisect, csv, sys
import analyze_events as ae
from tune_ball_track import score

rows = [r for r in csv.DictReader(open('results/ball_models/ball_truth_labels.csv'))]
pt = lambda r: None if r['verdict'] == 'none' else (float(r['x']), float(r['y']))
use = [r for r in rows if r['verdict'] != 'skip']
r2 = [r for r in use if r['round'] == '2']
held = {float(r['t']): pt(r) for i, r in enumerate(r2) if i % 2}
anch = {float(r['t']): pt(r) for r in use if float(r['t']) not in held}
data = ae.load(sys.argv[1]); tk = sorted(held); sts = []
for st in ae.stretches([f for f in data['frames'] if f['t'] < ae.MATCH_END]):
    j = bisect.bisect_left(tk, st[0]['t'] - 0.03)
    if j < len(tk) and tk[j] <= st[-1]['t'] + 0.03 and ae.stretch_goal(st):
        sts.append((st, ae.stretch_goal(st)))
print('no anchors     ', score(sts, held))
for s_, px in [(0.0, 60), (0.8, 40), (0.8, 60), (0.8, 100), (1.2, 60)]:
    ae.CORRIDOR_S, ae.CORRIDOR_PX = s_, px
    print('corridor', s_, px, score(sts, held, anchors=anch))
