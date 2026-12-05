"""Run from the repo root: python claude_runpod/ball_error_breakdown.py
Where does the ball pipeline fail? For every hand-labelled frame with a ball:
  detector_hit = some raw detection of model A within 18 px of the label
  tracker_hit  = the tracker's chosen ball within 18 px
Failures split into: detector missed (no box near the ball) vs tracker chose wrong (box existed, not picked)."""
import bisect, math, os, sys, collections
sys.path.insert(0, '.')
import analyze_events as ae
from ball_truth import load_truth, load_heights
truth = load_truth(); heights = load_heights(); tk = sorted(truth)
data = ae.load('results/full_match/detections_ballA.pkl.gz')
C = collections.Counter(); byh = collections.defaultdict(collections.Counter); nballs = []
for st in ae.stretches([f for f in data['frames'] if f['t'] < ae.MATCH_END]):
    j = bisect.bisect_left(tk, st[0]['t'] - 0.03)
    if not (j < len(tk) and tk[j] <= st[-1]['t'] + 0.03): continue
    g = ae.stretch_goal(st)
    if not g: continue
    b = ae.build(st, g, anchors={})
    for f, o in zip(st, b):
        j = bisect.bisect_left(tk, f['t'] - 0.03)
        if j >= len(tk) or abs(tk[j] - f['t']) > 0.03: continue
        a = truth[tk[j]]
        if a is None:
            C['label_no_ball'] += 1; C['nb_raw_boxes_anyway'] += bool(f['balls']); continue
        det = any(math.hypot((x1+x2)/2-a[0], (y1+y2)/2-a[1]) < 18 for x1,y1,x2,y2,c in f['balls'])
        ball = o['ball'] if o else None
        trk = bool(ball and math.hypot(ball[2]-a[0], ball[3]-a[1]) < 18)
        k = 'ok' if trk else ('detector_missed' if not det else 'tracker_wrong')
        C[k] += 1; C['n'] += 1; nballs.append(len(f['balls']))
        byh[heights.get(tk[j], '?')][k] += 1
n = C['n']
for k in ('ok', 'detector_missed', 'tracker_wrong'):
    print(f'{k:16s} {C[k]:4d}  {100*C[k]/n:5.1f}%')
print('labelled frames with ball:', n, '| frames labelled "no ball":', C['label_no_ball'], 'of them with boxes anyway:', C['nb_raw_boxes_anyway'])
print('mean raw ball boxes per frame:', round(sum(nballs)/len(nballs), 2))
print('by ball height:'); [print(' ', h, dict(c)) for h, c in byh.items()]
