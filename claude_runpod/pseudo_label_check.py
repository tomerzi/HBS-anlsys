"""How often is a pseudo-label wrong? Apply the pseudo-label rule ('sure' = exactly one raw box in the frame and the
tracker picked a real detection) to the hand-labelled frames, WITHOUT anchors (so labels cannot help), and compare."""
import bisect, math, sys, collections
sys.path.insert(0, '.')
import analyze_events as ae
from ball_truth import load_truth, load_heights
truth = load_truth(); H = load_heights(); tk = sorted(truth)
data = ae.load('results/full_match/detections_ballA.pkl.gz')
C = collections.Counter(); bad = []
for st in ae.stretches([f for f in data['frames'] if f['t'] < ae.MATCH_END]):
    g = ae.stretch_goal(st)
    if not g: continue
    j = bisect.bisect_left(tk, st[0]['t'] - 0.03)
    if not (j < len(tk) and tk[j] <= st[-1]['t'] + 0.03): continue
    for f, b in zip(st, ae.build(st, g, anchors={})):
        j = bisect.bisect_left(tk, f['t'] - 0.03)
        if j >= len(tk) or abs(tk[j] - f['t']) > 0.03: continue
        ball = b and b['ball']
        if not (ball and ball[4] and len(f['balls']) == 1): continue
        a = truth[tk[j]]
        if a is None: C['sure_but_label_none'] += 1; bad.append((tk[j], 'none')); continue
        d = math.hypot(ball[2]-a[0], ball[3]-a[1])
        k = 'correct' if d < 18 else ('near_18_40px' if d < 40 else 'wrong')
        C[k] += 1
        if k == 'wrong': bad.append((tk[j], round(d)))
n = sum(C.values())
for k, v in C.most_common(): print(f'{k:22s} {v:4d} {100*v/n:5.1f}%')
print('sure frames among labels:', n)
print('examples of wrong:', bad[:12])
