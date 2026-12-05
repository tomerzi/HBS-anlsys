import bisect, math, sys, collections
sys.path.insert(0, '.')
import analyze_events as ae
from ball_truth import load_truth, load_heights
truth = load_truth(); H = load_heights(); tk = sorted(truth)
P = (-36.0, 34.8, -0.8, 60.0)
def zone(u, d):
    if P[0] <= u <= P[1] and P[2] <= d <= P[3]: return 'inside'
    m = max(P[0]-u, u-P[1], P[2]-d, d-P[3]); return 'out<5m' if m < 5 else 'out>5m'
data = ae.load('results/full_match/detections_ballA.pkl.gz')
W = collections.Counter(); T = collections.Counter(); Hw = collections.Counter()
for st in ae.stretches([f for f in data['frames'] if f['t'] < ae.MATCH_END]):
    j = bisect.bisect_left(tk, st[0]['t'] - 0.03)
    if not (j < len(tk) and tk[j] <= st[-1]['t'] + 0.03): continue
    g = ae.stretch_goal(st)
    if not g: continue
    b = ae.build(st, g, anchors={})
    for f, o in zip(st, b):
        j = bisect.bisect_left(tk, f['t'] - 0.03)
        if j >= len(tk) or abs(tk[j] - f['t']) > 0.03: continue
        a = truth[tk[j]]; ball = o['ball'] if o else None
        I2W = f['views'].get(g)
        if a is None or I2W is None: continue
        (u, d), = ae.project(I2W, [(a[0], a[1] + 6)])
        T[zone(u, d)] += 1
        if ball and math.hypot(ball[2]-a[0], ball[3]-a[1]) >= 18:
            W['chosen_' + zone(ball[0], ball[1])] += 1
            W['true_' + zone(u, d)] += 1; Hw[H.get(tk[j], '?')] += 1
print('true ball location (all labelled frames):', dict(T))
print('wrong outputs:', dict(W)); print('wrong outputs by height:', dict(Hw))
