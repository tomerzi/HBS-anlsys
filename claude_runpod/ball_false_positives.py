import bisect, math, sys, collections
sys.path.insert(0, '.')
import analyze_events as ae
from ball_truth import load_truth
truth = load_truth(); tk = sorted(truth)
data = ae.load('results/full_match/detections_ballA.pkl.gz')
C = collections.Counter(); fpconf = []; tpconf = []; wrongdist = []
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
        if a is None:
            C['none_frames'] += 1; C['none_out_ball'] += bool(ball)
            C['none_raw_boxes'] += len(f['balls']); fpconf += [c for *_, c in f['balls']]; continue
        C['ball_frames'] += 1
        for x1, y1, x2, y2, c in f['balls']:
            near = math.hypot((x1+x2)/2-a[0], (y1+y2)/2-a[1]) < 18
            (tpconf if near else fpconf).append(c); C['tp_box' if near else 'fp_box'] += 1
        if ball and math.hypot(ball[2]-a[0], ball[3]-a[1]) >= 18:
            C['out_wrong'] += 1; wrongdist.append(math.hypot(ball[2]-a[0], ball[3]-a[1]))
        if not ball: C['out_none'] += 1
print(dict(C))
tot = C['tp_box'] + C['fp_box'] + C['none_raw_boxes']
print('raw boxes total', tot, 'false', C['fp_box'] + C['none_raw_boxes'], f"{100*(C['fp_box']+C['none_raw_boxes'])/tot:.0f}%")
import statistics as s
for thr in (0.1, 0.25, 0.5):
    print('conf>=', thr, 'true boxes kept', sum(c >= thr for c in tpconf), '/', len(tpconf), '| false kept', sum(c >= thr for c in fpconf), '/', len(fpconf))
print('wrong-output distance px: median', round(s.median(wrongdist)), 'over 100px:', sum(d > 100 for d in wrongdist), '/', len(wrongdist))
