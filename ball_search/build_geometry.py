#!/usr/bin/env python3
"""Camera geometry for every frame of the 65 stretches -> ball_search/data/geometry.npz (run once; needs cv2).

  python ball_search/build_geometry.py

For stretch <id>:  <id>_I2W = (n, 3, 3) image -> pitch metres (u across, d from the goal line) for the goal in view,
NaN where the frame has no calibration;  <id>_REF = (3, 3) pitch metres -> pixels of that goal's calibration frame.
REF @ I2W maps a frame pixel to the calibration frame, where the digital pan of the Veo camera is cancelled, so a
distance measured there is a distance in the scene (ball_review/track_px.py uses the same mapping).
"""
import bisect, json, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import analyze_events as ae

d = ae.load(os.path.join(ROOT, 'results', 'full_match', 'detections_ballA.pkl.gz')); fr = d['frames']; ts = [f['t'] for f in fr]
out = {}; miss = 0
for s in json.load(open(os.path.join(ROOT, 'ball_review', 'page', 'ball.json')))['stretches']:
    idx = []
    for t in s['t']:
        j = bisect.bisect_left(ts, t - 0.03); idx.append(j if j < len(ts) and abs(ts[j] - t) <= 0.03 else None)
    goal = ae.stretch_goal([fr[j] for j in idx if j is not None])
    A = np.full((len(idx), 3, 3), np.nan)
    for k, j in enumerate(idx):
        v = fr[j]['views'].get(goal) if j is not None and goal else None
        if v is None:
            miss += 1
        else:
            A[k] = v
    out[s['id'] + '_I2W'] = A.astype(np.float64); out[s['id'] + '_REF'] = np.asarray(d['meta']['H'][goal], dtype=np.float64) if goal else np.eye(3)
np.savez_compressed(os.path.join(ROOT, 'ball_search', 'data', 'geometry.npz'), **out)
print(len(out) // 2, 'stretches;', miss, 'frames without calibration')
