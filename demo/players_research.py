"""Players on every frame, the thorough way: YOLO + VLM boxes, then a second look where players were lost.

1. build tracks from YOLO (every frame) and the VLM (Florence-2, every 3rd frame, vlm_detect.py);
2. for every frame where a track has no detection (inside it, or EXT frames past its ends) search again on an
   enlarged crop around the predicted spot; the window widens with the gap (local_search.py);
3. add what was found and build again (twice); the last step bridges short gaps (players_track.bridge).

  python players_research.py <yolo11m.pt>   -> clip_person_dets_plus.pkl, clip_players_every_frame.pkl
"""
import os, pickle, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import demo_minimap as dm, analyze_events as ae, draw_assist_clips as dac, players_track as ptk, local_search as ls
from ultralytics import YOLO

ball = dm.Ball(); d = ae.load(dm.DET); d = dict(d, frames=[f for f in d['frames'] if 920 < f['t'] < 945]); tr = dac.Track(d)
sa = lambda t: dac.state_at(tr, t); t0 = ball.ts[0]
here = os.path.dirname(os.path.abspath(__file__))
vlm = pickle.load(open(os.path.join(here, 'clip_vlm_dets.pkl'), 'rb'))
dets = [a.copy() for a in pickle.load(open(dm.YOLO_DETS, 'rb'))]
model = YOLO(sys.argv[1] if len(sys.argv) > 1 else 'yolo11m.pt')


def stats(per, tracks, tag):
    seen = [sum(p[6] for p in f) for f in per]; tot = [len(f) for f in per]
    print(tag, 'tracks', len(tracks), 'seen p10/50', np.percentile(seen, [10, 50]), 'total p10/50', np.percentile(tot, [10, 50]), flush=True)


per, tracks = ptk.build(dm.RAW, dets, t0, dm.FPS, sa, vlm=vlm); stats(per, tracks, 'pass0')
for it in range(2):
    tg = ls.targets(per, tracks, sa, t0, dm.FPS); print('targets', len(tg), flush=True)
    ex = ls.search(dm.RAW, tg, model, sa, t0, dm.FPS, log=lambda m: print(m, flush=True))
    print('found', sum(len(v) for v in ex.values()), flush=True)
    for k, v in ex.items():
        dets[k] = np.vstack([dets[k].reshape(-1, 6), v]) if len(dets[k]) else v
    per, tracks = ptk.build(dm.RAW, dets, t0, dm.FPS, sa, vlm=vlm); stats(per, tracks, f'pass{it + 1}')
pickle.dump(dets, open(os.path.join(here, 'clip_person_dets_plus.pkl'), 'wb'))
pickle.dump(per, open(dm.PLAYERS, 'wb'))
print('done')
