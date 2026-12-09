#!/usr/bin/env python3
"""Detect the ball and the players in the holes of the match detections.

The match detections (detections_ballA_fixed / detections_players) only cover the times the camera looked at a
goal area, so midfield play has holes (128 holes, ~26 min without halftime) where the tracker has nothing to
search. For every analysed time (10 fps) in a hole this script runs:
  - the ball model (YOLO, model A) and a person model (YOLO, class person);
  - the camera motion from the images (ORB features + RANSAC homography between neighbouring frames; Veo's
    virtual camera is a pure rotation, so one homography maps every point), chained from the known views of
    the frames on both sides of the hole (first half from the left side, second half from the right side).
Output: a pkl.gz with frames in the same format ({t, goal, views, persons, balls}); resumable (holes already in
the output are skipped), holes nearest to --first are done first.

  python ballnet/fill_holes.py game.mp4 --balls detections_ballA_fixed.pkl.gz --players detections_players.pkl.gz \\
      --ball-model ball_A.pt --person-model yolo11m.pt --out holes.pkl.gz --first 1818 2820 3806
"""
import argparse, gzip, os, pickle, time

import cv2
import numpy as np


def holes(ts, skip, min_gap=0.5):
    out = []
    for a, b in zip(ts, ts[1:]):
        if b - a > min_gap and not any(a < e and b > s for s, e in skip):
            out.append((a, b))
    return out


def homography(g0, g1, orb):
    """H mapping pixels of g1 into g0 (both grey, same scale), or None."""
    k0, d0 = orb.detectAndCompute(g0, None)
    k1, d1 = orb.detectAndCompute(g1, None)
    if d0 is None or d1 is None or len(k0) < 20 or len(k1) < 20:
        return None
    m = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(d1, d0)
    if len(m) < 20:
        return None
    p1 = np.float32([k1[x.queryIdx].pt for x in m]); p0 = np.float32([k0[x.trainIdx].pt for x in m])
    H, inl = cv2.findHomography(p1, p0, cv2.RANSAC, 3.0)
    if H is None or inl.sum() < 15:
        return None
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('video')
    ap.add_argument('--balls', required=True); ap.add_argument('--players', required=True)
    ap.add_argument('--ball-model', required=True); ap.add_argument('--person-model', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--first', type=float, nargs='*', default=[], help='video seconds whose holes go first')
    ap.add_argument('--within', type=float, nargs=2, default=None, help='only holes inside [t0, t1]')
    ap.add_argument('--ball-imgsz', type=int, default=1536); ap.add_argument('--person-imgsz', type=int, default=1280)
    a = ap.parse_args()
    from ultralytics import YOLO
    data = pickle.load(gzip.open(a.balls))
    meta, fb = data['meta'], data['frames']
    fps, afps = meta['fps'], meta['analysis_fps']
    byt = {round(f['t'], 3): f for f in fb}
    ts = [f['t'] for f in fb]
    hs = holes(ts, meta.get('skip', []))
    if a.within:
        hs = [h for h in hs if a.within[0] <= h[0] and h[1] <= a.within[1]]
    key = lambda h: min([abs((h[0] + h[1]) / 2 - t) for t in a.first] or [h[0]])
    hs.sort(key=key)
    done = pickle.load(gzip.open(a.out)) if os.path.exists(a.out) else {'meta': {}, 'frames': [], 'holes': []}
    todo = [h for h in hs if [round(h[0], 3), round(h[1], 3)] not in done['holes']]
    print(f'{len(hs)} holes, {sum(b - a for a, b in hs) / 60:.1f} min; {len(todo)} to do', flush=True)
    bm, pm = YOLO(a.ball_model), YOLO(a.person_model)
    orb = cv2.ORB_create(3000)
    cap = cv2.VideoCapture(a.video)
    t_start = time.time()
    for n, (ha, hb) in enumerate(todo):
        fa, fz = byt[round(ha, 3)], byt[round(hb, 3)]
        times = [ha + i / afps for i in range(1, 10 ** 6) if ha + i / afps < hb - 0.5 / afps]
        greys, new = [], []
        for t in [ha] + times + [hb]:
            cap.set(cv2.CAP_PROP_POS_FRAMES, round(t * fps)); ok, img = cap.read()
            if not ok:
                greys.append(None); continue
            greys.append(cv2.cvtColor(cv2.resize(img, (960, 540)), cv2.COLOR_BGR2GRAY))
            if t in (ha, hb):
                continue
            r = bm.predict(img, imgsz=a.ball_imgsz, conf=0.1, verbose=False)[0]
            balls = [tuple(map(float, b)) + (float(c),) for b, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist())]
            r = pm.predict(img, imgsz=a.person_imgsz, conf=0.25, classes=[0], verbose=False)[0]
            persons = [tuple(map(float, b)) + (-1, float(c), 0.0, 0.0)
                       for b, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist())]
            new.append({'t': t, 'balls': balls, 'persons': persons, 'hole': True})
        # camera: pairwise homographies (full-res pixels), chained from the side nearest each frame
        S = np.diag([2.0, 2.0, 1.0]); Si = np.linalg.inv(S)
        pair = []                                       # pair[i]: maps frame i+1 pixels into frame i
        for i in range(len(greys) - 1):
            H = homography(greys[i], greys[i + 1], orb) if greys[i] is not None and greys[i + 1] is not None else None
            pair.append(S @ H @ Si if H is not None else np.eye(3))
        goals = [g for g in ('A', 'B') if g in fa['views'] and g in fz['views']] or list(fa['views'])
        m = len(new)
        for g in goals:
            fwd = [None] * (m + 2); fwd[0] = fa['views'].get(g)
            for i in range(1, m + 2):
                fwd[i] = fwd[i - 1] @ pair[i - 1] if fwd[i - 1] is not None else None
            bwd = [None] * (m + 2); bwd[-1] = fz['views'].get(g)
            for i in range(m, -1, -1):
                bwd[i] = bwd[i + 1] @ np.linalg.inv(pair[i]) if bwd[i + 1] is not None else None
            for j, f in enumerate(new):
                i = j + 1
                v = fwd[i] if (i <= (m + 1) / 2 or bwd[i] is None) else bwd[i]
                if v is not None:
                    f.setdefault('views', {})[g] = v / v[2, 2]
        for j, f in enumerate(new):
            f.setdefault('views', {})
            f['goal'] = fa.get('goal') if j < m / 2 else fz.get('goal')
            if f['goal'] not in f['views']:
                f['goal'] = next(iter(f['views']), None)
        done['frames'] += new; done['holes'].append([round(ha, 3), round(hb, 3)])
        done['meta'] = dict(meta, filled_by='fill_holes.py', ball_model=a.ball_model, person_model=a.person_model)
        tmp = a.out + '.tmp'
        pickle.dump(done, gzip.open(tmp, 'wb')); os.replace(tmp, a.out)
        el = time.time() - t_start
        print(f'hole {n + 1}/{len(todo)} {ha:.1f}-{hb:.1f}: {m} frames, '
              f'{sum(len(f["balls"]) for f in new)} ball boxes; {el / 60:.1f} min', flush=True)


if __name__ == '__main__':
    main()
