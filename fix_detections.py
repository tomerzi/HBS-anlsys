#!/usr/bin/env python3
"""Re-detect the players in frames where ByteTrack dropped most of them.

  python fix_detections.py game.mp4 results/full_match/detections_ballA.pkl.gz \
      --out results/full_match/detections_ballA_fixed.pkl.gz

detect_match.py keeps only the boxes ByteTrack returns.  After a fast camera pan the tracker loses its tracks and
holds new ones back, so for a few seconds most players vanish (t 5019-5026: 20 people -> 3).  Here every played frame
whose person count is below --ratio x the median of +-10 s is re-detected with a plain YOLO predict (no tracker),
padded by --pad s (with --all-green: every frame with the green keeper's goal in view).  New boxes keep the id of the tracked box they overlap in the same frame, else of the nearest box
in the previous frame (<= --link px), else get a fresh negative id.  Shirt colours as in detect_match.  Balls and
goal views are left as they are.  Progress is saved every 200 frames to <out>.part and picked up on restart.
"""
import argparse, bisect, gzip, os, pickle, statistics, sys, time
import cv2, numpy as np
from scipy.optimize import linear_sum_assignment
from detect_match import shirt_fracs
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ballnet'))
from periods import in_play


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    return i / max(1e-6, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def centre(b):
    return np.array([(b[0] + b[2]) / 2, b[3]])


def match(new, old, cost, limit):
    """Hungarian match of new boxes to old ones; returns {new index: old index} with cost < limit."""
    if not new or not old:
        return {}
    C = np.array([[cost(n, o) for o in old] for n in new])
    r, c = linear_sum_assignment(C)
    return {i: j for i, j in zip(r, c) if C[i, j] < limit}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('video'); ap.add_argument('detections'); ap.add_argument('--out', required=True)
    ap.add_argument('--model', default='yolo11m.pt'); ap.add_argument('--imgsz', type=int, default=1920)
    ap.add_argument('--conf', type=float, default=0.15); ap.add_argument('--ratio', type=float, default=0.6)
    ap.add_argument('--window', type=float, default=10.0); ap.add_argument('--pad', type=float, default=1.0)
    ap.add_argument('--link', type=float, default=60.0)
    ap.add_argument('--all-green', action='store_true', help="also every played frame with the green keeper's goal in "
                    'view (B before 3300 s, A after): catches players the tracker dropped while half hidden')
    a = ap.parse_args()
    data = pickle.load(gzip.open(a.detections, 'rb')); frames = data['frames']
    ts = [f['t'] for f in frames]; n = [len(f['persons']) for f in frames]

    # frames to redo: low count vs the local median, padded
    w = round(a.window / 0.1); bad = set()
    for i, f in enumerate(frames):
        if in_play(f['t']) and n[i] < a.ratio * statistics.median(n[max(0, i - w):i + w + 1]):
            j0 = bisect.bisect_left(ts, f['t'] - a.pad); j1 = bisect.bisect_right(ts, f['t'] + a.pad)
            bad.update(k for k in range(j0, j1) if in_play(ts[k]))
    if a.all_green:
        bad.update(i for i, f in enumerate(frames) if in_play(f['t']) and f['goal'] == ('B' if f['t'] < 3300 else 'A'))
    todo = sorted(bad)
    print(f'{len(todo)} of {len(frames)} frames to re-detect', flush=True)

    part = a.out + '.part'
    done = pickle.load(open(part, 'rb')) if os.path.exists(part) else {}
    print(f'{len(done)} already done', flush=True)
    from ultralytics import YOLO
    model = YOLO(a.model); cap = cv2.VideoCapture(a.video); fps = data['meta']['fps']
    t0 = time.time(); next_id = -2   # -1 = "no track id" in detect_match
    for c, i in enumerate(todo):
        if i in done:
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(frames[i]['t'] * fps))); ok, img = cap.read()
        if not ok:
            continue
        r = model.predict(img, classes=[0], imgsz=a.imgsz, conf=a.conf, iou=0.5, verbose=False)[0]
        done[i] = [(tuple(map(float, b)), float(cf), *shirt_fracs(img, b))
                   for b, cf in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy())]
        if len(done) % 200 == 0:
            pickle.dump(done, open(part + '.tmp', 'wb')); os.replace(part + '.tmp', part)
            el = time.time() - t0; left = sum(1 for k in todo if k not in done)
            print(f'  {len(done)}/{len(todo)}  {el / 60:.0f} min, ~{left * el / max(1, c + 1) / 60:.0f} min left', flush=True)
    pickle.dump(done, open(part, 'wb'))

    # link ids, in time order so ids carry through a run of re-detected frames
    added = 0
    for i in todo:
        if i not in done:
            continue
        old = frames[i]['persons']; new = done[i]
        same = match([b for b, *_ in new], [p[:4] for p in old], lambda x, y: 1 - iou(x, y), 0.5)
        prev = frames[i - 1]['persons'] if i else []
        rest = [k for k in range(len(new)) if k not in same]
        used = {old[j][4] for j in same.values()}
        cand = [p for p in prev if p[4] not in used]
        near = match([new[k][0] for k in rest], [p[:4] for p in cand],
                     lambda x, y: float(np.linalg.norm(centre(x) - centre(y))), a.link)
        persons = []
        for k, (b, cf, rf, gf) in enumerate(new):
            if k in same:
                tid = old[same[k]][4]
            elif k in rest and rest.index(k) in near:
                tid = cand[near[rest.index(k)]][4]
            else:
                tid = next_id; next_id -= 1
            persons.append((np.float32(b[0]), np.float32(b[1]), np.float32(b[2]), np.float32(b[3]), int(tid), cf, rf, gf))
        added += len(persons) - len(old)
        frames[i] = dict(frames[i], persons=persons)
    data['meta'] = dict(data['meta'], redetected=len(done), redetect_model=a.model)
    with gzip.open(a.out, 'wb') as fh:
        pickle.dump(data, fh)
    print(f'{len(done)} frames re-detected, {added:+d} people -> {a.out}')


if __name__ == '__main__':
    main()
