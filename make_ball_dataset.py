#!/usr/bin/env python3
"""Frames for labelling the ball (Roboflow), split so training and testing never share a moment.

Split unit = a whole goal-view stretch from results/goal_views_full_match.csv (never single frames: neighbouring
frames are near-copies, so a random frame split would leak the test set into training).  Stretches are split per
goal and half (~70% train / 15% valid / 15% test by duration) so day/evening and near/far play are in every part.

Every image name starts with its split (train_/valid_/test_), so the split survives any export.
Each image comes with a YOLO label file pre-filled with the current model's guesses (conf >= --prelabel-conf),
to be corrected by hand: delete wrong boxes, fix / add the real ball, leave the image empty if no ball is visible.

Output: <out>/images/*.jpg, <out>/labels/*.txt, <out>/data.yaml, <out>/split.csv
"""
import argparse, csv, os, random, subprocess
import cv2, numpy as np

SPLITS = (('test', 0.15), ('valid', 0.15), ('train', 0.70))


def split_segments(rows, half_split, seed):
    rng = random.Random(seed); out = {}
    groups = {}
    for r in rows:
        if 'halftime' in r.get('note', ''):
            continue
        groups.setdefault((r['goal'], float(r['start_s']) >= half_split), []).append(r)
    for key, segs in sorted(groups.items()):
        segs = sorted(segs, key=lambda r: float(r['start_s'])); rng.shuffle(segs)
        total = sum(float(r['seconds']) for r in segs); acc = 0.0
        for r in segs:
            acc += float(r['seconds'])
            # cumulative share decides the split: the first 15% of (shuffled) duration -> test, next 15% -> valid
            out[r['n']] = 'test' if acc - float(r['seconds']) < 0.15 * total else ('valid' if acc - float(r['seconds']) < 0.30 * total else 'train')
    return out


def grab(cap, video, t, fps):
    """Frame at t seconds. OpenCV cannot decode AV1 (YouTube often serves it), so fall back to ffmpeg."""
    if cap is not None and cap.isOpened():
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps)); ok, img = cap.read()
        if ok and img is not None:
            return img
    r = subprocess.run(['ffmpeg', '-loglevel', 'error', '-ss', f'{t:.2f}', '-i', video, '-frames:v', '1',
                        '-f', 'image2pipe', '-vcodec', 'png', '-'], capture_output=True)
    if r.returncode or not r.stdout:
        return None
    return cv2.imdecode(np.frombuffer(r.stdout, np.uint8), cv2.IMREAD_COLOR)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('video'); ap.add_argument('--out', default='ball_dataset')
    ap.add_argument('--segments', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results', 'goal_views_full_match.csv'))
    ap.add_argument('--n', type=int, default=300, help='number of frames')
    ap.add_argument('--min-gap', type=float, default=2.0, help='s between frames of one stretch')
    ap.add_argument('--half-split', type=float, default=3300)
    ap.add_argument('--model', default='yolo11m.pt'); ap.add_argument('--prelabel-conf', type=float, default=0.25)
    ap.add_argument('--seed', type=int, default=7)
    a = ap.parse_args()

    rows = list(csv.DictReader(open(a.segments)))
    part = split_segments(rows, a.half_split, a.seed)
    segs = [r for r in rows if r['n'] in part]
    total = sum(float(r['seconds']) for r in segs)
    rng = random.Random(a.seed); picks = []
    for r in segs:                      # frames in proportion to stretch length, at least min-gap apart
        s, e = float(r['start_s']), float(r['end_s'])
        k = max(1, round(a.n * (e - s) / total))
        slots = np.arange(s + 0.5, e - 0.5, a.min_gap)
        for t in sorted(rng.sample(list(slots), min(k, len(slots)))) if len(slots) else []:
            picks.append((round(float(t), 1), part[r['n']], r['n'], r['goal']))

    from ultralytics import YOLO
    model = YOLO(a.model)
    for d in ('images', 'labels'):
        os.makedirs(os.path.join(a.out, d), exist_ok=True)
    os.environ['OPENCV_LOG_LEVEL'] = 'ERROR'
    cap = cv2.VideoCapture(a.video); fps = cap.get(cv2.CAP_PROP_FPS) or 30
    if not cap.isOpened() or cap.read()[0] is False:
        print('OpenCV cannot decode this video (AV1?) - using ffmpeg for frames', flush=True); cap = None
    man = []
    for i, (t, sp, seg, goal) in enumerate(sorted(picks)):
        img = grab(cap, a.video, t, fps)
        if img is None:
            print(f"could not read frame at {t:.1f}s", flush=True)
            continue
        h, w = img.shape[:2]
        name = f"{sp}_{int(t * 10):06d}"            # e.g. train_012345 = match time 1234.5 s
        boxes = []
        r = model.predict(img, classes=[32], imgsz=1920, conf=a.prelabel_conf, verbose=False)[0]
        boxes += [b for b in r.boxes.xyxy.cpu().numpy()]
        x0, y0 = w // 4, max(0, min(h // 2, int(h * 0.55) - h // 4))
        rc = model.predict(img[y0:y0 + h // 2, x0:x0 + w // 2], classes=[32], imgsz=1920, conf=a.prelabel_conf, verbose=False)[0]
        for b in rc.boxes.xyxy.cpu().numpy():
            b = b + np.array([x0, y0, x0, y0])
            if not any(abs((o[0] + o[2] - b[0] - b[2]) / 2) < 10 and abs((o[1] + o[3] - b[1] - b[3]) / 2) < 10 for o in boxes):
                boxes.append(b)
        cv2.imwrite(os.path.join(a.out, 'images', name + '.jpg'), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        with open(os.path.join(a.out, 'labels', name + '.txt'), 'w') as f:
            for x1, y1, x2, y2 in boxes:
                f.write(f"0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}\n")
        man.append([name, sp, seg, goal, t, len(boxes)])
        if i % 50 == 0:
            print(f"{i}/{len(picks)}", flush=True)
    with open(os.path.join(a.out, 'split.csv'), 'w', newline='') as f:
        wr = csv.writer(f); wr.writerow(['image', 'split', 'segment', 'goal', 'time_s', 'prelabels']); wr.writerows(man)
    with open(os.path.join(a.out, 'data.yaml'), 'w') as f:
        f.write("names:\n  0: ball\n")
    from collections import Counter
    print('frames per split:', dict(Counter(m[1] for m in man)), ' segments per split:',
          dict(Counter(part.values())), flush=True)


if __name__ == '__main__':
    main()
