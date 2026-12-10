#!/usr/bin/env python3
"""Search for the ball with YOLOE (open-vocabulary, prompt "soccer ball") in a crop around where the tracker
expects it, on the frames where the tracker has no detection (predicted / lost).

A crop at full resolution sees a small ball better than the whole frame shrunk, and is ~10x faster. Boxes are
written in full-frame pixels to the same csv as yoloe_frames.py (frame,t,x,y,score), so fuse_track.py --vlm
uses them as candidates under the same rules as YOLO boxes (search window, reach, out of play).

  # centres from a tracker run: predicted frames at the predicted point, lost frames at the last seen point
  python ballnet/yoloe_search.py game.mp4 --track results/ballnet/fused/track.csv --out results/ballnet/yoloe/search.csv
  # or explicit centres: csv t,x,y
  python ballnet/yoloe_search.py game.mp4 --centres centres.csv --out ...
"""
import argparse, csv, os, time

import cv2

FPS = 30000 / 1001


def centres_from_track(path, lost_max=3.0):
    """(t, x, y) for predicted frames (their point) and lost frames (the last point seen, up to lost_max s)."""
    out, last = [], None
    for r in csv.DictReader(open(path)):
        t = float(r['t'])
        if r['x'] and r['state'] in ('detected', 'label', 'held'):
            last = (t, float(r['x']), float(r['y']))
        elif r['state'] == 'predicted' and r['x']:
            out.append((t, float(r['x']), float(r['y'])))
        elif r['state'] == 'lost' and last and t - last[0] <= lost_max:
            out.append((t, last[1], last[2]))
        elif r['state'] == 'out':
            last = None
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('video')
    ap.add_argument('--track', help='fuse_track.py track.csv: search its predicted / lost frames')
    ap.add_argument('--centres', help='csv t,x,y')
    ap.add_argument('--out', default='results/ballnet/yoloe/search.csv')
    ap.add_argument('--weights', default='/home/user/models_dl/yoloe-11l-seg.pt')
    ap.add_argument('--prompt', nargs='+', default=['soccer ball'])
    ap.add_argument('--crop', type=int, default=640, help='crop side (px), also the inference size')
    ap.add_argument('--zoom', type=float, default=1.0, help='upscale: a crop of crop/zoom px is enlarged to crop')
    ap.add_argument('--conf', type=float, default=0.05)
    a = ap.parse_args()
    cs = centres_from_track(a.track) if a.track else \
        [(float(r['t']), float(r['x']), float(r['y'])) for r in csv.DictReader(open(a.centres))]
    done = set()
    if os.path.exists(a.out):
        done = {int(r['frame']) for r in csv.DictReader(open(a.out))}
    todo = sorted({round(t * FPS): (t, x, y) for t, x, y in cs if round(t * FPS) not in done}.values())
    print(f'{len(cs)} frames, {len(todo)} to run', flush=True)
    from ultralytics import YOLOE
    m = YOLOE(a.weights)
    m.set_classes(a.prompt, m.get_text_pe(a.prompt))
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    new = not os.path.exists(a.out)
    fh = open(a.out, 'a', newline=''); w = csv.writer(fh)
    if new:
        w.writerow(['frame', 't', 'x', 'y', 'score'])
    cap = cv2.VideoCapture(a.video); t0 = time.time(); pos = -10
    for n, (t, x, y) in enumerate(todo):
        fr = round(t * FPS)
        if not 0 < fr - pos <= 8:                    # short skips are cheaper to decode than to seek
            cap.set(cv2.CAP_PROP_POS_FRAMES, fr); pos = fr - 1
        while pos < fr:
            ok, img = cap.read(); pos += 1
        if not ok:
            continue
        H, W = img.shape[:2]; c = int(a.crop / a.zoom)
        x0 = int(min(max(x - c / 2, 0), W - c)); y0 = int(min(max(y - c / 2, 0), H - c))
        crop = img[y0:y0 + c, x0:x0 + c]
        if a.zoom != 1:
            crop = cv2.resize(crop, (a.crop, a.crop), interpolation=cv2.INTER_CUBIC)
        r = m.predict(crop, imgsz=a.crop, conf=a.conf, verbose=False)[0]
        z = a.zoom
        rows = [[fr, round(t, 3), round(x0 + (b[0] + b[2]) / 2 / z, 1), round(y0 + (b[1] + b[3]) / 2 / z, 1), round(s, 3)]
                for b, s in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist())]
        w.writerows(rows or [[fr, round(t, 3), '', '', 0.0]])      # an empty row = searched, nothing found
        if n % 100 == 0:
            fh.flush()
            print(f'{n}/{len(todo)} {(time.time() - t0) / 60:.1f} min', flush=True)
    fh.close()


if __name__ == '__main__':
    main()
