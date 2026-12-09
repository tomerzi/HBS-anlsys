#!/usr/bin/env python3
"""Open-vocabulary ball detection with YOLOE (Ultralytics, free, local: text prompt "soccer ball").

Used as a second detector on the frames the tracker finds hard (gaps, YOLO misses). Writes every box per
frame to a csv (frame,t,x,y,score) and resumes from it.

  python ballnet/yoloe_frames.py game.mp4 times.txt --out results/ballnet/yoloe/boxes.csv
"""
import argparse, csv, os, time

import cv2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('video'); ap.add_argument('times', help='text file, one video time (s) per line')
    ap.add_argument('--out', default='results/ballnet/yoloe/boxes.csv')
    ap.add_argument('--weights', default='/home/user/models_dl/yoloe-11l-seg.pt')
    ap.add_argument('--prompt', nargs='+', default=['soccer ball'])
    ap.add_argument('--imgsz', type=int, default=1920); ap.add_argument('--conf', type=float, default=0.05)
    a = ap.parse_args()
    from ultralytics import YOLOE
    m = YOLOE(a.weights)
    m.set_classes(a.prompt, m.get_text_pe(a.prompt))
    fps = 30000 / 1001
    times = sorted({float(x) for x in open(a.times) if x.strip()})
    done = set()
    if os.path.exists(a.out):
        done = {int(r['frame']) for r in csv.DictReader(open(a.out))}
    todo = [t for t in times if round(t * fps) not in done]
    print(f'{len(times)} frames, {len(todo)} to run', flush=True)
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    new = not os.path.exists(a.out)
    w = csv.writer(open(a.out, 'a', newline=''))
    if new:
        w.writerow(['frame', 't', 'x', 'y', 'score'])
    cap = cv2.VideoCapture(a.video); t0 = time.time()
    for n, t in enumerate(todo):
        fr = round(t * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, fr); ok, img = cap.read()
        if not ok:
            continue
        r = m.predict(img, imgsz=a.imgsz, conf=a.conf, verbose=False)[0]
        rows = [[fr, round(t, 3), round((b[0] + b[2]) / 2, 1), round((b[1] + b[3]) / 2, 1), round(c, 3)]
                for b, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist())]
        w.writerows(rows or [[fr, round(t, 3), '', '', 0.0]])      # an empty row = run, nothing found
        if n % 25 == 0:
            print(f'{n}/{len(todo)} {(time.time() - t0) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    main()
