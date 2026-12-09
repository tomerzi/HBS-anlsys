#!/usr/bin/env python3
"""Draw a fuse_track.py track on the video: yellow ring = tracker (dashed grey when only predicted), green dot =
hand label, state in the top bar.  Output 1280x720 H.264 for phones.

  python ballnet/draw_track.py game.mp4 results/ballnet/fused/track.csv --start 2105 --end 2118 --out clip.mp4
"""
import argparse, bisect, csv, os, subprocess, sys, tempfile
import cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from labels import load_labels

COL = {'label': (0, 255, 0), 'detected': (0, 255, 255), 'predicted': (170, 170, 170), 'lost': (80, 80, 255), 'out': (255, 120, 0), 'held': (255, 0, 255)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('video'); ap.add_argument('track'); ap.add_argument('--start', type=float, required=True)
    ap.add_argument('--end', type=float, required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--title', default='')
    a = ap.parse_args()
    tr = [r for r in csv.DictReader(open(a.track))]; ts = [float(r['t']) for r in tr]
    labs = {r['frame']: r for r in load_labels() if r['kind'] == 'ball'}
    cap = cv2.VideoCapture(a.video); fps = cap.get(cv2.CAP_PROP_FPS)
    f0, f1 = int(a.start * fps), int(a.end * fps); cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    tmp = tempfile.mktemp(suffix='.avi'); k = 1920 / 1280
    vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*'MJPG'), fps, (1280, 720))
    for f in range(f0, f1):
        ok, img = cap.read()
        if not ok:
            break
        t = f / fps; img = cv2.resize(img, (1280, 720), interpolation=cv2.INTER_AREA)
        j = min(bisect.bisect_left(ts, t), len(ts) - 1)
        if j and abs(ts[j - 1] - t) < abs(ts[j] - t):
            j -= 1
        r = tr[j] if abs(ts[j] - t) < 0.07 else None
        st = r['state'] if r else ''
        if r and r['x']:
            c = (int(float(r['x']) / k), int(float(r['y']) / k))
            cv2.circle(img, c, 14, COL.get(st, (255, 255, 255)), 2 if st != 'predicted' else 1)
        if f in labs:
            cv2.circle(img, (int(labs[f]['x'] / k), int(labs[f]['y'] / k)), 4, (0, 255, 0), -1)
        cv2.rectangle(img, (0, 0), (1280, 32), (0, 0, 0), -1)
        cs = int(round(t * 100)); m, s = divmod(cs, 6000)
        cv2.putText(img, f'{a.title}  {m // 60}:{m % 60:02d}:{s / 100:05.2f}  {st}', (10, 23), 0, 0.7, COL.get(st, (255, 255, 255)), 2)
        vw.write(img)
    vw.release()
    subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-i', tmp, '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '26',
                    '-movflags', '+faststart', a.out], check=True)
    os.remove(tmp)
    print(a.out)


if __name__ == '__main__':
    main()
