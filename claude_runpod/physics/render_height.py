#!/usr/bin/env python3
"""Draw the fitted 3D ball on the video: the ball, the point on the grass right under it, the line between them
(its length is the height) and the height in metres.  If the line looks like a real vertical post standing on the
grass, the camera model and the physics agree with the picture.

  python claude_runpod/physics/render_height.py game.mp4 [--seqs 1,2]
"""
import argparse, csv, os, subprocess, sys
import cv2, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
import analyze_events as ae
import camera as cam

ap = argparse.ArgumentParser(); ap.add_argument('video'); ap.add_argument('--seqs', default='1,2')
a = ap.parse_args()
d = ae.load(os.path.join(ROOT, 'results/full_match/detections_ballA.pkl.gz'))
F = {round(f['t'], 3): f for f in d['frames']}
cap = cv2.VideoCapture(a.video); out = os.path.join(HERE, 'out')
for seq in a.seqs.split(','):
    rows = list(csv.DictReader(open(os.path.join(out, f'seg{seq}_fit.csv'))))
    tmp = os.path.join(out, f'seg{seq}_tmp.avi')
    vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*'MJPG'), 10, (1280, 720))
    for r in rows:
        f = F[round(float(r['t']), 3)]; H = f['views'][f['goal']]
        P = cam.camera(H, cam.focal(np.linalg.inv(H)))[0]
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(r['frame'])); ok, img = cap.read()
        if not ok:
            continue
        X = np.array([float(r['X']), float(r['Y']), float(r['Z'])])
        b = cam.project(P, X)[0]; g = cam.project(P, np.array([X[0], X[1], 0.0]))[0]
        s = 1280 / 1920; img = cv2.resize(img, (1280, 720), interpolation=cv2.INTER_AREA)
        b, g = (b * s).astype(int), (g * s).astype(int); q = (int(float(r['x']) * s), int(float(r['y']) * s))
        col = (0, 150, 255) if r['model'] == 'flight' else (80, 200, 60)
        cv2.line(img, tuple(g), tuple(b), (255, 255, 255), 2); cv2.ellipse(img, tuple(g), (10, 4), 0, 0, 360, (0, 0, 0), 2)
        cv2.circle(img, q, 13, (255, 255, 0), 1); cv2.circle(img, tuple(b), 7, col, -1)
        cv2.rectangle(img, (0, 0), (1280, 34), (0, 0, 0), -1)
        cv2.putText(img, f'seg {seq}  t={float(r["t"]):.1f}s  piece {r["piece"]} {r["model"]}  height {float(r["Z"]) - 0.11:.1f} m'
                    f'  your label: {r["label"] or "-"}', (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        vw.write(img)
    vw.release()
    dst = os.path.join(out, f'seg{seq}_height_overlay.mp4')
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', tmp, '-c:v', 'libx264', '-crf', '25', '-pix_fmt', 'yuv420p', dst], check=True)
    os.remove(tmp); print(dst, os.path.getsize(dst) // 1024, 'KB')
