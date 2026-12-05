#!/usr/bin/env python3
"""The 2 "ball physics understanding videos": segments 1-2 of round 5, labelled by hand (position + ground/air).

  python claude_runpod/make_ball_physics_videos.py /path/game.mp4

For each segment writes into claude_runpod/ball_physics_videos/:
  <name>_raw.mp4        the stretch of the match, 30 fps, 1280 wide, no drawing
  <name>_labelled.mp4   the labelled frames (10 per second = real time) with the hand label drawn:
                        green = ball on the ground, orange = in the air, grey = unsure, thin trail of the last 1 s;
                        a red x marks where the old tracker put the ball when the labeller corrected it
  <name>_labels.csv     t (s), frame, x, y (1920x1080 px), height, tracker_ok
"""
import csv, os, subprocess, sys
import cv2
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'claude_runpod', 'ball_physics_videos')
NAMES = {1: 'physics1_long_ball_then_passes_0h07m27s', 2: 'physics2_attack_high_shot_0h15m25s'}
COL = dict(ground=(80, 200, 60), air=(0, 150, 255), unsure=(170, 170, 170))


def main():
    video = sys.argv[1]
    rows = [r for r in csv.DictReader(open(os.path.join(ROOT, 'results/ball_models/ball_seq_labels.csv')))
            if r['round'] == '5' and int(r['seq']) in NAMES]
    import json
    frames = {f['id']: f for f in json.load(open(os.path.join(ROOT, 'tools/ball_seq_r5/frames.json')))}
    cap = cv2.VideoCapture(video)
    for n, name in NAMES.items():
        R = sorted((r for r in rows if int(r['seq']) == n), key=lambda r: float(r['t']))
        t0, t1 = float(R[0]['t']), float(R[-1]['t']) + 0.1
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-ss', f'{t0:.3f}', '-i', video, '-t', f'{t1 - t0:.3f}',
                        '-vf', 'scale=1280:-2', '-c:v', 'libx264', '-crf', '26', '-preset', 'medium', '-an',
                        os.path.join(OUT, name + '_raw.mp4')], check=True)
        with open(os.path.join(OUT, name + '_labels.csv'), 'w', newline='') as fh:
            w = csv.writer(fh); w.writerow(['t', 'frame', 'x', 'y', 'height', 'tracker_ok'])
            for r in R:
                w.writerow([r['t'], r['frame'], r['x'], r['y'], r['height'], int(r['verdict'] == 'ok')])
        tmp = os.path.join(OUT, name + '_tmp.avi')
        vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*'MJPG'), 10, (1280, 720))
        trail = []
        for r in R:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(r['frame'])); ok, img = cap.read()
            if not ok:
                continue
            s = 1280 / 1920; img = cv2.resize(img, (1280, 720), interpolation=cv2.INTER_AREA)
            col = COL.get(r['height'], COL['unsure'])
            if r['x']:
                p = (int(float(r['x']) * s), int(float(r['y']) * s)); trail = (trail + [(p, col)])[-10:]
            for (a, c), (b, _) in zip(trail, trail[1:]):
                cv2.line(img, a, b, c, 2)
            if r['x']:
                cv2.circle(img, p, 14, col, 3)
            f = frames.get(r['id'])
            if r['verdict'] == 'point' and f and f.get('tracked'):
                q = (int(f['tracked'][0] * f['s'] * s), int(f['tracked'][1] * f['s'] * s))
                cv2.line(img, (q[0] - 9, q[1] - 9), (q[0] + 9, q[1] + 9), (0, 0, 255), 2); cv2.line(img, (q[0] - 9, q[1] + 9), (q[0] + 9, q[1] - 9), (0, 0, 255), 2)
            mm, ss = divmod(float(r['t']), 60); hh, mm = divmod(int(mm), 60)
            txt = f'{name}  {hh}:{mm:02d}:{ss:05.2f}  height={r["height"] or "-"}'
            cv2.rectangle(img, (0, 0), (1280, 34), (0, 0, 0), -1)
            cv2.putText(img, txt, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            vw.write(img)
        vw.release()
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', tmp, '-c:v', 'libx264', '-crf', '24',
                        '-pix_fmt', 'yuv420p', os.path.join(OUT, name + '_labelled.mp4')], check=True)
        os.remove(tmp)
        print(name, len(R), 'labels')


if __name__ == '__main__':
    main()
