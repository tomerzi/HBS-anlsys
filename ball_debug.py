#!/usr/bin/env python3
"""Draw the ball tracker on a piece of the video, to check it by eye.

  python ball_debug.py detections.pkl.gz game.mp4 --start 296 --end 367 --out day.mp4
grey ring = every ball detection; green = the tracked game ball (detected); yellow = filled in (no detection);
red trail = last second of the tracked ball.  Frames that are not analysed (camera not on a goal) are skipped.
"""
import argparse, subprocess, os
import cv2
import analyze_events as ae


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('detections'); ap.add_argument('video')
    ap.add_argument('--start', type=float, required=True); ap.add_argument('--end', type=float, required=True)
    ap.add_argument('--out', default='ball_debug.mp4'); ap.add_argument('--tracker', default='viterbi', choices=['viterbi', 'greedy'])
    a = ap.parse_args()
    ae.TRACKER = a.tracker
    data = ae.load(a.detections)
    fr = [f for f in data['frames'] if a.start - 5 <= f['t'] <= a.end + 5]
    by_t = {}
    for st in ae.stretches(fr):
        g = ae.stretch_goal(st)
        if not g: continue
        for f, b in zip(st, ae.build(st, g)):
            by_t[round(f['t'], 3)] = (f, b['ball'] if b else None)
    cap = cv2.VideoCapture(a.video); fps = cap.get(5)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(a.start * fps))
    tmp = a.out + '.raw.mp4'
    out = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*'mp4v'), fps, (1280, 720))
    keys = sorted(by_t); trail = []; cur = None; n = det = fill = 0
    import bisect
    while cap.get(cv2.CAP_PROP_POS_FRAMES) < a.end * fps:
        ok, img = cap.read()
        if not ok: break
        t = cap.get(cv2.CAP_PROP_POS_FRAMES) / fps
        i = bisect.bisect_left(keys, t - 0.5 / fps)
        if i < len(keys) and abs(keys[i] - t) < 0.6 / fps:       # an analysed frame: update what is drawn
            f, ball = by_t[keys[i]]; cur = (f, ball); n += 1
            if ball:
                det += ball[4]; fill += not ball[4]
                trail.append((t, int(ball[2]), int(ball[3])))
        trail = [p for p in trail if t - p[0] <= 1.0]
        if cur and t - cur[0]['t'] < 0.3:
            f, ball = cur
            for b in f['balls']:
                cv2.circle(img, (int((b[0] + b[2]) / 2), int((b[1] + b[3]) / 2)), 14, (170, 170, 170), 2)
            for p, q in zip(trail, trail[1:]):
                cv2.line(img, p[1:], q[1:], (0, 0, 255), 3)
            if ball:
                cv2.circle(img, (int(ball[2]), int(ball[3])), 24, (0, 220, 0) if ball[4] else (0, 230, 255), 4)
        cv2.putText(img, f'{int(t // 60)}:{t % 60:04.1f}  grey=detection  green=tracked  yellow=filled in', (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3)
        out.write(cv2.resize(img, (1280, 720)))
    out.release()
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', tmp, '-c:v', 'libx264', '-crf', '26', '-pix_fmt', 'yuv420p', a.out])
    os.remove(tmp)
    print(f'{a.out}: {n} analysed frames, ball tracked in {(det + fill) / max(n, 1):.0%} '
          f'({det / max(n, 1):.0%} detected, {fill / max(n, 1):.0%} filled in)')


if __name__ == '__main__':
    main()
