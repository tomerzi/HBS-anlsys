#!/usr/bin/env python3
"""Frames where the ball model was probably wrong, ready to be corrected and added to the ball training set.

The offline tracker (ball_track.py, via analyze_events.build) sees the whole stretch, so where it puts the ball is
a better guess than any single detection.  Comparing the model's raw detections with the tracked ball:
  missed      the tracker has the ball (filled in from the frames around) but the model found nothing within
              --near px of it: the model did not see the ball
  low_conf    the model found the ball, but with confidence < --low
  false_pos   the model is confident (>= --fp-conf) about a 'ball' further than --far px from the tracked ball
              (or there is no tracked ball): a head / shoe / line (or the tracker is wrong).  Real spare balls
              (off the pitch, or standing still for +-2 s) are not counted, and stay labelled as balls.
  no_ball     no tracked ball and no detection at all during live play
Each frame is a guess: look at it.  Frames of one kind closer than --gap s are thinned out (neighbours are
near-copies).

Input: a detections file + the video + time windows (a moments CSV with clip_start/clip_end, or --all for every
analysed stretch).  Output (--out):
  images/<kind>_<time>.jpg   the full frame, for labelling
  labels/<kind>_<time>.txt   YOLO label pre-filled with the best guess (the tracked ball, else nothing) - fix by hand
  review/<kind>_<time>.jpg   crop around the problem: yellow = raw detections (conf), white circle = tracked ball
  hard_frames.csv            time, kind, details
  sheet_<kind>.jpg           all review crops of one kind on one page
"""
import argparse, bisect, collections, csv, math, os, subprocess
import cv2, numpy as np
import analyze_events as ae

W, H = 1920, 1080
FONT = cv2.FONT_HERSHEY_SIMPLEX
PITCH = (-36.0, 34.8, -0.8, 60.0)     # as analyze_events.build


def to_s(t):
    h, m, s = t.split(':')
    return int(h) * 3600 + int(m) * 60 + float(s)


def fmt(t):
    return f"{int(t // 3600)}-{int(t // 60 % 60):02d}-{t % 60:04.1f}"


def read_frame(video, t):
    r = subprocess.run(['ffmpeg', '-loglevel', 'error', '-ss', f'{t:.3f}', '-i', video, '-frames:v', '1', '-f', 'rawvideo',
                        '-pix_fmt', 'bgr24', '-'], capture_output=True)
    return np.frombuffer(r.stdout, np.uint8).reshape(H, W, 3).copy() if len(r.stdout) == W * H * 3 else None


def find(data, windows, near=30, far=80, low=0.25, fp_conf=0.3):
    """Per analysed frame inside the windows: list of (t, kind, info dict)."""
    out = []
    frames = [f for f in data['frames'] if f['t'] < ae.MATCH_END]
    for st in ae.stretches(frames):
        g = ae.stretch_goal(st)
        if g is None or not any(w0 <= st[-1]['t'] and st[0]['t'] <= w1 for w0, w1 in windows):
            continue
        fr = ae.build(st, g)
        ts = [f['t'] for f in st]
        world = []                    # per frame: (u, d) of each raw detection, None without calibration
        for f in st:
            I2W = f['views'].get(g)
            world.append(ae.project(I2W, [((x[0] + x[2]) / 2, x[3]) for x in f['balls']]) if I2W is not None and f['balls'] else [None] * len(f['balls']))

        def real_other_ball(k, j):
            """Off the pitch (spare ball on the track) or at the same spot for +-2 s (spare ball / cone / spot):
            the model is not wrong to see a ball there - not a false positive."""
            w = world[k][j]
            if w is None:
                return False
            u, d = w
            if not (PITCH[0] <= u <= PITCH[1] and PITCH[2] <= d <= PITCH[3]):
                return True
            j0 = bisect.bisect_left(ts, ts[k] - 2.0); j1 = bisect.bisect_right(ts, ts[k] + 2.0)
            hit = sum(1 for i in range(j0, j1) if any(o is not None and abs(o[0] - u) <= 1.0 and abs(o[1] - d) <= 1.0 for o in world[i]))
            return j1 - j0 >= 10 and hit >= 0.4 * (j1 - j0)
        sizes = [b[2] - b[0] for f in st for b in f['balls'] if b[4] >= 0.4]
        bsize = float(np.median(sizes)) if sizes else 14.0
        for k, (f, b) in enumerate(zip(st, fr)):
            t = f['t']
            if b is None or not any(w0 <= t <= w1 for w0, w1 in windows):
                continue
            other = [real_other_ball(k, j) for j in range(len(f['balls']))]
            raw = [(((x[0] + x[2]) / 2, (x[1] + x[3]) / 2), x[4], x) for x, o in zip(f['balls'], other) if not o]
            spare = [x for x, o in zip(f['balls'], other) if o and x[4] >= 0.5]
            ball = b['ball']
            info = dict(t=t, goal=g, raw=raw, ball=ball, bsize=bsize, spare=spare)
            if ball:
                px, py = ball[2], ball[3]
                dist = [(math.hypot(c[0] - px, c[1] - py), conf) for c, conf, _ in raw]
                close = [x for x in dist if x[0] <= near]
                if not ball[4] and not close:
                    out.append((t, 'missed', info))
                elif close and max(c for _, c in close) < low:
                    out.append((t, 'low_conf', dict(info, conf=max(c for _, c in close))))
                fps = [r for r, (d, c) in zip(raw, dist) if d > far and c >= fp_conf]
            else:
                fps = [r for r in raw if r[1] >= fp_conf]
            if fps:
                worst = max(fps, key=lambda r: r[1])
                out.append((t, 'false_pos', dict(info, conf=worst[1], at=worst[0])))
            if not ball and not fps and not raw:
                out.append((t, 'no_ball', info))
    return out


def thin(items, gap):
    last = {}; keep = []
    for t, kind, info in sorted(items, key=lambda x: x[0]):
        if t - last.get(kind, -1e9) >= gap:
            keep.append((t, kind, info)); last[kind] = t
    return keep


def review_crop(img, info, kind, size=420):
    ball = info['ball']
    if 'at' in info:
        cx, cy = info['at']
    elif ball:
        cx, cy = ball[2], ball[3]
    elif info['raw']:
        (cx, cy), _, _ = max(info['raw'], key=lambda r: r[1])
    else:
        cx, cy = W / 2, H / 2
    vis = img.copy()
    for (x, y), conf, box in info['raw']:
        cv2.rectangle(vis, (int(box[0]) - 3, int(box[1]) - 3), (int(box[2]) + 3, int(box[3]) + 3), (0, 255, 255), 2)
        cv2.putText(vis, f'{conf:.2f}', (int(box[2]) + 4, int(box[1])), FONT, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
    if ball:
        cv2.circle(vis, (int(ball[2]), int(ball[3])), 16, (255, 255, 255), 2, cv2.LINE_AA)
    x0 = int(min(max(cx - size / 2, 0), W - size)); y0 = int(min(max(cy - size / 2, 0), H - size))
    crop = cv2.resize(vis[y0:y0 + size, x0:x0 + size], (size, size))
    cv2.rectangle(crop, (0, 0), (size, 30), (0, 0, 0), -1)
    lab = f"{kind}  {fmt(info['t']).replace('-', ':')}" + (f"  conf {info['conf']:.2f}" if 'conf' in info else '')
    cv2.putText(crop, lab, (6, 21), FONT, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return crop


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('detections'); ap.add_argument('video')
    ap.add_argument('--moments', help='CSV with clip_start/clip_end (h:mm:ss.ss): only these windows')
    ap.add_argument('--all', action='store_true', help='every analysed stretch')
    ap.add_argument('--out', default='ball_hard_frames')
    ap.add_argument('--gap', type=float, default=0.5, help='s between two frames of the same kind')
    ap.add_argument('--near', type=float, default=30); ap.add_argument('--far', type=float, default=80)
    ap.add_argument('--low', type=float, default=0.25); ap.add_argument('--fp-conf', type=float, default=0.3)
    a = ap.parse_args()
    data = ae.load(a.detections)
    if a.moments:
        windows = [(to_s(r['clip_start']), to_s(r['clip_end'])) for r in csv.DictReader(open(a.moments, encoding='utf-8'))]
    elif a.all:
        windows = [(0, 1e9)]
    else:
        raise SystemExit('give --moments or --all')
    items = thin(find(data, windows, a.near, a.far, a.low, a.fp_conf), a.gap)
    print('frames:', dict(collections.Counter(k for _, k, _ in items)))
    for d in ('images', 'labels', 'review'):
        os.makedirs(os.path.join(a.out, d), exist_ok=True)
    rows, crops = [], collections.defaultdict(list)
    for t, kind, info in items:
        img = read_frame(a.video, t)
        if img is None:
            continue
        name = f'{kind}_{fmt(t)}'
        cv2.imwrite(os.path.join(a.out, 'images', name + '.jpg'), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        with open(os.path.join(a.out, 'labels', name + '.txt'), 'w') as f:
            if info['ball']:          # pre-label = the tracked ball (to be checked / fixed by hand)
                s = info['bsize']
                f.write(f"0 {info['ball'][2] / W:.6f} {info['ball'][3] / H:.6f} {s / W:.6f} {s / H:.6f}\n")
            for x in info['spare']:   # real (spare) balls the model found off the pitch / standing still: keep as ball
                f.write(f"0 {(x[0] + x[2]) / 2 / W:.6f} {(x[1] + x[3]) / 2 / H:.6f} {(x[2] - x[0]) / W:.6f} {(x[3] - x[1]) / H:.6f}\n")
        crop = review_crop(img, info, kind)
        cv2.imwrite(os.path.join(a.out, 'review', name + '.jpg'), crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
        crops[kind].append(crop)
        rows.append(dict(time=fmt(t).replace('-', ':'), t=round(t, 2), kind=kind, goal=info['goal'],
                         conf=round(info.get('conf', 0), 3) if 'conf' in info else '',
                         tracked_ball_px='' if not info['ball'] else f"{info['ball'][2]:.0f},{info['ball'][3]:.0f}",
                         raw_detections=len(info['raw']), image=f'images/{name}.jpg'))
    with open(os.path.join(a.out, 'hard_frames.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for kind, cs in crops.items():
        cols = 6
        cs = cs + [np.zeros_like(cs[0])] * (-len(cs) % cols)
        sheet = np.vstack([np.hstack(cs[i:i + cols]) for i in range(0, len(cs), cols)])
        cv2.imwrite(os.path.join(a.out, f'sheet_{kind}.jpg'), cv2.resize(sheet, None, fx=0.5, fy=0.5), [cv2.IMWRITE_JPEG_QUALITY, 85])
    with open(os.path.join(a.out, 'data.yaml'), 'w') as f:
        f.write('path: .\ntrain: images\nval: images\nnames:\n  0: ball\n')
    print(len(rows), 'frames ->', a.out)


if __name__ == '__main__':
    main()
