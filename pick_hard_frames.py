#!/usr/bin/env python3
"""Frames where the ball detection is probably wrong, for a second round of labelling (active learning).

  python pick_hard_frames.py game.mp4 results/full_match/detections_ballA.pkl.gz --out ball_hard_frames

Only time that matters for the analysis is searched: goal views with a player in an assist zone (stage 2), and
inside that the clips of the interesting actions first.  A frame is 'hard' when the tracked ball (ball_track.py)
and the model disagree:
  jump    the tracked ball moves faster than a ball can between two frames -> it switched to another object
  missed  the tracker filled the ball in: the model did not see it here
  extra   a confident detection far from the tracked ball that is not a static spare ball / cone
  lost    inside an action clip, neither a tracked ball nor any detection
Picks are at least --min-gap s apart and spread over the match.  Every image comes with the model's own boxes
(conf >= --prelabel-conf) as a YOLO label, to be corrected by hand in Roboflow: delete wrong boxes, fix/add the
ball, leave the image empty if no ball is visible.

Image name = <split>_<match time x10>_<reason>.jpg (e.g. train_024515_jump.jpg); the split comes from the goal-view
stretch, exactly as in make_ball_dataset.py, so the new frames never mix training and test moments.
Writes <out>/images, <out>/labels, <out>/data.yaml, <out>/hard_frames.csv (image, time, reason, details)
and <out>/preview/ (the same frames with the model's boxes and the tracked ball drawn, to see what went wrong).
"""
import argparse, bisect, csv, math, os, random
import cv2
import analyze_events as ae
from make_ball_dataset import split_segments
from assist_zone_events import fmt_t

QUOTA = {'jump': 0.35, 'missed': 0.25, 'extra': 0.25, 'lost': 0.15}
JUMP_MPS = 45.0          # = ball_track.MAX_SPEED
EXTRA_M, EXTRA_CONF = 4.0, 0.35


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('video'); ap.add_argument('detections')
    ap.add_argument('--out', default='ball_hard_frames'); ap.add_argument('--n', type=int, default=150)
    ap.add_argument('--min-gap', type=float, default=3.0); ap.add_argument('--prelabel-conf', type=float, default=0.25)
    ap.add_argument('--actions', default='results/review/assist_zone_actions_index.csv')
    ap.add_argument('--segments', default='results/goal_views_full_match.csv'); ap.add_argument('--seed', type=int, default=7)
    a = ap.parse_args()
    data = ae.load(a.detections)
    data['frames'] = [f for f in data['frames'] if f['t'] < ae.MATCH_END]; frames = data['frames']
    s2, *_ = ae.analyze(data, 3300)
    zone_iv = [(r['start'], r['end']) for r in s2]
    tsec = lambda s: sum(float(x) * m for x, m in zip(s.split(':'), (3600, 60, 1)))
    acts = [(tsec(r['start']) - 3, tsec(r['end']) + 2, int(r['n']), r['action']) for r in csv.DictReader(open(a.actions))]
    in_iv = lambda t, iv: next((x for x in iv if x[0] <= t <= x[1]), None)

    cand = {k: [] for k in QUOTA}                 # (priority, t, details)
    for st in ae.stretches(frames):
        g = ae.stretch_goal(st)
        if not g:
            continue
        built = ae.build(st, g)
        for k, (f, b) in enumerate(zip(st, built)):
            t = f['t']
            if not b or not in_iv(t, zone_iv):
                continue
            act = in_iv(t, acts)
            pri = 2.0 if act else 1.0
            info = f"action #{act[2]} {act[3]}" if act else 'assist zone'
            ball = b['ball']
            if ball and k and built[k - 1] and built[k - 1]['ball']:
                pb = built[k - 1]['ball']; dt = t - st[k - 1]['t']
                if 0 < dt <= 0.25:
                    v = math.hypot(ball[0] - pb[0], ball[1] - pb[1]) / dt
                    if v > JUMP_MPS:
                        cand['jump'].append((pri, t, f'{info}; tracked ball jumps {v:.0f} m/s'))
            if ball and not ball[4]:
                cand['missed'].append((pri, t, f'{info}; ball filled in by the tracker'))
            I2W = f['views'].get(g)
            if ball and I2W is not None:
                far = [bb for bb in f['balls'] if bb[4] >= EXTRA_CONF]
                if far:
                    w = ae.project(I2W, [((bb[0] + bb[2]) / 2, bb[3]) for bb in far])
                    for bb, (u, d) in zip(far, w):
                        if math.hypot(u - ball[0], d - ball[1]) > EXTRA_M and not static(st, k, g, u, d):
                            cand['extra'].append((pri, t, f'{info}; detection conf {bb[4]:.2f} {math.hypot(u - ball[0], d - ball[1]):.0f} m from the tracked ball'))
                            break
            if act and not ball and not f['balls']:
                cand['lost'].append((pri, t, f'{info}; no ball tracked or detected'))

    rng = random.Random(a.seed); picked = []
    taken = lambda t: any(abs(t - p[1]) < a.min_gap for p in picked)
    for kind, share in QUOTA.items():
        want = round(a.n * share); c = cand[kind]; rng.shuffle(c); c.sort(key=lambda x: -x[0])
        n0 = len(picked)
        for pri, t, det in c:
            if len(picked) - n0 >= want:
                break
            if not taken(t):
                picked.append((kind, t, det))
    print({k: len(v) for k, v in cand.items()}, '->', {k: sum(1 for p in picked if p[0] == k) for k in QUOTA})

    rows = list(csv.DictReader(open(a.segments))); part = split_segments(rows, 3300, a.seed)
    seg = sorted((float(r['start_s']), float(r['end_s']), part[r['n']]) for r in rows if r['n'] in part)
    split_of = lambda t: next((s for s0, s1, s in seg if s0 - 1 <= t <= s1 + 1), 'train')
    by_t = {f['t']: f for f in frames}
    for d in ('images', 'labels', 'preview'):
        os.makedirs(os.path.join(a.out, d), exist_ok=True)
    cap = cv2.VideoCapture(a.video); fps = cap.get(5)
    out = []
    for kind, t, det in sorted(picked, key=lambda p: p[1]):
        f = by_t[t]
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps))); ok, img = cap.read()
        if not ok:
            continue
        h, w = img.shape[:2]
        name = f"{split_of(t)}_{int(round(t * 10)):06d}_{kind}"
        cv2.imwrite(os.path.join(a.out, 'images', name + '.jpg'), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        boxes = [b for b in f['balls'] if b[4] >= a.prelabel_conf]
        with open(os.path.join(a.out, 'labels', name + '.txt'), 'w') as fl:
            for x1, y1, x2, y2, _ in boxes:
                fl.write(f"0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}\n")
        for x1, y1, x2, y2, c in f['balls']:
            cv2.rectangle(img, (int(x1) - 4, int(y1) - 4), (int(x2) + 4, int(y2) + 4), (0, 255, 255) if c >= a.prelabel_conf else (150, 150, 150), 2)
            cv2.putText(img, f'{c:.2f}', (int(x1), int(y1) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.putText(img, f'{name}  {fmt_t(t)}  {det}', (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
        cv2.imwrite(os.path.join(a.out, 'preview', name + '.jpg'), cv2.resize(img, (1280, 720)), [cv2.IMWRITE_JPEG_QUALITY, 80])
        out.append([name + '.jpg', fmt_t(t), kind, det, len(boxes)])
    with open(os.path.join(a.out, 'hard_frames.csv'), 'w', newline='', encoding='utf-8') as fc:
        wr = csv.writer(fc); wr.writerow(['image', 'video_time', 'reason', 'details', 'prelabel_boxes']); wr.writerows(out)
    with open(os.path.join(a.out, 'data.yaml'), 'w') as fy:
        fy.write('names:\n  0: ball\n')
    from collections import Counter
    print(len(out), 'frames ->', a.out, dict(Counter(r[0].split('_')[0] for r in out)))


def static(st, k, g, u, d, win=3.0):
    """Same spot (+-1 m) in most frames of +-win s: a spare ball, cone or the penalty spot, not a model error."""
    ts = [f['t'] for f in st]
    j0 = bisect.bisect_left(ts, ts[k] - win); j1 = bisect.bisect_right(ts, ts[k] + win); hit = 0
    for f in st[j0:j1]:
        I2W = f['views'].get(g)
        if I2W is None or not f['balls']:
            continue
        w = ae.project(I2W, [((b[0] + b[2]) / 2, b[3]) for b in f['balls']])
        hit += any(abs(x - u) <= 1.0 and abs(y - d) <= 1.0 for x, y in w)
    return hit >= 0.6 * (j1 - j0)


if __name__ == '__main__':
    main()
