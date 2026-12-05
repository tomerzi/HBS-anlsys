#!/usr/bin/env python3
"""Labelling pages (round 5) for chosen stretches of the match, with every frame where the current tracker is
probably wrong flagged as SUSPECT, and the reasons shown.  Built on make_ball_seq.py / tools/ball_seq_template.html.

  python claude_runpod/make_suspect_pages.py game.mp4 results/full_match/detections_ballA.pkl.gz \
      --segments claude_runpod/r5_segments.csv --out tools/ball_seq_r5

One page per segment (a 15-20 s stretch = ~150 frames at 10 per second).  The answers are read back with
ballnet/import_seq_labels.py tools/ball_seq_r5/frames.json <answers> (round = 5, from the folder name).

Suspect = any of
  none    the tracker has no ball at all
  fill    the tracker filled the ball in (no detection there)
  jump    the ball moved > JUMP_PX (video px) since the previous frame (0.1 s)
  rival   another detection almost as confident (>= RIVAL x the chosen one's) more than 30 px away
  weak    the chosen detection's confidence < WEAK
  outside the chosen ball is beyond the pitch lines (a ball in the air also lands here)
"""
import argparse, base64, bisect, csv, json, math, os, sys
import cv2
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, 'ballnet'))
import analyze_events as ae
from periods import in_play
from ball_truth import load_truth

FPS = 30000 / 1001
PITCH = (-36.0, 34.8, -0.8, 60.0)
JUMP_PX, RIVAL, WEAK = 80.0, 0.8, 0.3
WHY = dict(none='אין כדור', fill='tracker השלים', jump='קפיצה', rival='מתחרה', weak='ביטחון נמוך', outside='מחוץ לקווים')


def tsec(s):
    return sum(float(x) * m for x, m in zip(reversed(s.split(':')), (1, 60, 3600)))


def suspects(f, ball, prev):
    why = []
    if not ball:
        return ['none']
    if not ball[4]:
        why.append('fill')
    x, y = ball[2], ball[3]
    if prev and math.hypot(x - prev[2], y - prev[3]) > JUMP_PX:
        why.append('jump')
    boxes = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, b[4]) for b in f['balls']]
    mine = min(boxes, key=lambda b: math.hypot(b[0] - x, b[1] - y), default=None)
    if ball[4] and mine and math.hypot(mine[0] - x, mine[1] - y) < 18:
        if mine[2] < WEAK:
            why.append('weak')
        if any(b is not mine and b[2] >= RIVAL * mine[2] and math.hypot(b[0] - x, b[1] - y) > 30 for b in boxes):
            why.append('rival')
    u, d = ball[0], ball[1]
    if not (PITCH[0] <= u <= PITCH[1] and PITCH[2] <= d <= PITCH[3]):
        why.append('outside')
    return why


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('video'); ap.add_argument('detections')
    ap.add_argument('--segments', required=True, help='csv: n,start,end (h:mm:ss.ss)')
    ap.add_argument('--out', default='tools/ball_seq_r5'); ap.add_argument('--round', default='5')
    ap.add_argument('--width', type=int, default=1120); ap.add_argument('--quality', type=int, default=70)
    ap.add_argument('--no-images', action='store_true', help='only frames.json and the suspect counts')
    a = ap.parse_args()
    ae.ANCHORS = load_truth() or None
    data = ae.load(a.detections)
    data['frames'] = [f for f in data['frames'] if f['t'] < ae.MATCH_END]
    built = {}
    for st in ae.stretches(data['frames']):
        g = ae.stretch_goal(st)
        if g:
            for f, b in zip(st, ae.build(st, g)):
                built[f['t']] = (f, b)
    keys = sorted(built)
    segs = [(int(r['n']), tsec(r['start']), tsec(r['end'])) for r in csv.DictReader(open(a.segments))]

    cap = None if a.no_images else cv2.VideoCapture(a.video)
    os.makedirs(a.out, exist_ok=True)
    frames, imgs = [], {}
    for n, t0, t1 in segs:
        ts = [t for t in keys[bisect.bisect_left(keys, t0):bisect.bisect_right(keys, t1)] if in_play(t)]
        prev, ns = None, 0
        for k, t in enumerate(ts):
            f, b = built[t]; fr = int(round(t * FPS)); ball = b and b['ball']
            why = suspects(f, ball, prev); prev = ball or prev; ns += bool(why)
            s = a.width / 1920; h = int(round(1080 * s))
            fid = f's{n:02d}f{k:03d}'
            if cap is not None:
                cap.set(cv2.CAP_PROP_POS_FRAMES, fr); ok, img = cap.read()
                if not ok:
                    continue
                img = cv2.resize(img, (a.width, h), interpolation=cv2.INTER_AREA)
                imgs[fid] = base64.b64encode(cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, a.quality])[1]).decode()
            frames.append(dict(id=fid, seq=n, k=k, clip=n, action='בדיקה', plays='', t=round(t, 3), frame=fr,
                               time=f'{int(t // 3600)}:{int(t % 3600 // 60):02d}:{t % 60:05.2f}', w=a.width, h=h,
                               s=round(1920 / a.width, 4),
                               tracked=[round(ball[2] * s, 1), round(ball[3] * s, 1), bool(ball[4])] if ball else None,
                               cands=[[round((x1 + x2) / 2 * s, 1), round((y1 + y2) / 2 * s, 1), round((x2 - x1) * s, 1),
                                       round(float(c), 2)] for x1, y1, x2, y2, c in f['balls']],
                               sus=[WHY[w] for w in why]))
        print(f'segment {n}: {len(ts)} frames, {ns} suspect ({100 * ns / max(1, len(ts)):.0f}%)', flush=True)
    json.dump(frames, open(os.path.join(a.out, 'frames.json'), 'w'), separators=(',', ':'), ensure_ascii=False)
    if cap is None:
        return

    tpl = open(os.path.join(ROOT, 'claude_runpod', 'ball_seq_suspect_template.html')).read()
    ns = [n for n, _, _ in segs]
    for p, n in enumerate(ns, 1):
        fs = [dict(f, src='data:image/jpeg;base64,' + imgs[f['id']]) for f in frames if f['seq'] == n]
        html = (tpl.replace('__ROUND__', a.round).replace('__PAGE__', str(p)).replace('__PAGES__', str(len(ns)))
                .replace('__FRAMES__', json.dumps(fs, separators=(',', ':'), ensure_ascii=False).replace('<', '\\u003c')))
        path = os.path.join(a.out, f'page_{p}.html'); open(path, 'w').write(html)
        print(f'{path}: segment {n}, {len(fs)} frames, {os.path.getsize(path) / 1e6:.1f} MB')


if __name__ == '__main__':
    main()
