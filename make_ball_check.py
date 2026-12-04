#!/usr/bin/env python3
"""Frames for the phone ball-check tool (ball_check.html): is the ball the tracker chose the real game ball?

  python make_ball_check.py game.mp4 results/full_match/detections_ballA.pkl.gz --out ball_check

Frames: around every release in the interesting assist-zone actions (at the release and 0.5 s after - where
the tracker decides pass / shot / cross), plus the 'jump' frames of pick_hard_frames.py.  Numbered in time order,
named NNN_<video time>_<action>_clip<n>.  Writes <out>/f/<name>.jpg (1600 wide) and <out>/frames.json:
per frame the tracked ball (x, y, detected or filled in) and every model detection (x, y, w, h, conf), in the
image's own pixels.

Round 2 (--clips): frames inside the given clips instead (e.g. the red team's assist-zone actions), every
--every s from 1 s before each play to 1 s after it, leaving out frames already labelled and frames where the
tracker is sure (one detection, and it is the tracked ball).  The ball is tracked with the round-1 labels as anchors.
  python make_ball_check.py game.mp4 results/full_match/detections_ballA.pkl.gz --out ball_check_red \
      --clips results/review/red_assist_zone_actions_index.csv
"""
import argparse, bisect, csv, json, os
import cv2
import analyze_events as ae

KEEP = ('shot', 'cross', 'pass into box', 'pass')
OFFS = (0.0, 0.5)
W = 1600


def hms(t):
    t = int(t); return f'{t // 3600}h{t % 3600 // 60:02d}m{t % 60:02d}s'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('video'); ap.add_argument('detections'); ap.add_argument('--out', default='ball_check')
    ap.add_argument('--actions', default='results/review/assist_zone_actions_index.csv')
    ap.add_argument('--hard', default='results/ball_models/hard_frames_round2.csv')
    ap.add_argument('--clips', help='round 2: frames inside these clips (index csv with n, start, end, action)')
    ap.add_argument('--every', type=float, default=0.33)
    a = ap.parse_args()
    from ball_truth import load_truth
    truth = load_truth(); ae.ANCHORS = truth or None; tk = sorted(truth)
    data = ae.load(a.detections)
    data['frames'] = [f for f in data['frames'] if f['t'] < ae.MATCH_END]
    tsec = lambda s: sum(float(x) * m for x, m in zip(s.split(':'), (3600, 60, 1)))
    clips = [(tsec(r['start']) - 3, tsec(r['end']) + 2, int(r['n']), r['action']) for r in csv.DictReader(open(a.actions))]
    clip_of = lambda t: next((c for c in clips if c[0] <= t <= c[1]), None)

    built = {}
    for st in ae.stretches(data['frames']):
        g = ae.stretch_goal(st)
        if g:
            for f, b in zip(st, ae.build(st, g)):
                if b:
                    built[f['t']] = (f, b)
    keys = sorted(built)
    snap = lambda t: (lambda j: keys[j] if j < len(keys) and abs(keys[j] - t) <= 0.06 else None)(bisect.bisect_left(keys, t - 0.06))

    want = {}                                   # analysed frame time -> (clip, why)
    if a.clips:
        for r in csv.DictReader(open(a.clips)):
            t0, t1 = (tsec(r['clip_start']), tsec(r['clip_end'])) if r.get('clip_start') else (tsec(r['start']) - 1, tsec(r['end']) + 1)
            t = t0
            while t <= t1:
                k = snap(t); t += a.every
                if k is None or any(abs(x - k) < 0.2 for x in tk[bisect.bisect_left(tk, k - 0.2):][:3]):
                    continue
                f, b = built[k]; ball = b['ball']
                sure = ball and ball[4] and len(f['balls']) == 1
                if not sure:
                    want.setdefault(k, (int(r['n']), r['action']))
        a.actions = a.hard = None
    s2, s3, s4, att = ae.analyze(data, 3300) if not a.clips else ([], [], [], None)
    for e in s4:
        c = clip_of(e['end'])
        if e['attacking'] and e['action'] in KEEP and c:
            for o in OFFS:
                k = snap(e['end'] + o)
                if k is not None:
                    want.setdefault(k, (c[2], e['action'] if o else e['action'] + ' (release)'))
    for r in (csv.DictReader(open(a.hard)) if a.hard else []):
        if r['reason'] == 'jump':
            k = snap(int(r['image'].split('_')[1]) / 10)
            if k is not None:
                c = clip_of(k)
                want.setdefault(k, (c[2] if c else 0, 'tracker jump'))
    ts = sorted(want); dedup = []
    for t in ts:                                   # at least 0.3 s apart
        if not dedup or t - dedup[-1] >= min(0.3, a.every - 0.05):
            dedup.append(t)

    os.makedirs(os.path.join(a.out, 'f'), exist_ok=True)
    cap = cv2.VideoCapture(a.video); fps = cap.get(5)
    out = []
    for i, t in enumerate(dedup, 1):
        f, b = built[t]
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps))); ok, img = cap.read()
        if not ok:
            continue
        s = W / img.shape[1]; img = cv2.resize(img, (W, int(img.shape[0] * s)))
        clip, why = want[t]
        name = f"{i:03d}_{hms(t)}_{why.split(' (')[0].replace(' ', '-')}" + (f'_clip{clip:03d}' if clip else '')
        cv2.imwrite(os.path.join(a.out, 'f', name + '.jpg'), img, [cv2.IMWRITE_JPEG_QUALITY, 78])
        cands = [[round((x1 + x2) / 2 * s, 1), round((y1 + y2) / 2 * s, 1), round((x2 - x1) * s, 1), round((y2 - y1) * s, 1),
                  round(float(c), 2)] for x1, y1, x2, y2, c in f['balls']]
        ball = b['ball']
        tr = [round(ball[2] * s, 1), round(ball[3] * s, 1), bool(ball[4])] if ball else None
        out.append(dict(id=f'{i:03d}', name=name, t=round(t, 2), time=ae.fmt_t(t) if hasattr(ae, 'fmt_t') else '',
                        clip=clip, why=why, w=W, h=img.shape[0], tracked=tr, cands=cands))
    from assist_zone_events import fmt_t
    for o in out:
        o['time'] = fmt_t(o['t'])
    json.dump(out, open(os.path.join(a.out, 'frames.json'), 'w'), separators=(',', ':'))
    print(len(out), 'frames ->', a.out)


if __name__ == '__main__':
    main()
