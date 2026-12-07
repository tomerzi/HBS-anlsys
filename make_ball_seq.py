#!/usr/bin/env python3
"""Sequence labelling pages (round 4+): short runs of consecutive frames with the ball suggested on each one.

  python make_ball_seq.py game.mp4 results/full_match/detections_ballA.pkl.gz \
      --clips results/review/red_assist_zone_actions_index.csv --out tools/ball_seq_r4 --per-page 10

For every clip: the analysed frames (every 3rd video frame = 10 per second) from --before s before the first
action to --after s after the last one (at most --max-len s), only inside the played match (ballnet/periods.py).
Each frame gets the tracker's ball (anchored by all the labels so far) and every detection, in image pixels.
Writes <out>/frames.json (all frames) and <out>/page_<k>.html: the labelling tool (tools/ball_seq_template.html)
with the frames embedded as JPEG data URLs (the iPhone app cannot fetch an artifact's other files).
"""
import argparse, base64, bisect, csv, json, os, sys
import cv2
import analyze_events as ae
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ballnet'))
from periods import in_play

FPS = 30000 / 1001
HERE = os.path.dirname(os.path.abspath(__file__))


def tsec(s):
    return sum(float(x) * m for x, m in zip(reversed(s.split(':')), (1, 60, 3600)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('video'); ap.add_argument('detections')
    ap.add_argument('--clips', default='results/review/red_assist_zone_actions_index.csv')
    ap.add_argument('--out', default='tools/ball_seq_r4'); ap.add_argument('--round', default='4')
    ap.add_argument('--before', type=float, default=0.6); ap.add_argument('--after', type=float, default=1.2)
    ap.add_argument('--max-len', type=float, default=3.5); ap.add_argument('--width', type=int, default=1280)
    ap.add_argument('--quality', type=int, default=72); ap.add_argument('--per-page', type=int, default=10)
    ap.add_argument('--ballnet', nargs='*', default=[], help='ballnet/predict.py csv files: the network point (score >= 0.5) '
                    'is added to each frame as one more candidate to tap')
    a = ap.parse_args()
    from ball_truth import load_truth
    truth = load_truth(); ae.ANCHORS = truth or None
    data = ae.load(a.detections)
    data['frames'] = [f for f in data['frames'] if f['t'] < ae.MATCH_END]
    built = {}
    for st in ae.stretches(data['frames']):
        g = ae.stretch_goal(st)
        if g:
            for f, b in zip(st, ae.build(st, g)):
                built[f['t']] = (f, b)
    keys = sorted(built)

    net = {}
    for p in a.ballnet:
        for r in csv.DictReader(open(p)):
            if float(r['score']) >= 0.5:
                net[int(r['frame'])] = (float(r['x']), float(r['y']), float(r['score']))

    seqs = []
    for r in csv.DictReader(open(a.clips)):
        t0 = tsec(r['start']) - a.before; t1 = min(tsec(r['end']) + a.after, t0 + a.max_len)
        ts = [t for t in keys[bisect.bisect_left(keys, t0):bisect.bisect_right(keys, t1)] if in_play(t)]
        if ts:
            seqs.append((int(r['n']), r['action'], r.get('actions_in_play', ''), ts))

    cap = cv2.VideoCapture(a.video)
    os.makedirs(a.out, exist_ok=True)
    frames, imgs = [], {}
    for sn, (clip, action, plays, ts) in enumerate(seqs, 1):
        for k, t in enumerate(ts):
            f, b = built[t]; fr = int(round(t * FPS))
            cap.set(cv2.CAP_PROP_POS_FRAMES, fr); ok, img = cap.read()
            if not ok:
                continue
            s = a.width / img.shape[1]; img = cv2.resize(img, (a.width, int(round(img.shape[0] * s))), interpolation=cv2.INTER_AREA)
            fid = f's{sn:02d}f{k:02d}'
            imgs[fid] = base64.b64encode(cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, a.quality])[1]).decode()
            ball = b and b['ball']
            frames.append(dict(id=fid, seq=sn, k=k, clip=clip, action=action, plays=plays, t=round(t, 3), frame=fr,
                               time=f'{int(t // 3600)}:{int(t % 3600 // 60):02d}:{t % 60:05.2f}', w=a.width, h=img.shape[0],
                               s=round(1920 / a.width, 4),
                               tracked=[round(ball[2] * s, 1), round(ball[3] * s, 1), bool(ball[4])] if ball else None,
                               cands=[[round((x1 + x2) / 2 * s, 1), round((y1 + y2) / 2 * s, 1), round((x2 - x1) * s, 1),
                                       round(float(c), 2)] for x1, y1, x2, y2, c in f['balls']]
                               + ([[round(net[fr][0] * s, 1), round(net[fr][1] * s, 1), 14.0, round(net[fr][2], 2)]] if fr in net else []),
                               net=[round(net[fr][0] * s, 1), round(net[fr][1] * s, 1)] if fr in net else None))
        print(f'sequence {sn}: clip {clip} {action}, {len(ts)} frames', flush=True)
    json.dump(frames, open(os.path.join(a.out, 'frames.json'), 'w'), separators=(',', ':'))

    tpl = open(os.path.join(HERE, 'tools', 'ball_seq_template.html')).read()
    ns = sorted({f['seq'] for f in frames}); pages = [ns[i:i + a.per_page] for i in range(0, len(ns), a.per_page)]
    for p, group in enumerate(pages, 1):
        fs = [dict(f, src='data:image/jpeg;base64,' + imgs[f['id']]) for f in frames if f['seq'] in group]
        html = (tpl.replace('__ROUND__', a.round).replace('__PAGE__', str(p)).replace('__PAGES__', str(len(pages)))
                .replace('__FRAMES__', json.dumps(fs, separators=(',', ':')).replace('<', '\\u003c')))
        path = os.path.join(a.out, f'page_{p}.html'); open(path, 'w').write(html)
        print(f'{path}: sequences {group[0]}-{group[-1]}, {len(fs)} frames, {os.path.getsize(path) / 1e6:.1f} MB')


if __name__ == '__main__':
    main()
