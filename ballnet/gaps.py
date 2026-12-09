#!/usr/bin/env python3
"""In-play gaps of a fuse_track.py track: runs of predicted / lost frames (the ball not seen, not out of play).

  python ballnet/gaps.py results/ballnet/fused/track.csv --out results/ballnet/gaps.csv --frames gap_frames.txt

gaps.csv: start, end, seconds, frames, state_before, state_after (one row per gap).
--frames: the video frame numbers of every gap frame (round(t * 29.97)), for running a detector on them only.
"""
import argparse, csv

FPS = 30000 / 1001


def gaps(track):
    rows = list(csv.DictReader(open(track)))
    out, cur = [], []
    for i, r in enumerate(rows):
        if r['state'] in ('predicted', 'lost'):
            cur.append(i)
        elif cur:
            out.append(cur); cur = []
    if cur:
        out.append(cur)
    res = []
    for g in out:
        a, b = g[0], g[-1]
        res.append(dict(start=float(rows[a]['t']), end=float(rows[b]['t']), frames=len(g),
                        before=rows[a - 1]['state'] if a else '', after=rows[b + 1]['state'] if b + 1 < len(rows) else '',
                        ts=[float(rows[i]['t']) for i in g]))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('track'); ap.add_argument('--out', default='results/ballnet/gaps.csv'); ap.add_argument('--frames')
    a = ap.parse_args()
    G = gaps(a.track)
    with open(a.out, 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['start', 'end', 'seconds', 'frames', 'state_before', 'state_after'])
        for g in G:
            w.writerow([round(g['start'], 2), round(g['end'], 2), round(g['end'] - g['start'] + 0.1, 1), g['frames'], g['before'], g['after']])
    if a.frames:
        open(a.frames, 'w').write('\n'.join(str(round(t * FPS)) for g in G for t in g['ts']) + '\n')
    n = sum(g['frames'] for g in G)
    print(f'{len(G)} gaps, {n} frames; >= 1 s: {sum(g["frames"] >= 10 for g in G)} gaps, '
          f'{sum(g["frames"] for g in G if g["frames"] >= 10)} frames')


if __name__ == '__main__':
    main()
