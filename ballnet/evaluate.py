#!/usr/bin/env python3
"""Run the ball network on every hand-labelled frame of the video and compare it with the labels.

  python ballnet/evaluate.py game.mp4 --weights results/ballnet/run1/best.pt --out results/ballnet/eval

Writes <out>/pred.csv (one row per labelled frame: label, network x, y, score, verdict) and <out>/report.md.

Per label kind (labels.py):
  ball      hit  = score >= thr and within HIT_PX (18 px) of the label
            miss = score <  thr (network says no ball);  wrong = score >= thr but somewhere else
  none      right = score < thr;  wrong = the network reports a ball
  not_here  (the tracker was wrong there) fooled = the network puts the ball at the same wrong place;
            otherwise unknown (the true place was not labelled)

Frames are read in time order; for each labelled frame f the input is f-2, f, f+2 (data.OFFS), as in training.
For gaps of more than 2 s the reader seeks instead of decoding every frame.
"""
import argparse, collections, csv, os, sys
import cv2, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D
from labels import load_labels
from model import TrackNetLite, peak


def run_frames(video, weights, frames, bs=8, log=print, cache=None):
    """{frame: (x, y, score)} for the given video frames (x, y in 1920x1080 px).
    cache: csv frame,x,y,score - frames already in it are not run again, new ones are appended as they finish."""
    done = {}
    if cache and os.path.exists(cache):
        done = {int(r['frame']): (float(r['x']), float(r['y']), float(r['score'])) for r in csv.DictReader(open(cache))}
    frames = [f for f in frames if f not in done]
    log(f'  {len(done)} frames from the cache, {len(frames)} to run', flush=True)
    if cache and not os.path.exists(cache):
        open(cache, 'w').write('frame,x,y,score\n')
    torch.set_num_threads(os.cpu_count() or 4)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = TrackNetLite().to(dev); model.load_state_dict(torch.load(weights, map_location=dev)); model.eval()
    cap = cv2.VideoCapture(video)
    need = sorted({f + o for f in frames for o in D.OFFS})
    want = set(frames); buf = {}; out = {}; batch = []; pos = -10 ** 9

    def flush():
        if not batch:
            return
        inp = torch.from_numpy(np.stack([b[1] for b in batch])).to(dev)
        with torch.no_grad():
            pk = peak(model(inp)).tolist()
        for (f, _), (x, y, s) in zip(batch, pk):
            out[f] = (x * D.SX, y * D.SY, s)
        if cache:
            with open(cache, 'a') as fh:
                fh.writelines(f'{f},{out[f][0]:.1f},{out[f][1]:.1f},{out[f][2]:.4f}\n' for f, _ in batch)
        batch.clear()

    for n in need:
        if n - pos > 60 or n < pos:
            cap.set(cv2.CAP_PROP_POS_FRAMES, n); pos = n
        while pos < n:
            cap.grab(); pos += 1
        ok, img = cap.read(); pos += 1
        if not ok:
            continue
        buf[n] = cv2.resize(img, (D.W, D.H), interpolation=cv2.INTER_AREA)
        c = n - D.OFFS[-1]
        if c in want and all(c + o in buf for o in D.OFFS):
            batch.append((c, np.concatenate([buf[c + o].astype(np.float32) for o in D.OFFS], 2).transpose(2, 0, 1) / 255.0))
            if len(batch) == bs:
                flush()
                if len(out) % 200 < bs:
                    log(f'  {len(out)} / {len(want)} frames', flush=True)
        for k in [k for k in buf if k < n - 8]:
            del buf[k]
    flush()
    return {**done, **out}


def verdict(lab, pred, thr):
    if pred is None:
        return 'unread'
    x, y, s = pred
    if lab['kind'] == 'ball':
        if s < thr:
            return 'miss'
        return 'hit' if np.hypot(x - lab['x'], y - lab['y']) <= D.HIT_PX else 'wrong'
    if lab['kind'] == 'none':
        return 'right' if s < thr else 'wrong'
    return 'fooled' if s >= thr and np.hypot(x - lab['x'], y - lab['y']) <= D.HIT_PX else 'unknown'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('video'); ap.add_argument('--weights', default=os.path.join(D.os.path.dirname(__file__), '..', 'results', 'ballnet', 'run1', 'best.pt'))
    ap.add_argument('--out', default='results/ballnet/eval'); ap.add_argument('--thr', type=float, default=0.5)
    ap.add_argument('--limit', type=int, default=0, help='only the first N labelled frames (quick test)')
    a = ap.parse_args()
    labs = load_labels()
    if a.limit:
        labs = sorted(labs, key=lambda r: r['frame'])[:a.limit]
    frames = sorted({r['frame'] for r in labs})
    print(f'{len(labs)} labels on {len(frames)} frames')
    os.makedirs(a.out, exist_ok=True)
    pred = run_frames(a.video, a.weights, frames, cache=os.path.join(a.out, 'raw_pred.csv'))
    rows = []
    for r in sorted(labs, key=lambda r: (r['frame'], r['src'])):
        p = pred.get(r['frame'])
        split = 'review (never trained on)' if r['src'] == 'review' else ('validation' if D.is_val(r['t']) else 'train')
        rows.append({**{k: r[k] for k in ('src', 'frame', 't', 'kind', 'x', 'y', 'extra')}, 'split': split,
                     'net_x': round(p[0], 1) if p else '', 'net_y': round(p[1], 1) if p else '',
                     'score': round(p[2], 3) if p else '', 'verdict': verdict(r, p, a.thr)})
    with open(os.path.join(a.out, 'pred.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    def tab(group):
        c = collections.defaultdict(collections.Counter)
        for r in rows:
            c[group(r)][r['verdict']] += 1
        lines = ['| group | frames | hit | miss | wrong place | right (no ball) | fooled | unknown |', '|---|---|---|---|---|---|---|---|']
        for g in sorted(c):
            k = c[g]; n = sum(k.values())
            lines.append(f"| {g} | {n} | {k['hit']} | {k['miss']} | {k['wrong']} | {k['right']} | {k['fooled']} | {k['unknown']} |")
        return '\n'.join(lines)

    def rate(sel):
        b = [r for r in rows if sel(r) and r['kind'] == 'ball']; nb = [r for r in rows if sel(r) and r['kind'] == 'none']
        hb = sum(r['verdict'] == 'hit' for r in b); hn = sum(r['verdict'] == 'right' for r in nb)
        return f"ball frames {hb}/{len(b)} ({hb / max(len(b), 1):.0%}), no-ball frames {hn}/{len(nb)} ({hn / max(len(nb), 1):.0%})"

    rev = [r for r in rows if r['src'] == 'review']
    trk = collections.Counter((r['extra'].split(':')[0], r['extra'].split(':')[2], r['verdict']) for r in rev)
    md = [f'# Ball network vs hand labels', '',
          f'weights `{os.path.relpath(a.weights)}`, threshold {a.thr}, hit = within {D.HIT_PX} px in 1920x1080.', '',
          '## Summary',
          f'- never trained on (ball_review, made on main): {rate(lambda r: r["src"] == "review")}',
          f'- validation blocks (held out in training): {rate(lambda r: r["split"] == "validation")}',
          f'- training frames (seen in training): {rate(lambda r: r["split"] == "train")}', '',
          '## By source and split', tab(lambda r: f"{r['src']} / {r['split']}"), '',
          '## By kind (all sources)', tab(lambda r: r['kind']), '',
          '## Network vs tracker on the review frames',
          'The tracker verdict comes from the label itself (correct / wrong).', '',
          '| tracker | tracker verdict | network verdict | frames |', '|---|---|---|---|']
    md += [f'| {t} | {v} | {n} | {c} |' for (t, v, n), c in sorted(trk.items())]
    open(os.path.join(a.out, 'report.md'), 'w').write('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
