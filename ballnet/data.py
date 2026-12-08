"""Samples for the ball network: 3 frames around a labelled moment + a heatmap target.

Sources
  human labels  results/ball_models/ball_truth_labels.csv  (verdict ok / cand / point = ball at x, y; none = no game
                ball in the frame; skip = not used)
  pseudo-labels results/ballnet/pseudo.csv  (frames where the tracker is sure, see pseudo_labels.py)

Split by time: 10-minute blocks with (t // 600) % 5 == 4 are VALIDATION (about 20% of the match).  Nothing from
those blocks is trained on, so frames a few seconds apart (which look almost the same) never sit on both sides.

Frames are read from the video once (sorted, mostly sequential decoding: random seeking in a 2.4 GB H.264 file is
slow), resized to W x H and kept in memory as JPEG bytes; the training loop decodes them on the fly.
"""
import csv, os, random
import cv2
import numpy as np
import torch
from periods import in_play

FPS = 30000 / 1001
W, H = 960, 544                       # network input size (both divisible by 8); video is 1920x1080
SX, SY = 1920 / W, 1080 / H
OFFS = (-2, 0, 2)                     # frames t-2, t, t+2
SIGMA = 2.5                           # Gaussian radius of the target, in input pixels
HIT_PX = 18                           # a prediction "hits" when within 18 px of the label in the 1920x1080 video
SEQ_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'ball_models', 'ball_seq_labels.csv')


def is_val(t):
    return int(t // 600) % 5 == 4


def load_samples(labels_csv, pseudo_csv=None, review=False):
    """review=True also adds ball_review/ball_review_labels.csv (ball / no-ball rows, see labels.py).
    List of dicts: frame, t, x, y (video px, None = no ball), src ('human' / 'pseudo'), tracker (x, y) or None."""
    out = []
    for r in csv.DictReader(open(labels_csv)):
        v = r['verdict']
        if v == 'skip' or not r['frame']:
            continue
        has = v != 'none'
        if has and not r['x']:
            continue
        tr = (float(r['tracker_x']), float(r['tracker_y'])) if r.get('tracker_x') else None
        out.append(dict(frame=int(r['frame']), t=float(r['t']), x=float(r['x']) if has else None,
                        y=float(r['y']) if has else None, src='human', tracker=tr, rnd=r['round'], name=r['name']))
    hf = {s['frame'] for s in out}
    if pseudo_csv and os.path.exists(pseudo_csv):
        for r in csv.DictReader(open(pseudo_csv)):
            f = int(r['frame'])
            if f not in hf:
                out.append(dict(frame=f, t=float(r['t']), x=float(r['x']), y=float(r['y']), src='pseudo',
                                tracker=(float(r['x']), float(r['y'])), rnd='', name=''))
    for r in csv.DictReader(open(SEQ_CSV)) if os.path.exists(SEQ_CSV) else []:      # sequence labels (round 4+)
        if r['verdict'] in ('ok', 'point') and r['x'] and int(r['frame']) not in hf:
            out.append(dict(frame=int(r['frame']), t=float(r['t']), x=float(r['x']), y=float(r['y']), src='human',
                            tracker=None, rnd=r['round'], name=r['id']))
        elif r['verdict'] in ('none', 'out') and int(r['frame']) not in hf:
            out.append(dict(frame=int(r['frame']), t=float(r['t']), x=None, y=None, src='human',
                            tracker=None, rnd=r['round'], name=r['id']))
    if review:
        from labels import load_labels
        seen = {s['frame'] for s in out if s['src'] == 'human'}
        new = {}
        for r in load_labels(('review',)):             # a human label replaces a pseudo-label on the same frame
            if r['kind'] != 'not_here' and r['frame'] not in seen:
                new.setdefault(r['frame'], dict(frame=r['frame'], t=r['t'], x=r['x'], y=r['y'], src='human',
                                                tracker=None, rnd='review', name=''))
        out = [s for s in out if s['frame'] not in new] + list(new.values())
    return [s for s in out if in_play(s['t'])]      # no warm-up, half time or after the final whistle


def read_frames(video, frames, quality=92, log=print):
    """{frame number: JPEG bytes at W x H}.  Reads in order; seeks only across big gaps."""
    need = sorted(set(frames))
    cap = cv2.VideoCapture(video)
    cache, pos = {}, -10 ** 9
    for k, f in enumerate(need):
        if f - pos > 120 or f < pos:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f); pos = f
        while pos < f:
            cap.grab(); pos += 1
        ok, img = cap.read(); pos += 1
        if not ok:
            continue
        img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
        cache[f] = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()
        if k % 2000 == 0:
            log(f'  read {k}/{len(need)} frames')
    return cache


def heatmap(x, y, w=W, h=H, sigma=SIGMA):
    """Gaussian blob at (x, y) in input pixels; exactly 1 at the nearest pixel (the 'positive' for the loss)."""
    hm = np.zeros((h, w), np.float32)
    if x is None or not (0 <= x < w and 0 <= y < h):
        return hm
    r = int(3 * sigma)
    cx, cy = int(round(x)), int(round(y))
    x0, x1, y0, y1 = max(0, cx - r), min(w, cx + r + 1), max(0, cy - r), min(h, cy + r + 1)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    hm[y0:y1, x0:x1] = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma ** 2))
    hm[min(h - 1, max(0, cy)), min(w - 1, max(0, cx))] = 1.0
    return hm


class BallSet(torch.utils.data.Dataset):
    """train=True: random crop (crop_w x crop_h, keeps the ball inside 85% of the time), flip, brightness/contrast,
    motion blur.  train=False: the whole frame, no changes."""

    def __init__(self, samples, cache, train, crop=(640, 384)):
        self.s = [s for s in samples if all(s['frame'] + o in cache for o in OFFS)]
        self.cache, self.train, self.crop = cache, train, crop

    def __len__(self):
        return len(self.s)

    def __getitem__(self, i):
        s = self.s[i]
        imgs = [cv2.imdecode(np.frombuffer(self.cache[s['frame'] + o], np.uint8), cv2.IMREAD_COLOR) for o in OFFS]
        x = None if s['x'] is None else s['x'] / SX
        y = None if s['y'] is None else s['y'] / SY
        if self.train:
            cw, ch = self.crop
            if x is not None and random.random() < 0.85:
                x0 = int(np.clip(x - random.uniform(16, cw - 16), 0, W - cw))
                y0 = int(np.clip(y - random.uniform(16, ch - 16), 0, H - ch))
            else:
                x0, y0 = random.randint(0, W - cw), random.randint(0, H - ch)
            imgs = [im[y0:y0 + ch, x0:x0 + cw] for im in imgs]
            if x is not None:
                x, y = x - x0, y - y0
            if random.random() < 0.5:
                imgs = [im[:, ::-1] for im in imgs]
                if x is not None:
                    x = cw - 1 - x
            a, b = random.uniform(0.75, 1.25), random.uniform(-25, 25)
            imgs = [np.clip(im.astype(np.float32) * a + b, 0, 255) for im in imgs]
            if random.random() < 0.3:                     # a kicked ball is a streak, not a circle
                k = random.choice((5, 7, 9)); ang = random.uniform(0, 180)
                ker = np.zeros((k, k), np.float32); ker[k // 2] = 1
                ker = cv2.warpAffine(ker, cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), ang, 1), (k, k))
                ker /= max(ker.sum(), 1e-6)
                imgs = [cv2.filter2D(im, -1, ker) for im in imgs]
        hh, ww = imgs[0].shape[:2]
        inp = np.concatenate([np.asarray(im, np.float32) for im in imgs], 2).transpose(2, 0, 1) / 255.0
        hm = heatmap(x, y, ww, hh)
        return torch.from_numpy(np.ascontiguousarray(inp)), torch.from_numpy(hm)[None], i
