#!/usr/bin/env python3
"""Fine-tune the EXISTING ball network to look only in a window around the previous ball, on the approved labels.

  python ballnet/train_window.py --video game.mp4 --out run_window [--epochs 30] [--smoke] [--track]

WHAT CHANGES against ballnet/train_multi.py
  * Start: the weights of the existing network (--init, default claude_runpod/multi/runpod_run/best.pt: TrackNetLite,
    3 frames t-2, t, t+2), not a new network.
  * Where it looks: a WIN x WIN window (default 384 px) of the full-resolution frame, centred where the ball was a
    moment ago (the previous hand label, moved by up to the 3x3 grid of ball_search), never the whole frame.
    The ball is twice as big in pixels as in the old 960-px input, which is what the small balls in the air need.
  * Truth: only labels made or approved by hand (--trust human; add ",reviewed" for the tracker frames that were
    approved by watching the video), plus the sequence answers in ball_search/data/label_meta.csv that are not in
    the labels table yet.
  * Weight: the frames the labeller struggled with count more (ball_search/common.py weight_of: marked by hand x3,
    in the air x2, unsure height x1.5, >= 3 s on the frame x1.5).
  * Wrong places: extra windows centred on a detector candidate that is NOT the ball (a spare ball, a sock), with the
    true ball as the target if it is inside the window, else "no ball", so the network learns to say "not here".
  * Split: ball_search/common.split_of: 10-minute blocks, block 4 = test (the same frames as before), block 3 = valid,
    the rest = train.  valid picks the epoch and the threshold; test is read once at the end.

Scores (report.txt): for every labelled frame of train (a sample), valid and test, the network sees the window
around the previous ball and must put its peak within 18 px of the label (or stay below the threshold where there
is no ball).  BEFORE = the existing network as it was used (whole frame at 960 px); AFTER = the fine-tuned one in
the window.  Also per kind of frame: marked by hand, ball in the air, no ball.

--track: afterwards, run the fine-tuned network over every analysed frame of the 65 stretches, each time only in the
window around the ball's last place (from ball_search/data/track_prev.json; the whole frame only in the first 3
frames of a stretch that has no previous ball), and write window_cands.json: the 3 strongest peaks per frame.
--smoke: a few frames, 1 epoch, 1 stretch: checks the GPU, the video, the labels, the weights and the report.
"""
import argparse, bisect, csv, json, math, os, random, sys, time
import cv2
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'ball_search'))
from model import TrackNetLite, focal_loss, peak
from periods import in_play
import common as BS                                   # split_of, weight_of, CELL: the same rules as the tracker

FPS = 30000 / 1001
OFFS = (-2, 0, 2)
HIT = 18.0                                            # px of the 1920 x 1080 frame
SIGMA = 5.0                                           # Gaussian of the target, full-resolution px (2.5 at 960 px)
GRID = 1.5 * BS.CELL * 1.3                            # the tracker's 3x3 grid, px per analysed frame (settings grid_k)


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def heatmap(x, y, w, h, sigma=SIGMA):
    hm = np.zeros((h, w), np.float32)
    if x is None or not (0 <= x < w and 0 <= y < h):
        return hm
    r = int(3 * sigma); cx, cy = int(round(x)), int(round(y))
    x0, x1, y0, y1 = max(0, cx - r), min(w, cx + r + 1), max(0, cy - r), min(h, cy + r + 1)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    hm[y0:y1, x0:x1] = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma ** 2))
    hm[min(h - 1, max(0, cy)), min(w - 1, max(0, cx))] = 1.0
    return hm


# ----------------------------------------------------------------------------------------------------------- labels
def load_labels(path, trust, meta_path, t0, t1):
    """Approved labels in [t0, t1]: dict(t, frame, x, y (1920 px, None = no ball), w (weight), kind flags, split)."""
    meta = {}
    if os.path.exists(meta_path):
        for r in csv.DictReader(open(meta_path)):
            meta.setdefault(round(float(r['t']), 2), []).append(r)
    hard = {}
    for k, rs in meta.items():
        m = dict(manual=any(r['verdict'] == 'point' and r['how'] not in ('accept-fill', 'accept-sug') for r in rs),
                 height='air' if any(r['height'] == 'air' for r in rs) else next((r['height'] for r in rs if r['height']), ''),
                 seconds=max([float(r['seconds']) for r in rs if r['seconds']] or [0]))
        hard[k] = m
    out, have = [], set()
    for r in csv.DictReader(open(path)):
        if r['video_id'] != 'hbs_match' or r['trust'] not in trust:
            continue
        t = float(r['t']); src = r['source']
        m = hard.get(round(t, 2)) or dict(manual=src.split(':')[1:2] in (['point'], ['cand']),
                                         height=src.split(':')[2] if src.count(':') >= 2 else '')
        ball = r['ball'] == '1'
        out.append(dict(t=t, x=float(r['x']) if ball else None, y=float(r['y']) if ball else None, m=m)); have.add(round(t, 2))
    for k, rs in meta.items():                        # sequence answers not yet in the labels table (approved by hand)
        r = rs[-1]
        if k in have or not r['page'].startswith(('seq_', 'check_')) or r['verdict'] not in ('ok', 'point', 'none'):
            continue
        ball = r['verdict'] != 'none'
        out.append(dict(t=float(r['t']), x=float(r['x']) if ball else None, y=float(r['y']) if ball else None, m=hard[k]))
    out = [s for s in out if t0 <= s['t'] <= t1 and in_play(s['t'])]
    for s in out:
        s['frame'] = int(round(s['t'] * FPS)); s['split'] = BS.split_of(s['t']); s['w'] = BS.weight_of(s['m'])
        s['manual'] = bool(s['m'].get('manual')); s['air'] = s['m'].get('height') == 'air'
    out.sort(key=lambda s: s['t'])
    ts = [s['t'] for s in out]
    for k, s in enumerate(out):                       # where the ball was a moment ago: the previous label within 0.5 s
        s['prev'] = None
        for q in range(k - 1, max(-1, k - 6), -1):
            if s['t'] - out[q]['t'] > 0.55:
                break
            if out[q]['x'] is not None:
                s['prev'] = (out[q]['x'], out[q]['y'], max(1, round((s['t'] - out[q]['t']) * 10))); break
    return out


def wrong_candidates(ball_json, S):
    """For each label: detector candidates more than 40 px from the labelled ball (all of them where there is none)."""
    if not os.path.exists(ball_json):
        return {}
    idx = sorted((t, c) for st in json.load(open(ball_json))['stretches'] for t, c in zip(st['t'], st['c'])); ts = [a[0] for a in idx]
    out = {}
    for k, s in enumerate(S):
        j = bisect.bisect_left(ts, s['t'] - 0.051)
        for q in (j, j + 1):
            if q < len(ts) and abs(ts[q] - s['t']) <= 0.051:
                out[k] = [(c[0], c[1]) for c in idx[q][1] if s['x'] is None or math.hypot(c[0] - s['x'], c[1] - s['y']) > 40]
                break
    return out


# ------------------------------------------------------------------------------------------------------------ video
def read_frames(path, frames, scale):
    """{frame: JPEG bytes of the frame at 1920 x 1080 scale * (video's own size)}; sorted, mostly sequential decoding."""
    need = sorted(set(f for f in frames if f >= 0)); cap = cv2.VideoCapture(path); cache, pos = {}, -10 ** 9
    for k, f in enumerate(need):
        if f - pos > 120 or f < pos:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f); pos = f
        while pos < f:
            cap.grab(); pos += 1
        ok, img = cap.read(); pos += 1
        if ok:
            cache[f] = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()
        if k % 2000 == 0:
            log(f'  read {k}/{len(need)} frames')
    return cache


def window(imgs, cx, cy, win):
    """WIN x WIN crops (zero padded at the edges) centred at (cx, cy), and the crop's top-left corner."""
    H, W = imgs[0].shape[:2]; x0, y0 = int(round(cx - win / 2)), int(round(cy - win / 2))
    out = []
    for im in imgs:
        c = np.zeros((win, win, 3), im.dtype)
        a, b, c0, d = max(0, x0), max(0, y0), min(W, x0 + win), min(H, y0 + win)
        if c0 > a and d > b:
            c[b - y0:d - y0, a - x0:c0 - x0] = im[b:d, a:c0]
        out.append(c)
    return out, x0, y0


def centre_of(s, rnd, wrong=None):
    """Where the window goes: the previous ball moved by up to the 3x3 grid (training: at random; scoring: fixed)."""
    if wrong is not None:
        return wrong
    if s['prev']:
        px, py, g = s['prev']; r = GRID * g
    else:
        px, py = (s['x'], s['y']) if s['x'] is not None else (960.0, 540.0); r = GRID
    if rnd is None:
        return px, py
    return px + rnd.uniform(-r, r) * 0.6, py + rnd.uniform(-r, r) * 0.6


class Windows(torch.utils.data.Dataset):
    def __init__(self, items, cache, scale, win, train):
        self.items = [it for it in items if all(it['s']['frame'] + o in cache for o in OFFS)]
        self.c, self.k, self.win, self.train = cache, scale, win, train

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]; s = it['s']; k = self.k; win = int(round(self.win * k))
        imgs = [cv2.imdecode(np.frombuffer(self.c[s['frame'] + o], np.uint8), cv2.IMREAD_COLOR) for o in OFFS]
        rnd = random if self.train else None
        cx, cy = centre_of(s, rnd, it.get('wrong'))
        crops, x0, y0 = window(imgs, cx * k, cy * k, win)
        x = None if s['x'] is None else s['x'] * k - x0; y = None if s['y'] is None else s['y'] * k - y0
        if self.train:
            if random.random() < 0.5:
                crops = [c[:, ::-1] for c in crops]; x = None if x is None else win - 1 - x
            a, b = random.uniform(0.75, 1.25), random.uniform(-25, 25)
            crops = [np.clip(c.astype(np.float32) * a + b, 0, 255) for c in crops]
        inp = np.concatenate([np.asarray(c, np.float32) for c in crops], 2).transpose(2, 0, 1) / 255.0
        return torch.from_numpy(np.ascontiguousarray(inp)), torch.from_numpy(heatmap(x, y, win, win, SIGMA * k))[None], i, torch.tensor([x0, y0], dtype=torch.float32)


def score_windows(model, ds, dev, bs=8):
    """(x, y in 1920 px, score) of the peak in each item's window."""
    model.eval(); out = [None] * len(ds)
    dl = torch.utils.data.DataLoader(ds, batch_size=bs, num_workers=min(8, os.cpu_count() or 2))
    with torch.no_grad(), torch.autocast(dev.type, enabled=dev.type == 'cuda'):
        for inp, _, ii, xy0 in dl:
            for i, (x, y, sc), (x0, y0) in zip(ii.tolist(), peak(model(inp.to(dev))).tolist(), xy0.tolist()):
                out[i] = ((x + x0) / ds.k, (y + y0) / ds.k, sc)
    return out


def score_full(model, items, cache, scale, dev):
    """BEFORE: the existing network as it was used: the whole frame resized to 960 x 544."""
    model.eval(); out = []
    with torch.no_grad(), torch.autocast(dev.type, enabled=dev.type == 'cuda'):
        for it in items:
            s = it['s']
            imgs = [cv2.resize(cv2.imdecode(np.frombuffer(cache[s['frame'] + o], np.uint8), cv2.IMREAD_COLOR), (960, 544), interpolation=cv2.INTER_AREA) for o in OFFS]
            inp = torch.from_numpy(np.concatenate([im.astype(np.float32) for im in imgs], 2).transpose(2, 0, 1)[None] / 255.0).to(dev)
            x, y, sc = peak(model(inp))[0].tolist(); out.append((x * 2.0, y * 1080 / 544, sc))
    return out


def pick_thr(items, P):
    """Threshold with the most valid frames right (0.3 when there is no valid frame, as in a smoke run on a clip)."""
    V = [(it['s'], p) for it, p in zip(items, P) if it['s']['split'] == 'valid']
    if not V:
        return 0.3
    return float(max(np.arange(0.05, 0.95, 0.05), key=lambda th: np.mean([right(s, p, th) for s, p in V])))


def right(s, p, thr, win=None):
    if s['x'] is None:
        return p[2] < thr
    return p[2] >= thr and math.hypot(p[0] - s['x'], p[1] - s['y']) <= HIT


def table(items, P, thr, title):
    """Lines of the report: share of frames right, per split and per kind of frame."""
    L = [title]
    for sp in ('train', 'valid', 'test'):
        for name, sel in (('all', lambda s: True), ('marked by hand', lambda s: s['manual']), ('ball in the air', lambda s: s['air']), ('no ball', lambda s: s['x'] is None)):
            I = [i for i, it in enumerate(items) if it['s']['split'] == sp and sel(it['s'])]
            if I:
                L.append(f'  {sp:5s} {name:16s} {100 * np.mean([right(items[i]["s"], P[i], thr) for i in I]):5.1f}%  ({len(I)} frames)')
    return L


# ------------------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--video', required=True); ap.add_argument('--out', default='run_window')
    ap.add_argument('--labels', default=os.path.join(ROOT, 'ball_review', 'train_hbs_human', 'ball_labels_all.csv'))
    ap.add_argument('--meta', default=os.path.join(ROOT, 'ball_search', 'data', 'label_meta.csv'))
    ap.add_argument('--ball-json', default=os.path.join(ROOT, 'ball_review', 'page', 'ball.json'))
    ap.add_argument('--init', default=os.path.join(ROOT, 'claude_runpod', 'multi', 'runpod_run', 'best.pt'))
    ap.add_argument('--trust', default='human'); ap.add_argument('--win', type=int, default=384)
    ap.add_argument('--epochs', type=int, default=30); ap.add_argument('--bs', type=int, default=16); ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--per-epoch', type=int, default=4000, help='training windows drawn per epoch (weighted)')
    ap.add_argument('--video-t0', type=float, default=0.0, help='match time of the video\'s first frame (a clip instead of game.mp4)')
    ap.add_argument('--track', action='store_true'); ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu'); log('device', dev)
    cap = cv2.VideoCapture(a.video); vw, vn = cap.get(3), cap.get(7); cap.release(); k = vw / 1920.0
    t1 = a.video_t0 + vn / FPS - 0.2; log(f'video {a.video}: {vw:.0f} px wide (scale {k:.3f}), {vn / FPS / 60:.1f} min')
    S = load_labels(a.labels, set(a.trust.split(',')), a.meta, a.video_t0 + 0.2, t1)
    for s in S:
        s['frame'] = int(round((s['t'] - a.video_t0) * FPS))
    W = wrong_candidates(a.ball_json, S)
    items = [dict(s=s) for s in S]
    extra = [dict(s=S[i], wrong=c, extra=True) for i, cs in W.items() if S[i]['split'] == 'train' for c in cs[:2]]
    if a.smoke:
        keep = lambda sp, n: [it for it in items if it['s']['split'] == sp][:n]
        items = keep('train', 24) + keep('valid', 8) + keep('test', 8); extra = extra[:8]; a.epochs, a.per_epoch = 1, 24
    for sp in ('train', 'valid', 'test'):
        I = [it['s'] for it in items if it['s']['split'] == sp]
        log(f'{sp}: {len(I)} labelled frames | by hand {sum(s["manual"] for s in I)} | in the air {sum(s["air"] for s in I)} | '
            f'no ball {sum(s["x"] is None for s in I)} | with a previous ball {sum(1 for s in I if s["prev"])}')
    log(f'extra training windows on a wrong candidate: {len(extra)}')
    t0 = time.time(); cache = read_frames(a.video, [it['s']['frame'] + o for it in items + extra for o in OFFS], k)
    log(f'{len(cache)} frames read in {time.time() - t0:.0f} s')

    model = TrackNetLite(cin=3 * len(OFFS)).to(dev)
    model.load_state_dict(torch.load(a.init, map_location=dev)); log('started from', a.init)
    ev = {sp: Windows([it for it in items if it['s']['split'] == sp], cache, k, a.win, False) for sp in ('train', 'valid', 'test')}
    if not a.smoke:                                   # train is scored on a sample, so the report does not take hours
        ev['train'].items = ev['train'].items[::max(1, len(ev['train'].items) // 600)]
    every = [it for sp in ('train', 'valid', 'test') for it in ev[sp].items]
    P0 = score_full(model, every, cache, k, dev)      # BEFORE, as the network was used until now
    thr0 = pick_thr(every, P0)
    Pw0 = [p for sp in ('train', 'valid', 'test') for p in score_windows(model, ev[sp], dev)]
    thrw0 = pick_thr(every, Pw0)

    tr = Windows([it for it in items if it['s']['split'] == 'train'] + extra, cache, k, a.win, True)
    wts = [it['s']['w'] * (0.5 if it.get('extra') else 1.0) for it in tr.items]
    sampler = torch.utils.data.WeightedRandomSampler(wts, a.per_epoch, replacement=True)
    dl = torch.utils.data.DataLoader(tr, batch_size=a.bs, sampler=sampler, num_workers=min(8, os.cpu_count() or 2), drop_last=a.per_epoch > a.bs)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * max(1, len(dl)); warm = min(200, steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1, (i + 1) / max(1, warm)) * 0.5 * (1 + math.cos(math.pi * min(1, i / steps))))
    scaler = torch.amp.GradScaler(enabled=dev.type == 'cuda'); best, rows = -1, []
    for ep in range(1, a.epochs + 1):
        model.train(); tl = tn = 0; t0 = time.time()
        for inp, hm, _, _ in dl:
            inp, hm = inp.to(dev, non_blocking=True), hm.to(dev, non_blocking=True)
            with torch.autocast(dev.type, enabled=dev.type == 'cuda'):
                out = model(inp)
            loss = focal_loss(out, hm); opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tl += loss.item() * len(inp); tn += len(inp)
        Pv = score_windows(model, ev['valid'], dev); acc = float(np.mean([right(it['s'], p, 0.3) for it, p in zip(ev['valid'].items, Pv)])) if Pv else -tl / max(tn, 1)      # no valid frame (smoke run on a clip): lowest loss
        rows.append(dict(epoch=ep, loss=round(tl / max(tn, 1), 4), valid=round(acc, 4)))
        log(f'epoch {ep}/{a.epochs} loss {tl / max(tn, 1):.4f}  valid {acc:.3f}  ({time.time() - t0:.0f} s)')
        if acc > best:
            best = acc; torch.save(model.state_dict(), os.path.join(a.out, 'best.pt'))
    with open(os.path.join(a.out, 'log.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, rows[0].keys()); w.writeheader(); w.writerows(rows)
    model.load_state_dict(torch.load(os.path.join(a.out, 'best.pt'), map_location=dev))
    P1 = [p for sp in ('train', 'valid', 'test') for p in score_windows(model, ev[sp], dev)]
    thr1 = pick_thr(every, P1)
    L = [f'hit = within {HIT:.0f} px of the hand label (1920 x 1080), or below the threshold where there is no ball; '
         f'thresholds picked on valid; train scored on {len(ev["train"].items)} frames', '']
    L += table(every, P0, thr0, f'BEFORE: existing network, whole frame at 960 px (threshold {thr0:.2f})') + ['']
    L += table(every, Pw0, thrw0, f'existing network, window {a.win} px around the previous ball, not fine-tuned (threshold {thrw0:.2f})') + ['']
    L += table(every, P1, thr1, f'AFTER: fine-tuned on the approved labels, window {a.win} px (threshold {thr1:.2f})')
    open(os.path.join(a.out, 'report.txt'), 'w').write('\n'.join(L) + '\n'); log('\n' + '\n'.join(L))
    with open(os.path.join(a.out, 'pred.csv'), 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['split', 't', 'label_x', 'label_y', 'manual', 'air', 'before_x', 'before_y', 'before_score', 'after_x', 'after_y', 'after_score'])
        for it, p0, p1 in zip(every, P0, P1):
            s = it['s']; w.writerow([s['split'], s['t'], s['x'], s['y'], int(s['manual']), int(s['air']), round(p0[0], 1), round(p0[1], 1), round(p0[2], 3), round(p1[0], 1), round(p1[1], 1), round(p1[2], 3)])
    json.dump(dict(win=a.win, thr=float(thr1), offs=OFFS, init=a.init, trust=a.trust), open(os.path.join(a.out, 'config.json'), 'w'))
    if a.track:
        track(model, a, k, dev, float(thr1))
    log('done')


def track(model, a, k, dev, thr):
    """Window candidates for every analysed frame of the stretches: only around the ball's last place."""
    prev = json.load(open(os.path.join(ROOT, 'ball_search', 'data', 'track_prev.json')))
    st = json.load(open(a.ball_json))['stretches']
    end = a.video_t0 + cv2.VideoCapture(a.video).get(7) / FPS - 0.2
    st = [s for s in st if s['t'][-1] >= a.video_t0 + 0.2 and s['t'][0] <= end]          # stretches the video covers (a part is enough)
    if a.smoke:
        st = st[:1]
    out = {}; t_all = time.time(); win = int(round(a.win * k))
    for s in st:
        frames = [int(round((t - a.video_t0) * FPS)) for t in s['t']]
        cache = read_frames(a.video, [f + o for f in frames for o in OFFS], k)
        P = prev.get(s['id'], [None] * len(frames)); res = []; last = None; lost = 0
        for i, f in enumerate(frames):
            if not all(f + o in cache for o in OFFS):
                res.append([]); continue
            imgs = [cv2.imdecode(np.frombuffer(cache[f + o], np.uint8), cv2.IMREAD_COLOR) for o in OFFS]
            p = P[i - 1] if i and P[i - 1] else None
            if p:
                last, lost = p, 0
            else:
                lost += 1
            if last is None and i < 3:                # no previous ball yet: the whole frame, as windows
                cs = [(x, y) for x in range(192, 1920, 384) for y in range(192, 1080, 384)]
            elif last is None or lost > 300:
                res.append([]); continue
            else:
                r = GRID * min(lost + 1, 5) if lost else 0
                cs = [(last[0] + dx, last[1] + dy) for dx in ((-r, 0, r) if r > a.win / 2 else (0,)) for dy in ((-r, 0, r) if r > a.win / 2 else (0,))]
            found = []
            with torch.no_grad(), torch.autocast(dev.type, enabled=dev.type == 'cuda'):
                for cx, cy in cs:
                    crops, x0, y0 = window(imgs, cx * k, cy * k, win)
                    inp = torch.from_numpy(np.concatenate([c.astype(np.float32) for c in crops], 2).transpose(2, 0, 1)[None] / 255.0).to(dev)
                    hm = torch.sigmoid(model(inp)[0, 0].float())
                    mx = torch.nn.functional.max_pool2d(hm[None, None], 9, 1, 4)[0, 0]
                    ys, xs = torch.nonzero((hm == mx) & (hm > 0.05), as_tuple=True)
                    for y, x in zip(ys.tolist(), xs.tolist()):
                        found.append([round((x + x0) / k, 1), round((y + y0) / k, 1), round(float(hm[y, x]), 3)])
            found.sort(key=lambda c: -c[2]); keep = []
            for c in found:
                if all(math.hypot(c[0] - q[0], c[1] - q[1]) > 15 for q in keep):
                    keep.append(c)
            res.append(keep[:3])
        out[s['id']] = res; log(f'{s["id"]}: {len(frames)} frames, {sum(1 for r in res if r)} with a candidate ({time.time() - t_all:.0f} s)')
    json.dump(dict(thr=thr, win=a.win, stretches=out), open(os.path.join(a.out, 'window_cands.json'), 'w'))


if __name__ == '__main__':
    main()
