#!/usr/bin/env python3
"""Train ONE ball network on several videos (different cameras, drills, surfaces) and score it per video.

  python ballnet/train_multi.py --labels ball_labels_all.csv --videos DIR_OR_DIRS --out run [--epochs 30] [--smoke]

--labels is the table from claude_runpod/multi/build_dataset.py (video_id, frame, x, y, ball, trust, split, ...);
--videos is searched (recursively) for the file names in videos.csv next to the labels.
Each video is resized so its long side is 960 px (landscape 960x544, portrait 544x960).  Training takes random
512x384 crops and draws the same number of samples from every video per epoch, so the largest video does not
drown the others; hand-clicked frames (trust = human) count 3 times.
Validation = the rows with split = val (whole recordings / rallies / 10-minute blocks the network never trains on).
Writes best.pt, last.pt, log.csv, report.txt (hit rate per video), val_pred.csv, val_vis/ (worst frames per video).
"""
import argparse, csv, glob, json, math, os, random, sys, time
import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D
from model import TrackNetLite, focal_loss, peak
from periods import in_play

LONG = 960                          # long side after resize; --long 0 keeps the video's own size
CROP = (512, 384)
OFFS = D.OFFS                       # frame offsets fed to the network (--offs)


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def size_for(w, h):
    s = LONG / max(w, h) if LONG else 1.0
    return (int(round(w * s / 8)) * 8 or 8, int(math.ceil(h * s / 8)) * 8), s      # (W, H) divisible by 8, scale


def read_frames(path, frames, wh, quality=90):
    need = sorted(set(frames)); cap = cv2.VideoCapture(path); cache, pos = {}, -10 ** 9
    for k, f in enumerate(need):
        if f - pos > 120 or f < pos:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f); pos = f
        while pos < f:
            cap.grab(); pos += 1
        ok, img = cap.read(); pos += 1
        if not ok:
            continue
        cache[f] = cv2.imencode('.jpg', cv2.resize(img, wh, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()
        if k % 3000 == 0:
            log(f'  {os.path.basename(path)}: read {k}/{len(need)}')
    return cache


class Set(torch.utils.data.Dataset):
    def __init__(self, samples, caches, train):
        self.s = [s for s in samples if all(s['frame'] + o in caches[s['vid']] for o in OFFS)]
        self.c, self.train = caches, train

    def __len__(self):
        return len(self.s)

    def __getitem__(self, i):
        s = self.s[i]; c = self.c[s['vid']]
        imgs = [cv2.imdecode(np.frombuffer(c[s['frame'] + o], np.uint8), cv2.IMREAD_COLOR) for o in OFFS]
        H, W = imgs[0].shape[:2]
        x = None if s['x'] is None else s['x'] * s['sx']
        y = None if s['y'] is None else s['y'] * s['sy']
        if self.train:
            cw, ch = CROP
            if x is not None and random.random() < 0.85:
                x0 = int(np.clip(x - random.uniform(16, cw - 16), 0, W - cw)); y0 = int(np.clip(y - random.uniform(16, ch - 16), 0, H - ch))
            else:
                x0, y0 = random.randint(0, W - cw), random.randint(0, H - ch)
            imgs = [im[y0:y0 + ch, x0:x0 + cw] for im in imgs]
            if x is not None:
                x, y = x - x0, y - y0
            if random.random() < 0.5:
                imgs = [im[:, ::-1] for im in imgs]; x = None if x is None else cw - 1 - x
            a, b = random.uniform(0.75, 1.25), random.uniform(-25, 25)
            imgs = [np.clip(im.astype(np.float32) * a + b, 0, 255) for im in imgs]
        hh, ww = imgs[0].shape[:2]
        inp = np.concatenate([np.asarray(im, np.float32) for im in imgs], 2).transpose(2, 0, 1) / 255.0
        return torch.from_numpy(np.ascontiguousarray(inp)), torch.from_numpy(D.heatmap(x, y, ww, hh))[None], i


def evaluate(model, ds, dev):
    """Per sample (x, y in the video's own pixels, score).  Frames are decoded by DataLoader workers, batches of 4
    from one video at a time (sizes differ between videos)."""
    model.eval(); res = [None] * len(ds); by = {}
    for i, s in enumerate(ds.s):
        by.setdefault(s['vid'], []).append(i)
    batches = [idx[k:k + 4] for idx in by.values() for k in range(0, len(idx), 4)]
    dl = torch.utils.data.DataLoader(ds, batch_sampler=batches, num_workers=min(12, os.cpu_count() or 4))
    with torch.no_grad(), torch.autocast(dev.type, enabled=dev.type == 'cuda'):
        for inp, _, ii in dl:
            for i, (x, y, sc) in zip(ii.tolist(), peak(model(inp.to(dev))).tolist()):
                s = ds.s[i]; res[i] = (x / s['sx'], y / s['sy'], sc)
    return res


def ok_list(S, P, thr):
    out = []
    for s, (x, y, sc) in zip(S, P):
        out.append(sc < thr if s['x'] is None else (sc >= thr and math.hypot(x - s['x'], y - s['y']) <= s['hit']))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--labels', required=True); ap.add_argument('--videos', required=True, nargs='+'); ap.add_argument('--out', default='run_multi')
    ap.add_argument('--epochs', type=int, default=30); ap.add_argument('--bs', type=int, default=16); ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--per-video', type=int, default=2500, help='training samples drawn from each video per epoch')
    ap.add_argument('--trust', default='human,reviewed,none', help='which label kinds to train on (validation always uses all)')
    ap.add_argument('--long', type=int, default=960, help='long side in px after resize; 0 = native size')
    ap.add_argument('--offs', default='-2,0,2', help='frame offsets stacked as input, e.g. -2,-1,0,1,2')
    ap.add_argument('--crop', default='512,384', help='training crop W,H')
    ap.add_argument('--eval-every', type=int, default=1, help='score the validation set every N epochs (and the last)')
    ap.add_argument('--smoke', action='store_true'); ap.add_argument('--max-hours', type=float, default=8.0)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    global LONG, CROP, OFFS
    LONG, CROP, OFFS = a.long, tuple(int(v) for v in a.crop.split(',')), tuple(int(v) for v in a.offs.split(','))
    json.dump(dict(long=LONG, crop=CROP, offs=OFFS), open(os.path.join(a.out, 'config.json'), 'w'))
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu'); log('device', dev)
    meta = {r['video_id']: r for r in csv.DictReader(open(os.path.join(os.path.dirname(os.path.abspath(a.labels)), 'videos.csv')))}
    paths = {}
    for vid, m in meta.items():
        hits = [p for d in a.videos for p in glob.glob(os.path.join(d, '**', m['file']), recursive=True)]
        if hits:
            paths[vid] = hits[0]
        else:
            log(f'WARNING: {m["file"]} not found, {vid} is left out')
    S = []
    for r in csv.DictReader(open(a.labels)):
        vid = r['video_id']
        if vid not in paths or (vid == 'hbs_match' and not in_play(float(r['t']))):
            continue
        m = meta[vid]; (W, H), sc = size_for(int(m['width']), int(m['height'])); fr = int(r['frame'])
        mo = max(abs(o) for o in OFFS)
        if vid == 'anlys_actions' and not mo <= fr % 41 <= 40 - mo:      # a neighbour frame would be another action
            continue
        has = r['ball'] == '1'
        hit = max(D.HIT_PX, 0.5 * max(float(r['w'] or 0), float(r['h'] or 0)))     # big ball: half its size
        S.append(dict(vid=vid, frame=fr, x=float(r['x']) if has else None, y=float(r['y']) if has else None, trust=r['trust'],
                      split=r['split'], sx=W / int(m['width']), sy=H / int(m['height']), hit=hit, wh=(W, H)))
    keep = set(a.trust.split(','))
    train = [s for s in S if s['split'] == 'train' and s['trust'] in keep]; val = [s for s in S if s['split'] == 'val']
    if a.smoke:
        pick = lambda L: [s for v in paths for s in [x for x in L if x['vid'] == v][:12]]
        train, val, a.epochs, a.per_video = pick(train), pick(val), 1, 12
    else:                                              # validation: at most 600 frames per video, spread evenly
        val = [s for v in paths for s in (lambda L: L[::max(1, len(L) // 600)])([x for x in val if x['vid'] == v])]
    for v in paths:
        log(f'{v}: train {sum(s["vid"] == v for s in train)}  val {sum(s["vid"] == v for s in val)}  -> {size_for(int(meta[v]["width"]), int(meta[v]["height"]))[0]}')
    caches = {}
    for v, p in paths.items():
        t0 = time.time(); L = [s for s in train + val if s['vid'] == v]
        caches[v] = read_frames(p, [s['frame'] + o for s in L for o in OFFS], L[0]['wh']) if L else {}
        log(f'{v}: {len(caches[v])} frames in {time.time() - t0:.0f} s, {sum(map(len, caches[v].values())) / 1e9:.2f} GB')
    ds_tr, ds_va = Set(train, caches, True), Set(val, caches, False); V = ds_va.s
    nv = {v: sum(s['vid'] == v for s in ds_tr.s) for v in paths}
    wts = [(3.0 if s['trust'] == 'human' else 1.0) / max(1, nv[s['vid']]) for s in ds_tr.s]
    hw = {v: sum(w for w, s in zip(wts, ds_tr.s) if s['vid'] == v) for v in paths}
    wts = [w / hw[s['vid']] for w, s in zip(wts, ds_tr.s)]                       # every video: same total weight
    n_ep = a.per_video * sum(1 for v in paths if nv[v])
    sampler = torch.utils.data.WeightedRandomSampler(wts, n_ep, replacement=True)
    dl = torch.utils.data.DataLoader(ds_tr, batch_size=a.bs, sampler=sampler, num_workers=min(12, os.cpu_count() or 4), drop_last=n_ep > a.bs, persistent_workers=True)
    model = TrackNetLite(cin=3 * len(OFFS)).to(dev); opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * max(1, len(dl)); warm = min(300, steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1, (i + 1) / max(1, warm)) * 0.5 * (1 + math.cos(math.pi * min(1, i / steps))))
    scaler = torch.amp.GradScaler(enabled=dev.type == 'cuda'); best, rows, t_start = -1, [], time.time()
    for ep in range(1, a.epochs + 1):
        model.train(); tl = tn = 0; t0 = time.time()
        for inp, hm, _ in dl:
            inp, hm = inp.to(dev, non_blocking=True), hm.to(dev, non_blocking=True)
            with torch.autocast(dev.type, enabled=dev.type == 'cuda'):
                out = model(inp)
            loss = focal_loss(out, hm); opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tl += loss.item() * len(inp); tn += len(inp)
        last = ep == a.epochs or (time.time() - t_start) / 3600 > a.max_hours
        if ep % a.eval_every and not last:
            log(f'epoch {ep}/{a.epochs} loss {tl / max(tn, 1):.4f}  ({time.time() - t0:.0f} s)')
            torch.save(dict(model=model.state_dict(), epoch=ep, best=best, rows=rows), os.path.join(a.out, 'last.pt'))
            continue
        P = evaluate(model, ds_va, dev); ok = ok_list(V, P, 0.1)                 # 0.1: the per-epoch score counts low-confidence hits
        per = {v: float(np.mean([o for o, s in zip(ok, V) if s['vid'] == v] or [0])) for v in paths}
        mean = float(np.mean(list(per.values())))                                 # mean over videos, not over frames
        rows.append(dict(epoch=ep, train_loss=round(tl / max(tn, 1), 4), mean_acc=round(mean, 4), **{v: round(per[v], 4) for v in paths}))
        log(f'epoch {ep}/{a.epochs} loss {tl / max(tn, 1):.4f}  mean {mean:.3f}  ' + '  '.join(f'{v} {per[v]:.3f}' for v in paths) + f'  ({time.time() - t0:.0f} s)')
        if mean > best:
            best = mean; torch.save(model.state_dict(), os.path.join(a.out, 'best.pt'))
        torch.save(dict(model=model.state_dict(), epoch=ep, best=best, rows=rows), os.path.join(a.out, 'last.pt'))
        if (time.time() - t_start) / 3600 > a.max_hours:
            log('time limit reached'); break
    with open(os.path.join(a.out, 'log.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, rows[0].keys()); w.writeheader(); w.writerows(rows)
    model.load_state_dict(torch.load(os.path.join(a.out, 'best.pt'), map_location=dev)); P = evaluate(model, ds_va, dev)
    thr = max(np.arange(0.1, 0.95, 0.05), key=lambda th: np.mean(ok_list(V, P, th))); ok = ok_list(V, P, thr)
    lines = [f'one network, {len(paths)} videos; validation = split "val"; hit = within max(18 px, half the ball) of the label; threshold {thr:.2f}', '']
    for v in paths:
        I = [i for i, s in enumerate(V) if s['vid'] == v]
        for name, J in (('all', I), ('human-clicked', [i for i in I if V[i]['trust'] == 'human']), ('no-ball', [i for i in I if V[i]['x'] is None])):
            if J:
                lines.append(f'{v:18s} {name:14s} {np.mean([ok[i] for i in J]):6.1%}  ({len(J)} frames)')
    open(os.path.join(a.out, 'report.txt'), 'w').write('\n'.join(lines) + '\n'); log('\n' + '\n'.join(lines))
    with open(os.path.join(a.out, 'val_pred.csv'), 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['video_id', 'frame', 'trust', 'label_x', 'label_y', 'model_x', 'model_y', 'score', 'ok'])
        for s, (x, y, sc), o in zip(V, P, ok):
            w.writerow([s['vid'], s['frame'], s['trust'], s['x'], s['y'], round(x, 1), round(y, 1), round(sc, 3), int(o)])
    vd = os.path.join(a.out, 'val_vis'); os.makedirs(vd, exist_ok=True)
    for v in paths:
        bad = sorted([i for i, s in enumerate(V) if s['vid'] == v], key=lambda i: (ok[i], -P[i][2]))[:15]
        for i in bad:
            s = V[i]; x, y, sc = P[i]; img = cv2.imdecode(np.frombuffer(caches[v][s['frame']], np.uint8), cv2.IMREAD_COLOR)
            if s['x'] is not None:
                cv2.circle(img, (int(s['x'] * s['sx']), int(s['y'] * s['sy'])), 12, (0, 220, 0), 2)
            cv2.circle(img, (int(x * s['sx']), int(y * s['sy'])), 8, (0, 140, 255), 2)
            cv2.putText(img, f'{sc:.2f} {"OK" if ok[i] else "WRONG"}', (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.imwrite(os.path.join(vd, f'{v}_{s["frame"]}.jpg'), img)
    log('done')


if __name__ == '__main__':
    main()
