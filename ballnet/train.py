#!/usr/bin/env python3
"""Train TrackNet-lite on the game video and compare it with the current tracker on held-out human labels.

  python ballnet/train.py --video game.mp4 --out run1 [--epochs 30] [--smoke]

Writes to --out:
  best.pt          weights with the best validation score
  report.txt       model vs tracker on the SAME validation labels (human labels in the validation time blocks)
  log.csv          per epoch: train loss, val loss, val hit-rate
  curves.png       the same as a plot
  val_pred.csv     per validation label: label, model peak + score, tracker, hit or not
  val_vis/         the 30 worst validation frames: green = label, orange = model, blue = tracker
  preview/         a few training inputs with their target heatmap (to check the data is right)
"""
import argparse, csv, math, os, random, sys, time
import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D
from model import TrackNetLite, focal_loss, peak

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def evaluate(model, ds, dev, bs=4):
    """Per sample: (peak x, y in video px, score) on the whole frame, and the mean loss."""
    model.eval(); res = [None] * len(ds); tot = n = 0
    dl = torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=False, num_workers=2)
    with torch.no_grad(), torch.autocast(dev.type, enabled=dev.type == 'cuda'):
        for inp, hm, idx in dl:
            inp, hm = inp.to(dev), hm.to(dev)
            out = model(inp)
            tot += focal_loss(out, hm).item() * len(idx); n += len(idx)
            for k, (x, y, s) in zip(idx.tolist(), peak(out).tolist()):
                res[k] = (x * D.SX, y * D.SY, s)
    return res, tot / max(n, 1)


def score(samples, preds, thr):
    """Correct = ball labelled and the peak is >= thr and within HIT_PX; or no ball labelled and the peak < thr."""
    ok = []
    for s, (x, y, sc) in zip(samples, preds):
        if s['x'] is None:
            ok.append(sc < thr)
        else:
            ok.append(sc >= thr and math.hypot(x - s['x'], y - s['y']) <= D.HIT_PX)
    return ok


def tracker_ok(s):
    """None = no tracker position stored for this label (sequence labels): not part of the tracker baseline."""
    if s['tracker'] is None and s.get('src') == 'human' and str(s.get('name', '')).startswith('s') and 'f' in str(s.get('name', '')):
        return None
    if s['x'] is None:
        return s['tracker'] is None
    return s['tracker'] is not None and math.hypot(s['tracker'][0] - s['x'], s['tracker'][1] - s['y']) <= D.HIT_PX


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--video', required=True); ap.add_argument('--out', default='run1')
    ap.add_argument('--labels', default=os.path.join(ROOT, 'results/ball_models/ball_truth_labels.csv'))
    ap.add_argument('--pseudo', default=os.path.join(ROOT, 'results/ballnet/pseudo.csv'))
    ap.add_argument('--epochs', type=int, default=30); ap.add_argument('--bs', type=int, default=16)
    ap.add_argument('--lr', type=float, default=1e-3); ap.add_argument('--human-weight', type=int, default=3)
    ap.add_argument('--review', action='store_true', help='also train on ball_review/ball_review_labels.csv')
    ap.add_argument('--smoke', action='store_true', help='60 samples, 1 epoch: checks the whole path in minutes')
    ap.add_argument('--resume', help='last.pt of an earlier run: continue from its next epoch')
    ap.add_argument('--max-hours', type=float, default=11.0, help='stop cleanly (and still write the report) after this')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    log('device', dev, torch.cuda.get_device_name(0) if dev.type == 'cuda' else '')

    samples = D.load_samples(a.labels, a.pseudo, review=a.review)
    if a.smoke:
        hv = [s for s in samples if s['src'] == 'human' and D.is_val(s['t'])][:20]
        ht = [s for s in samples if s['src'] == 'human' and not D.is_val(s['t'])][:20]
        ps = [s for s in samples if s['src'] == 'pseudo' and not D.is_val(s['t'])][:20]
        samples, a.epochs = hv + ht + ps, 1
    train = [s for s in samples if not D.is_val(s['t'])]
    val = [s for s in samples if D.is_val(s['t'])]
    vh = [s for s in val if s['src'] == 'human']
    cnt = lambda L, src: sum(s['src'] == src for s in L)
    log(f'train: {cnt(train, "human")} human + {cnt(train, "pseudo")} pseudo | '
        f'val: {len(vh)} human ({sum(s["x"] is None for s in vh)} "no ball") + {cnt(val, "pseudo")} pseudo')

    t0 = time.time()
    cache = D.read_frames(a.video, [s['frame'] + o for s in samples for o in D.OFFS], log=log)
    log(f'frames read: {len(cache)} in {time.time() - t0:.0f} s, {sum(map(len, cache.values())) / 1e9:.2f} GB')

    tr_list = [s for s in train for _ in range(a.human_weight if s['src'] == 'human' else 1)]
    ds_tr = D.BallSet(tr_list, cache, train=True)
    ds_vh = D.BallSet(vh, cache, train=False)
    vh = ds_vh.s
    ds_vp = D.BallSet([s for s in val if s['src'] == 'pseudo'], cache, train=False)

    os.makedirs(os.path.join(a.out, 'preview'), exist_ok=True)
    for k in range(min(6, len(ds_tr))):
        inp, hm, _ = ds_tr[random.randrange(len(ds_tr))]
        img = (inp[3:6].numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
        over = img.copy(); over[..., 2] = np.maximum(over[..., 2], (hm[0].numpy() * 255).astype(np.uint8))
        cv2.imwrite(os.path.join(a.out, 'preview', f'{k}.jpg'), np.hstack([img, over]))

    model = TrackNetLite().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    dl = torch.utils.data.DataLoader(ds_tr, batch_size=a.bs, shuffle=True, num_workers=4, drop_last=len(ds_tr) > a.bs,
                                     persistent_workers=True)
    steps = a.epochs * max(1, len(dl)); warm = min(300, steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1, (i + 1) / max(1, warm)) * 0.5 * (1 + math.cos(math.pi * min(1, i / steps))))
    scaler = torch.amp.GradScaler(enabled=dev.type == 'cuda')
    best, rows, first = -1, [], 1
    if a.resume and os.path.exists(a.resume):
        ck = torch.load(a.resume, map_location=dev)
        model.load_state_dict(ck['model']); opt.load_state_dict(ck['opt']); sched.load_state_dict(ck['sched'])
        scaler.load_state_dict(ck['scaler']); best, rows, first = ck['best'], ck['rows'], ck['epoch'] + 1
        log(f'resumed from {a.resume}: epoch {ck["epoch"]}, best {best:.3f}')
    t_start = time.time()
    for ep in range(first, a.epochs + 1):
        model.train(); tl = tn = 0; t0 = time.time()
        for inp, hm, _ in dl:
            inp, hm = inp.to(dev, non_blocking=True), hm.to(dev, non_blocking=True)
            with torch.autocast(dev.type, enabled=dev.type == 'cuda'):
                out = model(inp)
            loss = focal_loss(out, hm)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tl += loss.item() * len(inp); tn += len(inp)
        preds, vloss = evaluate(model, ds_vh, dev)
        acc = np.mean(score(vh, preds, 0.5)) if vh else 0
        pp, _ = evaluate(model, ds_vp, dev) if len(ds_vp) else ([], 0)
        pacc = np.mean(score(ds_vp.s, pp, 0.5)) if pp else 0
        rows.append(dict(epoch=ep, train_loss=round(tl / max(tn, 1), 4), val_loss=round(vloss, 4),
                         val_human_acc=round(float(acc), 4), val_pseudo_acc=round(float(pacc), 4)))
        log(f'epoch {ep}/{a.epochs}  train {tl / max(tn, 1):.4f}  val {vloss:.4f}  human acc {acc:.3f}  '
            f'pseudo acc {pacc:.3f}  ({time.time() - t0:.0f} s)')
        if acc > best:
            best = float(acc); torch.save(model.state_dict(), os.path.join(a.out, 'best.pt'))
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), scaler=scaler.state_dict(),
                        epoch=ep, best=best, rows=rows), os.path.join(a.out, 'last.pt'))
        if (time.time() - t_start) / 3600 > a.max_hours:
            log(f'time limit {a.max_hours} h reached after epoch {ep}: writing the report now'); break
    with open(os.path.join(a.out, 'log.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, rows[0].keys()); w.writeheader(); w.writerows(rows)
    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 4)); e = [r['epoch'] for r in rows]
        ax[0].plot(e, [r['train_loss'] for r in rows], label='train'); ax[0].plot(e, [r['val_loss'] for r in rows], label='val')
        ax[0].set_title('loss'); ax[0].legend()
        ax[1].plot(e, [r['val_human_acc'] for r in rows], label='human labels'); ax[1].plot(e, [r['val_pseudo_acc'] for r in rows], label='pseudo')
        ax[1].set_title('validation accuracy (thr 0.5)'); ax[1].legend(); fig.tight_layout()
        fig.savefig(os.path.join(a.out, 'curves.png'), dpi=110)
    except Exception as ex:
        log('no plot:', ex)

    # final report with the best weights
    model.load_state_dict(torch.load(os.path.join(a.out, 'best.pt'), map_location=dev))
    preds, _ = evaluate(model, ds_vh, dev)
    trk = [tracker_ok(s) for s in vh]
    lines = [f'validation = human labels in 10-min blocks with (t // 600) % 5 == 4: {len(vh)} frames '
             f'({sum(s["x"] is None for s in vh)} with no game ball); hit = within {D.HIT_PX} px',
             f'train: {cnt(train, "human")} human labels (x{a.human_weight}) + {cnt(train, "pseudo")} pseudo-labels, '
             f'{a.epochs} epochs, input {D.W}x{D.H}, frames t{D.OFFS[0]:+d}/t/t{D.OFFS[2]:+d}', '',
             f'tracker (current, no labels as anchors): {np.mean([t for t in trk if t is not None] or [0]):.1%} '
             f'on the {sum(t is not None for t in trk)} frames that have a stored tracker position']
    best_thr = max(np.arange(0.1, 0.95, 0.05), key=lambda th: np.mean(score(vh, preds, th)))
    for th in (0.3, 0.5, 0.7, best_thr):
        ok = score(vh, preds, th)
        ball = [o for o, s in zip(ok, vh) if s['x'] is not None]; nob = [o for o, s in zip(ok, vh) if s['x'] is None]
        lines.append(f'model thr {th:.2f}{" (best)" if th == best_thr else ""}: {np.mean(ok):.1%}  '
                     f'(ball frames {np.mean(ball):.1%}, no-ball frames {np.mean(nob) if nob else float("nan"):.1%})')
    ok = score(vh, preds, best_thr)
    pr = [(o, t) for o, t in zip(ok, trk) if t is not None]          # only frames with a tracker baseline
    both = sum(o and t for o, t in pr); mo = sum(o and not t for o, t in pr); to = sum(t and not o for o, t in pr)
    lines += ['', f'both right {both}, only model right {mo}, only tracker right {to}, both wrong {len(pr) - both - mo - to} (of {len(pr)} with a tracker position)']
    open(os.path.join(a.out, 'report.txt'), 'w').write('\n'.join(lines) + '\n')
    log('\n' + '\n'.join(lines))

    with open(os.path.join(a.out, 'val_pred.csv'), 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['name', 't', 'frame', 'label_x', 'label_y', 'model_x', 'model_y', 'model_score',
                                        'tracker_x', 'tracker_y', 'model_ok', 'tracker_ok'])
        for s, (x, y, sc), o, t in zip(vh, preds, ok, trk):
            w.writerow([s['name'], s['t'], s['frame'], s['x'], s['y'], round(x, 1), round(y, 1), round(sc, 3),
                        *(s['tracker'] or ('', '')), int(o), '' if t is None else int(t)])
    vd = os.path.join(a.out, 'val_vis'); os.makedirs(vd, exist_ok=True)
    bad = sorted(range(len(vh)), key=lambda k: (ok[k], -preds[k][2]))[:30]
    for k in bad:
        s = vh[k]; x, y, sc = preds[k]
        img = cv2.imdecode(np.frombuffer(cache[s['frame']], np.uint8), cv2.IMREAD_COLOR)
        P = lambda u, v: (int(u / D.SX), int(v / D.SY))
        if s['x'] is not None:
            cv2.circle(img, P(s['x'], s['y']), 12, (0, 220, 0), 2)
        if s['tracker']:
            cv2.circle(img, P(*s['tracker']), 17, (255, 120, 0), 2)
        cv2.circle(img, P(x, y), 8, (0, 140, 255), 2)
        cv2.putText(img, f"{s['name'] or s['frame']}  model {sc:.2f} {'OK' if ok[k] else 'WRONG'}  tracker {'-' if trk[k] is None else 'OK' if trk[k] else 'WRONG'}",
                    (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imwrite(os.path.join(vd, f'{k:03d}_{s["frame"]}.jpg'), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    log('done')


if __name__ == '__main__':
    main()
