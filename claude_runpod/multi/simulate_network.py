#!/usr/bin/env python3
"""Show what goes into the ball network and what comes out, on one real sample (CPU, a few minutes).

  python claude_runpod/multi/simulate_network.py --labels ball_labels_all.csv --video main_camera_clean_v2.mp4 \
      --video-id fotevolley_final --out sim.png

Draws: the 3 input frames, the target heatmap (from the hand/reviewed label), the output of the network before
any training, and the output after a short training on 40 frames of the same rally.  The trained output is on a
frame the network trained on, so it shows the mechanism, not how good the network will be on new video.
"""
import argparse, csv, os, sys, time
import cv2, numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'ballnet'))
import data as D
from model import TrackNetLite, focal_loss, peak

ap = argparse.ArgumentParser(); ap.add_argument('--labels', required=True); ap.add_argument('--video', required=True)
ap.add_argument('--video-id', default='fotevolley_final'); ap.add_argument('--out', default='sim.png')
ap.add_argument('--start', type=int, default=9200); ap.add_argument('--steps', type=int, default=150)
a = ap.parse_args(); torch.manual_seed(0)
W, H = 640, 360 + 8                                       # small, so the CPU manages
R = [r for r in csv.DictReader(open(a.labels)) if r['video_id'] == a.video_id and r['ball'] == '1' and int(r['frame']) >= a.start][:40]
cap = cv2.VideoCapture(a.video); fr = {}
f0, f1 = int(R[0]['frame']) - 2, int(R[-1]['frame']) + 2
cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
for f in range(f0, f1 + 1):
    ok, im = cap.read(); fr[f] = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)
sx, sy = W / cap.get(3), H / cap.get(4)
X, Y, used = [], [], []
for r in R:
    f = int(r['frame'])
    if all(f + o in fr for o in D.OFFS):
        X.append(np.concatenate([fr[f + o] for o in D.OFFS], 2).transpose(2, 0, 1).astype(np.float32) / 255)
        Y.append(D.heatmap(float(r['x']) * sx, float(r['y']) * sy, W, H)[None]); used.append(r)
X, Y = torch.from_numpy(np.stack(X)), torch.from_numpy(np.stack(Y)); k = len(used) // 2
m = TrackNetLite(); m.eval()
print('input tensor', tuple(X[k:k + 1].shape), ' parameters %.2f M' % (sum(p.numel() for p in m.parameters()) / 1e6))
shapes = []
hooks = [getattr(m, n).register_forward_hook(lambda mod, i, o, n=n: shapes.append((n, tuple(o.shape)))) for n in ('e1', 'e2', 'e3', 'e4', 'd3', 'd2', 'd1', 'head')]
with torch.no_grad():
    before = torch.sigmoid(m(X[k:k + 1]))[0, 0].numpy()
for h in hooks:
    h.remove()
for n, s in shapes:
    print(f'  {n:5s} -> {s}')
m.train(); opt = torch.optim.Adam(m.parameters(), 2e-3); t0 = time.time(); losses = []
for it in range(a.steps):
    idx = torch.randint(0, len(X), (6,)); loss = focal_loss(m(X[idx]), Y[idx]); opt.zero_grad(); loss.backward(); opt.step(); losses.append(loss.item())
    if it % 25 == 0:
        print(f'step {it} loss {loss.item():.3f} ({time.time() - t0:.0f} s)', flush=True)
m.eval()
with torch.no_grad():
    out = m(X[k:k + 1]); after = torch.sigmoid(out)[0, 0].numpy(); px, py, sc = peak(out)[0].tolist()
r = used[k]; lx, ly = float(r['x']) * sx, float(r['y']) * sy
print(f'label ({lx:.0f},{ly:.0f})  network peak ({px:.0f},{py:.0f}) score {sc:.2f}  distance {np.hypot(px - lx, py - ly):.1f} px; loss {losses[0]:.1f} -> {np.mean(losses[-10:]):.3f}')

import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig, ax = plt.subplots(2, 4, figsize=(20, 6.6))
f = int(r['frame'])
for j, o in enumerate(D.OFFS):
    ax[0, j].imshow(fr[f + o][..., ::-1]); ax[0, j].set_title(f'INPUT {j + 1}/3: frame t{o:+d}' if o else 'INPUT 2/3: frame t')
ax[0, 3].plot(losses); ax[0, 3].set_yscale('log'); ax[0, 3].set_title('loss while training (backpropagation)'); ax[0, 3].set_xlabel('step')
ax[1, 0].imshow(Y[k, 0], cmap='hot'); ax[1, 0].set_title('TARGET heatmap (from the label)')
ax[1, 1].imshow(before, cmap='hot', vmin=0, vmax=max(0.05, before.max())); ax[1, 1].set_title(f'OUTPUT before training (max {before.max():.3f})')
ax[1, 2].imshow(after, cmap='hot', vmin=0, vmax=1); ax[1, 2].set_title(f'OUTPUT after {a.steps} steps (max {after.max():.2f})')
im = fr[f][..., ::-1].copy(); ax[1, 3].imshow(im); ax[1, 3].scatter([lx], [ly], s=260, facecolors='none', edgecolors='lime', lw=2, label='label')
ax[1, 3].scatter([px], [py], s=60, c='orange', marker='x', lw=2, label=f'network peak ({sc:.2f})'); ax[1, 3].legend(loc='lower right'); ax[1, 3].set_title('RESULT: argmax of the heatmap = ball position')
for q in ax.ravel():
    if q is not ax[0, 3]:
        q.set_xticks([]); q.set_yticks([])
fig.tight_layout(); fig.savefig(a.out, dpi=85); print('wrote', a.out)
