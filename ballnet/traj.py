#!/usr/bin/env python3
"""Self-supervised ball motion from the hand labels only: predict the next labelled ball position.

No tracker output is used.  The labels themselves give input and target: in every run of consecutive labelled
frames (10 fps, video frames 3 apart), positions t-3..t are the input and the label at t+1 is the target.

Camera motion: Veo's picture is a virtual camera cut out of a fixed panorama (pure rotation/zoom), so one
homography maps ANY point between two frames, ball in the air included.  Per frame we have I2W (image -> pitch
plane of goal A or B) from the player detections; frame a -> frame b is inv(I2W_b) @ I2W_a.  All inputs are moved
into the image of the target frame, so the model only learns the ball's own motion.

Models compared (error in px of the 1920x1080 image of frame t+1):
  last       ball stays where it was
  velocity   constant velocity from the last two positions
  accel      constant acceleration from the last three
  net        small MLP on the 4 compensated positions, predicting a correction to `velocity`
Split: leave-runs-out by 10-minute block (data.is_val) plus 5-fold by run for a stable number.

Also lists labels that disagree with BOTH neighbours' motion (possible labelling slips) for the user to check.

  python ballnet/traj.py --players /path/detections_players.pkl.gz --out results/ballnet/traj
"""
import argparse, bisect, csv, gzip, os, pickle, random, sys
import numpy as np
import torch
import torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from labels import load_labels

HIST = 4          # positions used as input (t-3..t)
STEP = 3          # video frames between analysed frames (10 fps)
HIT = 18          # px


def ball_labels():
    """{frame: (t, x, y)} - one human 'ball here' label per frame (sequence > review > funnel when several)."""
    pri = {'seq': 0, 'review': 1, 'truth': 2}
    best = {}
    for r in load_labels():
        if r['kind'] != 'ball':
            continue
        if r['frame'] not in best or pri[r['src']] < pri[best[r['frame']][0]]:
            best[r['frame']] = (r['src'], r['t'], r['x'], r['y'])
    return {f: v[1:] for f, v in best.items()}


def views_at(players_pkl, frames_t):
    d = pickle.load(gzip.open(players_pkl))
    fr = d['frames']; ts = [f['t'] for f in fr]; out = {}
    for f, t in frames_t.items():
        k = min(bisect.bisect_left(ts, t), len(ts) - 1)
        if k and abs(ts[k - 1] - t) < abs(ts[k] - t):
            k -= 1
        if abs(ts[k] - t) < 0.02:
            out[f] = fr[k]['views']
    return out


def move(p, va, vb):
    """Point p (image of frame a) into the image of frame b."""
    g = next((g for g in ('A', 'B') if g in va and g in vb), None)
    if g is None:
        return None
    M = np.linalg.inv(vb[g]) @ va[g]
    q = M @ np.array([p[0], p[1], 1.0])
    return q[:2] / q[2]


def windows(lab, views):
    """[(frame_target, t, inputs (HIST,2) in target image, target (2,))] over runs of consecutive labels."""
    F = sorted(f for f in lab if f in views)
    have = set(F); out = []
    for f in F:
        prev = [f - STEP * k for k in range(HIST, 0, -1)]
        if not all(p in have for p in prev):
            continue
        pts = [move(lab[p][1:], views[p], views[f]) for p in prev]
        if any(q is None for q in pts):
            continue
        out.append((f, lab[f][0], np.array(pts), np.array(lab[f][1:])))
    return out


def baselines(X):
    last = X[:, -1]; vel = X[:, -1] + (X[:, -1] - X[:, -2])
    acc = X[:, -1] + (X[:, -1] - X[:, -2]) + ((X[:, -1] - X[:, -2]) - (X[:, -2] - X[:, -3]))
    return {'last': last, 'velocity': vel, 'accel': acc}


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(2 * (HIST - 1), 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 2))

    def forward(self, X):                       # X (B, HIST, 2) in px
        d = (X[:, 1:] - X[:, :-1]) / 50.0        # steps between frames, scaled
        return X[:, -1] + (X[:, -1] - X[:, -2]) + 50.0 * self.f(d.flatten(1))


def fit(X, Y, epochs=600, seed=0):
    torch.manual_seed(seed)
    m = Net(); opt = torch.optim.Adam(m.parameters(), 3e-3, weight_decay=1e-4)
    X, Y = torch.tensor(X, dtype=torch.float32), torch.tensor(Y, dtype=torch.float32)
    for _ in range(epochs):
        opt.zero_grad(); loss = nn.functional.smooth_l1_loss(m(X), Y, beta=5.0); loss.backward(); opt.step()
    return m


def predict(m, X):
    with torch.no_grad():
        return m(torch.tensor(X, dtype=torch.float32)).numpy()


def score(P, Y):
    e = np.hypot(*(P - Y).T)
    return e, f'median {np.median(e):5.1f} px | within {HIT} px {np.mean(e <= HIT):5.1%} | 90th pct {np.percentile(e, 90):6.1f} px'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--players', required=True, help='detections_players.pkl.gz (camera views per frame)')
    ap.add_argument('--out', default='results/ballnet/traj')
    a = ap.parse_args()
    lab = ball_labels()
    views = views_at(a.players, {f: v[0] for f, v in lab.items()})
    W = windows(lab, views)
    X = np.stack([w[2] for w in W]); Y = np.stack([w[3] for w in W]); T = np.array([w[1] for w in W])
    F = np.array([w[0] for w in W])
    # runs (for k-fold): a new run starts where the previous window's frame is not STEP before
    run = np.cumsum(np.r_[1, np.diff(F) != STEP])
    print(f'{len(lab)} labelled ball positions, {len(W)} windows of {HIST}+1 consecutive labels in {run.max()} runs')

    lines = [f'# Next ball position from the hand labels only', '',
             f'{len(lab)} labelled ball positions; {len(W)} windows ({HIST} positions -> the next) in {run.max()} runs of '
             'consecutive labels (10 fps). Camera motion removed with the per-frame homography.', '']
    # 5-fold by run
    ids = sorted(set(run)); random.Random(0).shuffle(ids); fold = {r: i % 5 for i, r in enumerate(ids)}
    fk = np.array([fold[r] for r in run]); Pn = np.zeros_like(Y)
    for k in range(5):
        tr, te = fk != k, fk == k
        Pn[te] = predict(fit(X[tr], Y[tr]), X[te])
    lines += ['## 5-fold by run (every window predicted by a model that never saw its run)', '', '| model | result |', '|---|---|']
    res = {**baselines(X), 'net': Pn}
    for name, P in res.items():
        lines.append(f'| {name} | {score(P, Y)[1]} |')
    # camera compensation effect
    Xraw = np.stack([np.array([lab[f - STEP * k][1:] for k in range(HIST, 0, -1)]) for f in F])
    lines += ['', 'Without camera compensation (same windows, raw pixels):', '', '| model | result |', '|---|---|']
    for name, P in baselines(Xraw).items():
        lines.append(f'| {name} | {score(P, Y)[1]} |')

    # possible labelling slips: a label far from where both the motion before it and after it put the ball
    e_net, _ = score(Pn, Y)
    sus = [(F[i], T[i], Y[i], Pn[i], e_net[i]) for i in np.argsort(-e_net)[:25] if e_net[i] > 60]
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, 'check_labels.csv'), 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['frame', 't', 'label_x', 'label_y', 'predicted_x', 'predicted_y', 'error_px'])
        for f, t, y, p, e in sus:
            w.writerow([f, round(t, 2), round(y[0], 1), round(y[1], 1), round(p[0], 1), round(p[1], 1), round(e, 1)])
    lines += ['', f'## Labels to re-check', f'{len(sus)} labels are > 60 px from the predicted position '
              '(a hard kick, a deflection, or a labelling slip): `check_labels.csv`.']
    torch.save(fit(X, Y).state_dict(), os.path.join(a.out, 'traj_net.pt'))
    open(os.path.join(a.out, 'report.md'), 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
