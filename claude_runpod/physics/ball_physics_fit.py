#!/usr/bin/env python3
"""Ball in 3D from one camera: cut the track into pieces between touches and fit physics to each piece.

  python claude_runpod/physics/ball_physics_fit.py [--seqs 1,2] [--out claude_runpod/physics/out]

Input: the hand-labelled ball pixels of round 5 (results/ball_models/ball_seq_labels.csv) and the per-frame
homography (results/full_match/detections_ballA.pkl.gz).
Each piece is one of
  roll    on the grass (centre at z = R_BALL), position = quadratic in time (rolling slows it down)
  flight  in the air: p(t) = p0 + v0 t + g t^2 / 2 (gravity only; drag is small over < 2 s)
Pieces are found by dynamic programming: total pixel error + PENALTY per piece, so a new piece (a touch) is only
added when it explains the pixels clearly better.  A flight's start/end where the height is ~0 is a bounce or a
kick from the grass; where it is above ~0.5 m it is a touch in the air (head, chest, ...).
Gravity makes one camera enough: among all 3D paths that land on the same pixels only one falls at 9.81 m/s^2.

Output per segment: <out>/seg<n>_fit.csv (t, pixels, X, Y, Z, piece, model, label height) and
<out>/seg<n>_height.png, plus the agreement with the hand height labels printed and in <out>/summary.txt.
"""
import argparse, csv, math, os, sys
import numpy as np
from scipy.optimize import least_squares

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
import analyze_events as ae
import camera as cam

G = np.array([0, 0, -9.81]); R_BALL = 0.11
PENALTY = 400.0          # px^2: price of one more piece (= one more touch)
MIN_PTS = 4              # a piece needs at least this many frames
W_CONT = 20.0            # px of penalty per metre of gap between two pieces at a touch
MIN_FLIGHT = 6           # a flight: 6 unknowns, so at least 6 frames (12 equations) to pin its depth
HUBER = 8.0              # px: beyond this a pixel counts linearly (a wrong click does not break a piece)
AIR_M = 0.5              # m: ball centre above R_BALL + this = 'air' when compared with the labels
V_MAX, Z_MAX = 38.0, 25.0  # m/s, m: fastest kick and highest ball we accept
V_ROLL, A_ROLL = 30.0, 4.0  # m/s, m/s^2: fastest roll; strongest slowing down on the grass


def rows_for(P, q, t, model, t0):
    """Linear equations for one observation: x*(P3.X) - P1.X = 0, y*(P3.X) - P2.X = 0, X = p(t).
    Unknowns: flight (p0, v0) 6; roll (x0, y0, vx, vy, ax, ay) 6."""
    dt = t - t0
    if model == 'flight':
        J = np.hstack([np.eye(3), dt * np.eye(3)]); c = 0.5 * G * dt * dt
    else:
        J = np.zeros((3, 6)); J[0, [0, 2, 4]] = [1, dt, 0.5 * dt * dt]; J[1, [1, 3, 5]] = [1, dt, 0.5 * dt * dt]
        c = np.array([0, 0, R_BALL])
    A, b = [], []
    for k, coord in enumerate(q):
        a = coord * P[2, :3] - P[k, :3]
        A.append(a @ J); b.append(-(a @ c) - (coord * P[2, 3] - P[k, 3]))
    return A, b


def pos(theta, t, model, t0):
    dt = np.asarray(t) - t0
    if model == 'flight':
        return theta[:3] + np.outer(dt, theta[3:6]) + 0.5 * np.outer(dt * dt, G)
    x = theta[0] + theta[2] * dt + 0.5 * theta[4] * dt * dt; y = theta[1] + theta[3] * dt + 0.5 * theta[5] * dt * dt
    return np.stack([x, y, np.full_like(dt, R_BALL)], 1)


def fit_piece(obs, i, j, model, refine=False):
    """obs[i:j] -> (cost px^2 after Huber, theta).  Linear solve, optional pixel least squares refine."""
    seg = obs[i:j]; t0 = seg[0]['t']; A, b = [], []
    for o in seg:
        w = 1.0 / max(abs(o['P'][2] @ np.append(o['Xg'], 1)), 1e-6)     # rough depth normalisation
        a, bb = rows_for(o['P'], o['q'], o['t'], model, t0); A += [w * r for r in a]; b += [w * v for v in bb]
    theta = np.linalg.lstsq(np.array(A), np.array(b), rcond=None)[0]

    def res(th):
        X = pos(th, [o['t'] for o in seg], model, t0)
        return np.concatenate([cam.project(o['P'], X[k])[0] - o['q'] for k, o in enumerate(seg)])
    if refine:                                   # pixels + the physics limits, so the refine cannot run off
        th2 = least_squares(lambda th: np.append(res(th), math.sqrt(implausible(th, seg, model, t0))), theta,
                            loss='huber', f_scale=HUBER).x
        if implausible(th2, seg, model, t0) <= implausible(theta, seg, model, t0) + 1:
            theta = th2
    r = res(theta).reshape(-1, 2); e = np.hypot(r[:, 0], r[:, 1])
    cost = float(np.sum(np.where(e <= HUBER, e * e, 2 * HUBER * e - HUBER * HUBER)))
    return cost + implausible(theta, seg, model, t0), theta


def implausible(theta, seg, model, t0):
    """Penalty (px^2) for physics that a real ball cannot do: what the pixels alone cannot rule out."""
    T = np.array([o['t'] for o in seg]); X = pos(theta, T, model, t0); dt = T - t0
    if model == 'flight':
        v = np.linalg.norm(theta[3:6] + np.outer(dt, G), axis=1).max()
        return (1e4 * max(0.0, -0.3 - X[:, 2].min()) + 50 * max(0.0, v - V_MAX) ** 2
                + 50 * max(0.0, X[:, 2].max() - Z_MAX) ** 2)
    vx = theta[2] + theta[4] * dt; vy = theta[3] + theta[5] * dt
    v = np.hypot(vx, vy).max(); acc = math.hypot(theta[4], theta[5])
    return 50 * max(0.0, v - V_ROLL) ** 2 + 50 * max(0.0, acc - A_ROLL) ** 2


def joint(obs, pieces):
    """All pieces together: pixels + physics limits + continuity (a touch changes the velocity, never the
    position: at each boundary the two pieces must meet, W_CONT px per metre of gap)."""
    th0 = [fit_piece(obs, i, j, m, refine=True)[1] for i, j, m in pieces]
    sizes = [len(t) for t in th0]; cut = np.cumsum([0] + sizes)

    def res(x):
        out = []
        for k, (i, j, m) in enumerate(pieces):
            th = x[cut[k]:cut[k + 1]]; seg = obs[i:j]; t0 = seg[0]['t']
            X = pos(th, [o['t'] for o in seg], m, t0)
            out.append(np.concatenate([cam.project(o['P'], X[n])[0] - o['q'] for n, o in enumerate(seg)]))
            out.append([math.sqrt(implausible(th, seg, m, t0))])
            if k + 1 < len(pieces):
                i2, j2, m2 = pieces[k + 1]; tb = 0.5 * (obs[j - 1]['t'] + obs[i2]['t'])
                gap = obs[i2]['t'] - obs[j - 1]['t']
                if gap < 0.35:                   # consecutive frames: the ball cannot teleport
                    a_ = pos(th, [tb], m, t0)[0]; b_ = pos(x[cut[k + 1]:cut[k + 2]], [tb], m2, obs[i2]['t'])[0]
                    out.append(W_CONT * (a_ - b_))
        return np.concatenate([np.ravel(o) for o in out])
    x = least_squares(res, np.concatenate(th0), loss='huber', f_scale=HUBER, max_nfev=4000).x
    return [x[cut[k]:cut[k + 1]] for k in range(len(pieces))]


def segment(obs):
    n = len(obs); best = [0.0] + [math.inf] * n; prev = [None] * (n + 1)
    for j in range(MIN_PTS, n + 1):
        for i in range(0, j - MIN_PTS + 1):
            if best[i] == math.inf or obs[j - 1]['t'] - obs[i]['t'] > 4.0:
                continue
            for model in ('roll', 'flight'):
                if model == 'flight' and j - i < MIN_FLIGHT:
                    continue
                c, _ = fit_piece(obs, i, j, model)
                v = best[i] + c + PENALTY
                if v < best[j]:
                    best[j], prev[j] = v, (i, model)
    pieces, j = [], n
    while j > 0:
        i, model = prev[j]; pieces.append((i, j, model)); j = i
    return pieces[::-1]


def load_obs(seq, F):
    R = [r for r in csv.DictReader(open(os.path.join(ROOT, 'results/ball_models/ball_seq_labels.csv')))
         if r['round'] == '5' and r['seq'] == str(seq) and r['x']]
    obs = []
    for r in sorted(R, key=lambda r: float(r['t'])):
        f = F.get(round(float(r['t']), 3))
        H = f and f['views'].get(f['goal'])
        if H is None:
            continue
        fo = cam.focal(np.linalg.inv(H))
        P, K, Rm, tv, C = cam.camera(H, fo)
        q = np.array([float(r['x']), float(r['y'])])
        Xg = np.array([*cam_ground(H, q), R_BALL])
        obs.append(dict(t=float(r['t']), q=q, P=P, C=C, Xg=Xg, label=r['height'], frame=int(r['frame'])))
    return obs


def cam_ground(H, q):
    v = H @ np.array([q[0], q[1], 1.0]); return v[:2] / v[2]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seqs', default='1,2'); ap.add_argument('--out', default=os.path.join(HERE, 'out'))
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    d = ae.load(os.path.join(ROOT, 'results/full_match/detections_ballA.pkl.gz'))
    F = {round(f['t'], 3): f for f in d['frames']}
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    summ = []
    for seq in [int(s) for s in a.seqs.split(',')]:
        obs = load_obs(seq, F)
        pieces = segment(obs)
        rows, conf = [], {}
        thetas = joint(obs, pieces)
        for pi, ((i, j, model), th) in enumerate(zip(pieces, thetas)):
            ts = [o['t'] for o in obs[i:j]]; X = pos(th, ts, model, obs[i]['t'])
            for o, x in zip(obs[i:j], X):
                pr = cam.project(o['P'], x)[0]
                rows.append(dict(t=o['t'], frame=o['frame'], x=o['q'][0], y=o['q'][1], X=x[0], Y=x[1], Z=x[2],
                                 piece=pi, model=model, err_px=float(np.hypot(*(pr - o['q']))), label=o['label']))
            v0 = th[3:6] if model == 'flight' else np.array([th[2], th[3], 0])
            summ.append(f'seg {seq} piece {pi}: {model:6s} {obs[i]["t"]:.1f}-{obs[j - 1]["t"]:.1f}s  '
                        f'{j - i:3d} frames  start speed {np.linalg.norm(v0):4.1f} m/s  max Z {X[:, 2].max():4.1f} m  '
                        f'rms {math.sqrt(np.mean([r["err_px"] ** 2 for r in rows[-(j - i):]])):.1f} px')
        for r in rows:
            pred = 'air' if r['Z'] > R_BALL + AIR_M else 'ground'
            conf[(r['label'] or '-', pred)] = conf.get((r['label'] or '-', pred), 0) + 1
        with open(os.path.join(a.out, f'seg{seq}_fit.csv'), 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader()
            w.writerows({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()} for r in rows)
        ok = conf.get(('ground', 'ground'), 0) + conf.get(('air', 'air'), 0)
        tot = sum(v for (l, _), v in conf.items() if l in ('ground', 'air'))
        summ.append(f'seg {seq}: {len(pieces)} pieces, {len(rows)} frames.  label vs physics (air = centre > '
                    f'{R_BALL + AIR_M:.2f} m): ' + ', '.join(f'{l}->{p} {v}' for (l, p), v in sorted(conf.items()))
                    + f'  | agree on ground/air labels: {ok}/{tot} = {100 * ok / max(tot, 1):.0f}%')
        fig, ax = plt.subplots(figsize=(12, 3.6))
        T = np.array([r['t'] for r in rows]); Z = np.array([r['Z'] for r in rows])
        col = {'ground': '#2ca02c', 'air': '#ff7f0e', 'unsure': '#999999'}
        for p in range(len(pieces)):
            m = np.array([r['piece'] == p for r in rows]); ax.plot(T[m], Z[m], '-', color='#1f3b73', lw=2)
        ax.scatter(T, Z, c=[col.get(r['label'], '#999') for r in rows], s=14, zorder=3)
        for i, j, model in pieces[1:]:
            ax.axvline(obs[i]['t'], color='#d62728', lw=0.8, ls='--')
        ax.set_xlabel('video time (s)'); ax.set_ylabel('ball centre height (m)')
        ax.set_title(f'segment {seq}: fitted height; dots = your label (green ground, orange air, grey unsure); '
                     f'red dashes = touches found')
        ax.set_ylim(bottom=-0.5); fig.tight_layout(); fig.savefig(os.path.join(a.out, f'seg{seq}_height.png'), dpi=110)
        plt.close(fig)
    open(os.path.join(a.out, 'summary.txt'), 'w').write('\n'.join(summ) + '\n')
    print('\n'.join(summ))


if __name__ == '__main__':
    main()
