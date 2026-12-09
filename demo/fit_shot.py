"""Fit shot_physics to the labelled pixels of the shot and save the result (demo/clip_shot.pkl)."""
import csv, os, pickle, sys, time
import numpy as np
import demo_minimap as dm
import analyze_events as ae
import draw_assist_clips as dac
sys.path.insert(0, os.path.join(dm.ROOT, 'claude_runpod/physics'))
import camera as cam
import shot_physics as sp

OUT = os.path.join(dm.ROOT, 'demo', 'clip_shot.pkl')


def build(tr, t_a=936.1, t_b=940.45):
    rows = [r for r in csv.DictReader(open(dm.FIT))]
    obs = []
    for r in rows:
        t = float(r['t'])
        if not (t_a <= t <= t_b):
            continue
        st = dac.state_at(tr, t)
        if not st:
            continue
        H = np.linalg.inv(st['W2I']); f = cam.focal(st['W2I'])
        P = cam.camera(H, f)[0]
        obs.append(dict(t=t, q=np.array([float(r['x']), float(r['y'])]), P=P))
    # the ball on the grass just before the kick
    pre = [r for r in rows if 935.6 <= float(r['t']) <= 936.04]
    p_kick = (float(pre[-1]['X']), float(pre[-1]['Y']), sp.R)
    return obs, p_kick


def main():
    d = ae.load(dm.DET); d = dict(d, frames=[f for f in d['frames'] if 920 < f['t'] < 945])
    tr = dac.Track(d)
    obs, p_kick = build(tr)
    print(len(obs), 'observations; kick from', p_kick)
    sh = sp.ShotC(obs, p_kick, 940.45)
    #      t_c    u_c   phi   vin                  w           e    mu   e_g  mu_g  tk
    x0 = [937.0, -1.0, 0.9, 6.0, -16.0, -2.0, 0.0, 0.0, 0.0, 0.6, 0.4, 0.6, 0.5, 936.07]
    lo = [936.85, -3.66, 0.05, -15, -32, -12, -120, -120, -120, 0.3, 0.0, 0.3, 0.1, 935.98]
    hi = [937.20, 3.66, 1.50, 15, -6, 8, 120, 120, 120, 0.9, 0.9, 0.85, 1.0, 936.12]
    rng = np.random.default_rng(0)
    starts = [np.zeros(14)] + [np.concatenate([[rng.normal(0, .08), rng.normal(0, 1.5), rng.normal(0, .3)],
                                               rng.normal(0, 3, 3), np.zeros(3), rng.normal(0, .15, 2), np.zeros(3)])
                               for _ in range(7)]
    t = time.time(); r = sh.fit(x0, lo, hi, starts); print('fit', round(time.time() - t, 1), 's', r.message)
    S = sp.summary_c(sh)
    for k, v in S.items():
        if k not in ('sim', 'bar', 'ground'):
            print(k, np.round(v, 3) if isinstance(v, (float, np.ndarray)) else v)
    print('bar', S['bar'] and {k: np.round(v, 2) for k, v in S['bar'].items() if k != 'kind'})
    print('ground', [(round(e['t'], 2), np.round(e['p'], 2)) for e in S['ground']])
    pickle.dump(dict(kind='contact', x=sh.x, p_kick=p_kick, t_end=940.45, obs_t=[o['t'] for o in obs],
                     obs_q=[o['q'] for o in obs], obs_P=[o['P'] for o in obs]), open(OUT, 'wb'))


if __name__ == '__main__':
    main()
