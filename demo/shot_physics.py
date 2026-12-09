"""The shot as real physics: one 3D path from the kick to the crossbar, up, down and on the grass.

Forces on the ball in the air (all in SI units, world axes X = u along the goal line, Y = d into the field, Z up):
  gravity      m g,                                   g = 9.81 m/s^2 down
  air drag     -1/2 rho Cd A |v_rel| v_rel,           rho = 1.2 kg/m^3, Cd = 0.20 (a modern ball at shot speed), A = pi r^2
  Magnus       1/2 rho CL A |v_rel|^2 (w x v_rel)/|w x v_rel|,   CL = min(1.0 S, 0.35), S = r |w| / |v_rel|
  wind         enters through v_rel = v - wind (no wind is measured: the fit keeps it at 0 and we report how much
               a breeze would have moved the ball)
  spin decay   w slows by a few percent a second (air torque)
Contacts are impulses: the crossbar (a 12 cm aluminium cylinder whose underside is 2.44 m up, on the goal line)
and the grass, each with a coefficient of restitution e and a Coulomb friction mu.  Friction at the contact both
slows the surface of the ball and changes its spin (I = 2/3 m r^2, a hollow sphere), which is what sends a ball
that clips the bar up and over with backspin.

The unknowns (kick time, kick velocity, spin, e and mu of the bar and the grass) are fitted to the hand-labelled
ball pixels through each frame's full camera (camera.py), so the path is the one physical path that lands on the
pixels the camera saw.
"""
import math

import numpy as np
from scipy.optimize import least_squares

M, R = 0.43, 0.11                      # kg, m (FIFA size 5)
A = math.pi * R * R
RHO, CD, G = 1.2, 0.20, 9.81
I = 2.0 / 3.0 * M * R * R
BAR_Z, BAR_R, POST = 2.44 + 0.06, 0.06, 3.66 + 0.06
BAR_Y = -0.06
TAU_SPIN = 8.0
DT = 0.002


def accel(v, w, wind):
    vr = v - wind; s = np.linalg.norm(vr)
    a = np.array([0.0, 0.0, -G])
    if s < 1e-6:
        return a
    a -= 0.5 * RHO * CD * A * s * vr / M
    ws = np.linalg.norm(w)
    if ws > 1e-6:
        c = np.cross(w, vr); cn = np.linalg.norm(c)
        if cn > 1e-9:
            CL = min(1.0 * R * ws / s, 0.35)
            a += 0.5 * RHO * CL * A * s * s * c / cn / M
    return a


def impulse(v, w, n, e, mu):
    """Ball against a fixed surface with outward normal n: restitution e, Coulomb friction mu (may stick)."""
    rc = -R * n
    vc = v + np.cross(w, rc)
    vn = vc @ n
    if vn >= 0:
        return v, w, 0.0
    Jn = -(1 + e) * M * vn
    vt = vc - vn * n; st = np.linalg.norm(vt)
    J = Jn * n
    if st > 1e-9:
        Jt = min(mu * Jn, st * M / (1 + M * R * R / I))          # enough friction to stop the slip, no more
        J = J - Jt * vt / st
    return v + J / M, w + np.cross(rc, J) / I, Jn


def simulate(p0, v0, w0, t0, t1, e_bar, mu_bar, e_g, mu_g, wind=np.zeros(3), dt=DT):
    """Integrate from t0 to t1.  Returns times, positions, velocities, spins and the contact events."""
    p, v, w = np.array(p0, float), np.array(v0, float), np.array(w0, float)
    n = int(math.ceil((t1 - t0) / dt)) + 1
    T = t0 + dt * np.arange(n); P = np.zeros((n, 3)); V = np.zeros((n, 3)); W = np.zeros((n, 3))
    ev = []; miss = 9.0
    for k in range(n):
        P[k], V[k], W[k] = p, v, w
        # midpoint step
        a1 = accel(v, w, wind)
        vm = v + 0.5 * dt * a1
        a2 = accel(vm, w, wind)
        p = p + dt * vm; v = v + dt * a2
        w = w * math.exp(-dt / TAU_SPIN)
        # the crossbar
        if abs(p[0]) <= POST:
            d = np.array([0.0, p[1] - BAR_Y, p[2] - BAR_Z]); dn = np.linalg.norm(d)
            if not any(e_['kind'] == 'bar' for e_ in ev):
                miss = min(miss, dn - (R + BAR_R))
            if dn < R + BAR_R:
                nrm = d / dn
                vb = v.copy()
                v, w, Jn = impulse(v, w, nrm, e_bar, mu_bar)
                if Jn > 0:
                    p = np.array([p[0], BAR_Y, BAR_Z]) + nrm * (R + BAR_R)
                    ev.append(dict(kind='bar', t=T[k] + dt, p=p.copy(), v_in=vb, v_out=v.copy(), w=w.copy(), Jn=Jn,
                                   n=nrm))
        # the grass
        if p[2] < R:
            vb = v.copy()
            v, w, Jn = impulse(v, w, np.array([0.0, 0.0, 1.0]), e_g, mu_g)
            p[2] = R
            if Jn > 0.05:
                ev.append(dict(kind='ground', t=T[k] + dt, p=p.copy(), v_in=vb, v_out=v.copy(), w=w.copy(), Jn=Jn))
    if any(e_['kind'] == 'bar' for e_ in ev):
        miss = 0.0
    return dict(T=T, P=P, V=V, W=W, ev=ev, miss=max(miss, 0.0))


def project(P, X):
    h = P @ np.append(X, 1.0)
    return h[:2] / h[2]


class Shot:
    """Fit the physics to observations [dict(t, q (pixels), P (3x4 camera))]; p0: the ball on the grass at the kick."""

    def __init__(self, obs, p_kick, t_kick0, t_end):
        self.obs, self.p_kick, self.t_end = obs, np.array(p_kick, float), t_end
        self.t_kick0 = t_kick0

    def unpack(self, x):
        return dict(tk=self.t_kick0 + x[0], v0=x[1:4], w0=x[4:7], e_bar=x[7], mu_bar=x[8], e_g=x[9], mu_g=x[10])

    def run(self, x, wind=np.zeros(3), t1=None):
        q = self.unpack(x)
        return simulate(self.p_kick, q['v0'], q['w0'], q['tk'], t1 or self.t_end, q['e_bar'], q['mu_bar'], q['e_g'],
                        q['mu_g'], wind)

    def residuals(self, x, t_max=None, w_miss=300.0):
        s = self.run(x, t1=(t_max + 0.05) if t_max else None)
        out = []
        for o in self.obs:
            if t_max and o['t'] > t_max:
                continue
            k = int(round((o['t'] - s['T'][0]) / DT))
            k = min(max(k, 0), len(s['T']) - 1)
            r = project(o['P'], s['P'][k]) - o['q']
            out.extend(r)
        out = np.array(out)
        # Huber in pixels: a wrong click does not drag the path
        a = np.abs(out); hub = np.where(a < 10, out, np.sign(out) * np.sqrt(np.maximum(20 * a - 100, 0)))
        reg = [x[4] / 60, x[5] / 60, x[6] / 60, w_miss * s['miss']]   # spin: a weak prior; the ball must touch the bar
        return np.concatenate([hub, reg])

    def fit(self, x0, t_contact=936.95):
        lo = [-0.08, -40, -40, -5, -120, -120, -120, 0.2, 0.0, 0.3, 0.1]
        hi = [0.10, 40, 40, 30, 120, 120, 120, 0.9, 0.8, 0.85, 1.0]
        # 1: the flight to the bar, which must touch it
        r = least_squares(lambda x: self.residuals(x, t_max=t_contact + 0.15), x0, bounds=(lo, hi), diff_step=1e-3,
                          max_nfev=300)
        x1 = r.x
        # 2: everything, from several starting guesses for the bar contact (the cost is not smooth there)
        best = None
        for e in (0.45, 0.6, 0.75, 0.85):
            for mu in (0.15, 0.45, 0.75):
                xs = x1.copy(); xs[7], xs[8] = e, mu
                c = np.sum(self.residuals(xs) ** 2)
                if best is None or c < best[0]:
                    best = (c, xs)
        r = least_squares(self.residuals, best[1], bounds=(lo, hi), diff_step=1e-3, max_nfev=500)
        for _ in range(2):                       # nudge out of a shallow minimum
            xs = r.x.copy(); xs[1:4] += np.random.default_rng(1).normal(0, 0.4, 3)
            r2 = least_squares(self.residuals, np.clip(xs, lo, hi), bounds=(lo, hi), diff_step=1e-3, max_nfev=500)
            if r2.cost < r.cost:
                r = r2
        self.x = r.x
        return r


def summary(shot):
    """Numbers for the pages."""
    q = shot.unpack(shot.x); s = shot.run(shot.x)
    v0 = q['v0']; sp = np.linalg.norm(v0)
    bar = next((e for e in s['ev'] if e['kind'] == 'bar'), None)
    gr = [e for e in s['ev'] if e['kind'] == 'ground']
    out = dict(tk=q['tk'], v0=v0, speed=sp, kmh=3.6 * sp, launch=math.degrees(math.atan2(v0[2], math.hypot(v0[0], v0[1]))),
               w0=q['w0'], rpm=np.linalg.norm(q['w0']) * 60 / (2 * math.pi), e_bar=q['e_bar'], mu_bar=q['mu_bar'],
               e_g=q['e_g'], mu_g=q['mu_g'], bar=bar, ground=gr, sim=s)
    if bar:
        vi, vo = np.linalg.norm(bar['v_in']), np.linalg.norm(bar['v_out'])
        out.update(bar_in=vi, bar_out=vo, bar_loss=1 - (vo / vi) ** 2, bar_t=bar['t'],
                   bar_force=bar['Jn'] / 0.008, rpm_after=np.linalg.norm(bar['w']) * 60 / (2 * math.pi))
        k = int(round((bar['t'] - s['T'][0]) / DT))
        out['apex'] = float(s['P'][k:, 2].max()); out['apex_t'] = float(s['T'][k + int(np.argmax(s['P'][k:, 2]))])
    # how far a 5 m/s cross wind would have moved the ball by the time it reached the bar
    t_hit = bar['t'] if bar else q['tk'] + 0.9
    sw = shot.run(shot.x, wind=np.array([5.0, 0, 0]), t1=t_hit)
    s0 = shot.run(shot.x, t1=t_hit)
    out['wind_shift'] = float(abs(sw['P'][-1][0] - s0['P'][-1][0]))
    # drag: the speed lost on the way to the bar
    if bar:
        out['drag_loss'] = 1 - np.linalg.norm(bar['v_in']) / sp
        out['flight_t'] = bar['t'] - q['tk']
    rr = shot.residuals(shot.x)[:-4]
    out['rms_px'] = float(np.sqrt(np.mean(rr ** 2)))
    out['n_obs'] = len(shot.obs)
    return out


def ball_at(SUM, t):
    """Position, velocity and spin of the simulated ball at time t (None outside the simulation)."""
    s = SUM['sim']
    if t < s['T'][0] or t > s['T'][-1]:
        return None
    k = int(round((t - s['T'][0]) / DT))
    return s['P'][k], s['V'][k], s['W'][k]


def integrate(p, v, w, t0, t1, wind=np.zeros(3), ground=True, dt=DT):
    """Flight between contacts (no crossbar).  dt may be negative to go back in time."""
    sgn = 1 if t1 >= t0 else -1; h = sgn * dt
    n = int(math.ceil(abs(t1 - t0) / dt)) + 1
    T = t0 + h * np.arange(n); P = np.zeros((n, 3)); V = np.zeros((n, 3)); W = np.zeros((n, 3)); ev = []
    p, v, w = np.array(p, float), np.array(v, float), np.array(w, float)
    for k in range(n):
        P[k], V[k], W[k] = p, v, w
        a1 = accel(v, w, wind); vm = v + 0.5 * h * a1; a2 = accel(vm, w, wind)
        p = p + h * vm; v = v + h * a2; w = w * math.exp(-h / TAU_SPIN)
        if ground and sgn > 0 and p[2] < R:
            vb = v.copy(); v, w, Jn = impulse(v, w, np.array([0.0, 0.0, 1.0]), self_e[0], self_e[1]); p[2] = R
            if Jn > 0.05:
                ev.append(dict(kind='ground', t=T[k] + h, p=p.copy(), v_in=vb, v_out=v.copy(), w=w.copy(), Jn=Jn))
    return T, P, V, W, ev


self_e = [0.6, 0.5]


class ShotC:
    """Parameterised at the crossbar contact, so every candidate path touches the bar.

    x = [t_c, u_c, phi, vin_x, vin_y, vin_z, w_x, w_y, w_z, e_bar, mu_bar, e_g, mu_g, tk]
    phi: angle of the contact normal in the (Y, Z) plane, from +Y (towards the field) up to +Z."""

    def __init__(self, obs, p_kick, t_end):
        self.obs, self.p_kick, self.t_end = obs, np.array(p_kick, float), t_end

    def contact(self, x):
        n = np.array([0.0, math.cos(x[2]), math.sin(x[2])])
        return np.array([x[1], BAR_Y, BAR_Z]) + n * (R + BAR_R), n

    def run(self, x, wind=np.zeros(3), t1=None):
        tc = x[0]; pc, n = self.contact(x); vin = x[3:6]; w = x[6:9]; tk = x[13]
        self_e[:] = [x[11], x[12]]
        Tb, Pb, Vb, Wb, _ = integrate(pc, vin, w, tc, tk, wind, ground=False)            # back to the kick
        vout, wout, Jn = impulse(vin, w, n, x[9], x[10])
        Tf, Pf, Vf, Wf, evf = integrate(pc, vout, wout, tc, t1 or self.t_end, wind)
        T = np.concatenate([Tb[::-1], Tf[1:]]); P = np.vstack([Pb[::-1], Pf[1:]])
        V = np.vstack([Vb[::-1], Vf[1:]]); W = np.vstack([Wb[::-1], Wf[1:]])
        bar = dict(kind='bar', t=tc, p=pc, v_in=vin, v_out=vout, w=wout, Jn=Jn, n=n)
        return dict(T=T, P=P, V=V, W=W, ev=[bar] + evf, miss=0.0, kick=(Pb[-1], Vb[-1], Wb[-1], Tb[-1]))

    def residuals(self, x):
        s = self.run(x)
        out = []
        for o in self.obs:
            k = min(max(int(round((o['t'] - s['T'][0]) / DT)), 0), len(s['T']) - 1)
            out.extend(project(o['P'], s['P'][k]) - o['q'])
        out = np.array(out); a = np.abs(out)
        hub = np.where(a < 10, out, np.sign(out) * np.sqrt(np.maximum(20 * a - 100, 0)))
        pk = s['kick'][0]
        kick = 60.0 * (pk - self.p_kick)                    # the path must start at the ball on the grass
        vn = s['ev'][0]['v_in'] @ s['ev'][0]['n']
        app = [40.0 * max(vn + 1.0, 0)]                     # it must be coming into the bar
        reg = [x[6] / 60, x[7] / 60, x[8] / 60]
        return np.concatenate([hub, kick, app, reg])

    def fit(self, x0, lo, hi, starts):
        best = None
        for s0 in starts:
            xs = np.clip(np.array(x0, float) + s0, lo, hi)
            r = least_squares(self.residuals, xs, bounds=(lo, hi), diff_step=1e-3, max_nfev=300)
            if best is None or r.cost < best.cost:
                best = r
        self.x = best.x
        return best


def summary_c(shot):
    x = shot.x; s = shot.run(x)
    pk, vk, wk, tk = s['kick']
    sp = np.linalg.norm(vk); bar = s['ev'][0]; gr = [e for e in s['ev'] if e['kind'] == 'ground']
    out = dict(tk=tk, p_kick=pk, v0=vk, speed=sp, kmh=3.6 * sp,
               launch=math.degrees(math.atan2(vk[2], math.hypot(vk[0], vk[1]))),
               w0=wk, rpm=np.linalg.norm(wk) * 60 / (2 * math.pi), e_bar=x[9], mu_bar=x[10], e_g=x[11], mu_g=x[12],
               bar=bar, ground=gr, sim=s)
    vi, vo = np.linalg.norm(bar['v_in']), np.linalg.norm(bar['v_out'])
    out.update(bar_in=vi, bar_out=vo, bar_loss=1 - (vo / vi) ** 2, bar_t=bar['t'], bar_force=bar['Jn'] / 0.008,
               rpm_after=np.linalg.norm(bar['w']) * 60 / (2 * math.pi),
               contact_deg=math.degrees(x[2]), drag_loss=1 - vi / sp, flight_t=bar['t'] - tk)
    k = int(round((bar['t'] - s['T'][0]) / DT))
    out['apex'] = float(s['P'][k:, 2].max()); out['apex_t'] = float(s['T'][k + int(np.argmax(s['P'][k:, 2]))])
    # a 5 m/s cross wind: how far would it have moved the ball by the bar
    T1, P1, *_ = integrate(pk, vk, wk, tk, bar['t'], np.array([5.0, 0, 0]), ground=False)
    T0, P0, *_ = integrate(pk, vk, wk, tk, bar['t'], np.zeros(3), ground=False)
    out['wind_shift'] = float(abs(P1[-1][0] - P0[-1][0]))
    rr = shot.residuals(x)[:2 * len(shot.obs)]
    out['rms_px'] = float(np.sqrt(np.mean(rr ** 2))); out['n_obs'] = len(shot.obs)
    out['kick_err'] = float(np.linalg.norm(pk - shot.p_kick))
    return out
