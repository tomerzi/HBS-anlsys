#!/usr/bin/env python3
"""Ball tracker that fuses YOLO detections, next-position physics, a 30-px search window, out-of-play restarts
and the hand labels.

Per analysed frame (10 fps, detections_ballA_fixed.pkl.gz) the candidates are the YOLO ball boxes (centre, conf).
A beam of hypotheses (position, velocity, frames unseen, state) is carried from frame to frame:

  prediction   constant velocity in image pixels (ballnet/traj.py: 93% of hand-labelled 10-fps steps land within
               18 px of it; learned models and constant acceleration did no better)
  search       a candidate is reachable only within R0 = 30 px of the prediction; +10 px per unseen frame, at most
               90 px.  A player's feet within 40 px of the ball = a kick may change the direction: 90 px that step
  unseen       the hypothesis coasts on the prediction; after MAX_MISS frames it is lost
  camera       prediction and steps are camera-compensated (one homography per frame pair, Veo = pure rotation)
  no teleports a live track moves only inside its search window; a sharp turn back costs extra unless a player
               is at the ball.  A lost ball may reappear only where it could have travelled (30 m/s + 3 m)
  out of play  three positions in a row > 2 m past a touchline / goal line (or lost next to a line) = OUT: the
               ball is given up.  Restart A: a ball lying still in the restart zone of that line (throw-in strip,
               goal area, corner) with a player at it.  Restart B: the used ball carried back by a player from
               where it went out (8 m/s).  After 30 s without either, the normal rules apply again
  births       a new track can start from a YOLO candidate with conf >= BIRTH_CONF (cost BIRTH)
  hand labels  hard anchors: at a labelled frame the label is the only candidate ('none' = no ball), and every
               hypothesis that cannot reach it is replaced by a track restarted at the label

Output per analysed frame: t, frame, x, y, state (label / detected / predicted / lost / out), conf.

  python ballnet/fuse_track.py --balls D/detections_ballA_fixed.pkl.gz --players D/detections_players.pkl.gz \
      --holdout --out results/ballnet/fused_holdout      # anchors = training labels; scored on held-out labels
  python ballnet/fuse_track.py ... --out results/ballnet/fused                  # all labels as anchors
"""
import argparse, bisect, collections, csv, gzip, math, os, pickle, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D
from labels import load_labels
from evaluate import verdict

R0, R_STEP, R_MAX = 30.0, 10.0, 90.0
KICK_PX = 40.0
MAX_MISS = 10
SIGMA = 12.0                  # px: spread of the step around the prediction
MISS_COST = 2.5
CONF_W = 2.0
BIRTH, BIRTH_CONF = 8.0, 0.5
LINE_M = 3.0
PITCH = (-36.0, 34.8, -0.8, 60.0)       # u (along the goal line), d (from the goal line) in the view's goal frame
BEAM = 12


def project(H, x, y):
    q = H @ np.array([x, y, 1.0])
    return q[0] / q[2], q[1] / q[2]


def line_of(f, x, y):
    """Which pitch line the point is near or beyond (None = well inside), from the frame's goal view."""
    H = f['views'].get(f['goal']) if f.get('goal') else None
    if H is None:
        return None
    u, d = project(H, x, y)
    if d < PITCH[2] + LINE_M:
        return ('goal', f['goal'])
    if u < PITCH[0] + LINE_M:
        return ('touch', f['goal'], -1)
    if u > PITCH[1] - LINE_M:
        return ('touch', f['goal'], 1)
    return None


def near_line(f, x, y, line):
    H = f['views'].get(line[1])
    if H is None:
        return False
    u, d = project(H, x, y)
    if line[0] == 'goal':
        return abs(d - PITCH[2]) <= LINE_M and PITCH[0] - LINE_M <= u <= PITCH[1] + LINE_M
    edge = PITCH[0] if line[2] < 0 else PITCH[1]
    return abs(u - edge) <= LINE_M


def kick(f, x, y):
    for p in f['persons']:
        fx, fy = (p[0] + p[2]) / 2, p[3]
        if abs(fx - x) <= KICK_PX + (p[2] - p[0]) / 2 and -KICK_PX <= fy - y <= (p[3] - p[1]) * 0.5 + KICK_PX:
            return True
    return False


def at_player(f, x, y, pad=30.0):
    """The point is on or next to a player (whole body: a throw-in ball is held over the head)."""
    return any(p[0] - pad <= x <= p[2] + pad and p[1] - pad <= y <= p[3] + pad for p in f['persons'])


STATIC_S, STATIC_M, STATIC_FRAC, STATIC_COST = 20, 1.0, 0.8, 3.0


def mark_static(frames):
    """Per frame, per YOLO box: True when a ball sits at the same pitch spot (within STATIC_M) in at least
    STATIC_FRAC of the frames within +-STATIC_S analysed frames: a spare ball by the line, not the game ball."""
    pos = []
    for f in frames:
        H = f['views'].get(f['goal']) if f.get('goal') else None
        pos.append([project(H, (b[0] + b[2]) / 2, (b[1] + b[3]) / 2) if H is not None else None for b in f['balls']])
    for k, f in enumerate(frames):
        flags = []
        for p in pos[k]:
            if p is None:
                flags.append(False); continue
            lo, hi = max(0, k - STATIC_S), min(len(frames), k + STATIC_S + 1)
            hit = sum(1 for j in range(lo, hi) if any(q is not None and abs(q[0] - p[0]) <= STATIC_M and abs(q[1] - p[1]) <= STATIC_M for q in pos[j]))
            flags.append(hit >= STATIC_FRAC * (hi - lo) and hi - lo > STATIC_S)
        f['static'] = flags


V_MAX = 30.0                  # m/s: fastest ball (hard shot) - limits where a lost ball can reappear
REACH_M = 3.0                 # m added to the reach (detection noise, ball in the air)
WALK = 8.0                    # m/s: a player carrying the used ball back to the line
BEYOND_M = 2.0                # m beyond a line = out, BEYOND_N positions in a row (line calibration is off by up to ~2 m)
BEYOND_N = 3
BACK_IN_CONF = float(os.environ.get('BACK_IN_CONF', 0.5))  # strong box well inside the lines ends an 'out'
OUT_MAX = 300                # frames (30 s) out without a restart: the normal restart rules apply again
STILL_M, STILL_N = 0.5, 3     # a restart ball lies still (< 0.5 m) for 3 frames
AIR_STEP, AIR_RMAX, AIR_MISS, AIR_COST = 15.0, 150.0, 25, 1.0   # air mode: window +15 px per unseen frame, 2.5 s
SPEED_R = 0.4                 # search window grows by 0.4 x the ball's speed (px per frame)
KICK_V = 90.0                 # after a kick the ball may leave in any direction at up to 90 px per 0.1 s
NET_MIN = 0.3                 # ball-network peaks (on the gap frames) used as candidates from this score
TURN_COST = 4.0               # a sharp turn (> 120 deg) with no player at the ball
THROW = 20.0                  # m/s: a thrown / kicked-in restart ball coming back onto the pitch
HELD_MAX = 100                # frames (10 s) a ball may be held past the line before it counts as out
LIVE = ('label', 'detected', 'predicted', 'held')


def common_g(fa, fb):
    return next((g for g in ('A', 'B') if g in fa['views'] and g in fb['views']), None)


def to_frame(fa, fb, x, y):
    """Pixel of frame fa -> pixel of frame fb (Veo's virtual camera: one homography maps every point)."""
    g = common_g(fa, fb)
    if g is None:
        return x, y
    M = np.linalg.inv(fb['views'][g]) @ fa['views'][g]
    return project(M, x, y)


def pitch_dist(fa, xa, ya, fb, xb, yb):
    """Metres on the pitch plane between a point of frame fa and a point of frame fb (None if no common view)."""
    g = common_g(fa, fb)
    if g is None:
        return None
    ua, da = project(fa['views'][g], xa, ya); ub, db = project(fb['views'][g], xb, yb)
    return math.hypot(ua - ub, da - db)


def beyond(f, x, y, m=BEYOND_M):
    """('goal'|'touch', goal, side) when the point is more than m metres past a line of the frame's goal view."""
    H = f['views'].get(f['goal']) if f.get('goal') else None
    if H is None:
        return None
    u, d = project(H, x, y)
    if d < -m:
        return ('goal', f['goal'])
    if u < PITCH[0] - m:
        return ('touch', f['goal'], -1)
    if u > PITCH[1] + m:
        return ('touch', f['goal'], 1)
    return None


def restart_zone(f, x, y, line):
    """Where the restart ball can lie for that line: 3 m from the touchline (throw-in); for a goal line the goal
    area (goal kick, d <= 6 m, |u| <= 10 m) or 3 m from a corner (corner kick)."""
    H = f['views'].get(line[1])
    if H is None:
        return False
    u, d = project(H, x, y)
    if line[0] == 'touch':
        edge = PITCH[0] if line[2] < 0 else PITCH[1]
        return abs(u - edge) <= LINE_M and -LINE_M <= d <= 110
    goal_area = -1 <= d <= 6.5 and abs(u) <= 10.5
    corner = d <= LINE_M and (abs(u - PITCH[0]) <= LINE_M or abs(u - PITCH[1]) <= LINE_M)
    return goal_area or corner


def mark_still(frames):
    """Per frame, per box: the box has a box within STILL_M (pitch) in each of the previous STILL_N-1 frames."""
    for k, f in enumerate(frames):
        fl = []
        for b in f['balls']:
            x, y = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2; ok = k >= STILL_N - 1
            for j in range(k - STILL_N + 1, k) if ok else ():
                g = frames[j]
                if not any((dd := pitch_dist(f, x, y, g, (c[0] + c[2]) / 2, (c[1] + c[3]) / 2)) is not None and dd <= STILL_M
                           for c in g['balls']):
                    ok = False; break
            fl.append(ok)
        f['still'] = fl


Hyp = collections.namedtuple('Hyp', 'cost x y vx vy miss state seen_k seen_x seen_y out_line out_k beyond parent node ax ay air',
                             defaults=(0.0, 0.0, False))
# x, y, vx, vy: pixels of the current frame; seen_*: last frame and pixel where the ball was seen (for the reach
# rule); out_line / out_k: the line it left over and when; beyond: positions in a row past a line;
# ax, ay, air: air mode after a kick - constant acceleration (a curve in the image), wider window, longer coasting


def track(frames, anchors):
    """frames: analysed frames (t, goal, views, persons, balls, static, still).
    anchors: {k: ('ball', x, y) | ('none',)}.  Returns [(t, x, y, state, conf)] per frame."""
    nodes = []
    beam = [Hyp(0.0, None, None, 0.0, 0.0, 99, 'lost', None, None, None, None, None, 0, -1, -1)]
    prev_f = None
    for k, f in enumerate(frames):
        an = anchors.get(k)
        if an:
            cands = [(an[1], an[2], 1.0, 'label', False)] if an[0] == 'ball' else []
        else:
            cands = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, b[4] - (STATIC_COST / CONF_W if f['static'][i] else 0),
                      'detected', f['still'][i]) for i, b in enumerate(f['balls'])]
            for nx, ny, ns in f.get('net', ()):          # ball-network peak (gap frames): a candidate when YOLO has none near
                if ns >= NET_MIN and all(math.hypot(nx - c[0], ny - c[1]) > 12 for c in cands):
                    cands.append((nx, ny, ns, 'detected', False))
        dt = (f['t'] - prev_f['t']) if prev_f else 0.1
        gap = dt > 0.5                                   # a cut in the analysed frames (half time, skipped part)
        new = []

        def seen_from(h, cx, cy):
            """Metres from where h last saw the ball to candidate (cx, cy) of this frame, and seconds since."""
            fs = frames[h.seen_k]
            return pitch_dist(fs, h.seen_x, h.seen_y, f, cx, cy), f['t'] - fs['t']

        def start(h, i, cx, cy, cf, st, extra=0.0, air=False, v=(0.0, 0.0)):
            new.append(Hyp(h.cost + (0.0 if st == 'label' else BIRTH) + extra - CONF_W * cf, cx, cy, v[0], v[1], 0, st,
                           k, cx, cy, None, None, 0, h.node, i, 0.0, 0.0, air))

        def seen_px(h, cx, cy):
            # image distance (camera-compensated) from the last seen position, and the frames since
            sx, sy = to_frame(frames[h.seen_k], f, h.seen_x, h.seen_y)
            return math.hypot(cx - sx, cy - sy), k - h.seen_k, sx, sy

        for h in beam:
            if h.state in LIVE and not gap:
                # prediction, camera-compensated into this frame
                x0, y0 = to_frame(prev_f, f, h.x, h.y)
                x1, y1 = to_frame(prev_f, f, h.x + h.vx, h.y + h.vy)
                vx, vy = x1 - x0, y1 - y0
                if h.air:                                    # constant acceleration: the ball curves
                    vx, vy = vx + h.ax, vy + h.ay
                px, py = x0 + vx, y0 + vy
                touch = kick(f, x0, y0)
                if h.miss <= 4 and h.seen_k is not None:
                    _, _, sx0, sy0 = seen_px(h, x0, y0)
                    kicked = kick(f, sx0, sy0) or touch      # a player at the ball (now or where it was last seen)
                else:
                    kicked = False
                sp = math.hypot(vx, vy)                      # a fast ball: the prediction errs more
                if h.air:
                    r = min(R0 + AIR_STEP * h.miss + SPEED_R * sp, AIR_RMAX)
                else:
                    r = R_MAX if touch else min(R0 + R_STEP * h.miss + SPEED_R * sp, R_MAX)
                for i, (cx, cy, cf, st, still_c) in enumerate(cands):
                    dd = math.hypot(cx - px, cy - py)
                    if dd > r and st != 'label':
                        # kicked: the ball can leave the player in any direction (a clearance back, a lob) -
                        # a confident box within kicking reach of where it was last seen starts an air track
                        if kicked and cf >= BIRTH_CONF and st == 'detected':
                            dp, dk, sx0, sy0 = seen_px(h, cx, cy)
                            if dp <= KICK_V * dk:
                                start(h, i, cx, cy, cf, st, extra=-BIRTH / 2 + AIR_COST, air=True,
                                      v=((cx - sx0) / dk, (cy - sy0) / dk))
                        continue
                    nvx, nvy = (cx - x0) / (h.miss + 1), (cy - y0) / (h.miss + 1)
                    c = h.cost + 0.5 * (min(dd, r) / (SIGMA if r <= R0 else SIGMA * 3)) ** 2 - CONF_W * cf
                    sp0, sp1 = math.hypot(vx, vy), math.hypot(nvx, nvy)
                    if not touch and sp0 > 5 and sp1 > 5 and (vx * nvx + vy * nvy) / (sp0 * sp1) < -0.5:
                        c += TURN_COST                       # turned back with nobody at the ball
                    if dd > r:                               # a hand label out of reach: the label wins, at a price
                        c += BIRTH
                        nvx, nvy = 0.0, 0.0                  # (and the jump to it is not a velocity)
                    sp = math.hypot(nvx, nvy)
                    if sp > KICK_V:                          # no ball moves faster than a kick
                        nvx, nvy = nvx * KICK_V / sp, nvy * KICK_V / sp
                    # past a line: > 2 m, or > 0.5 m and lying still (a ball waiting out of play)
                    bl = beyond(f, cx, cy) or (still_c and beyond(f, cx, cy, 0.5))
                    # past the line but within 3 m, in a player's hands / at his feet, for at most HELD_MAX frames
                    since = k - h.out_k if h.state == 'held' and h.out_k is not None else 0
                    held = bl and at_player(f, cx, cy) and not beyond(f, cx, cy, BEYOND_M + LINE_M) and since <= HELD_MAX
                    nb = h.beyond + 1 if bl and st != 'label' and not held else 0
                    if nb >= BEYOND_N:                       # past a line several positions in a row: out of play
                        new.append(Hyp(c, None, None, 0, 0, 0, 'out', k, cx, cy, bl, k, 0, h.node, -2))
                    else:
                        air = h.air and math.hypot(nvx, nvy) > 8 and not held
                        ax = 0.5 * h.ax + 0.5 * (nvx - vx) / (h.miss + 1) if air else 0.0
                        ay = 0.5 * h.ay + 0.5 * (nvy - vy) / (h.miss + 1) if air else 0.0
                        new.append(Hyp(c, cx, cy, nvx, nvy, 0, 'held' if held and st != 'label' else st, k, cx, cy,
                                       bl if held else None, (h.out_k if h.state == 'held' else k) if held else None,
                                       nb, h.node, i, ax, ay, air))
                if an is None or an[0] == 'none':            # not seen: coast on the prediction
                    inside = -50 <= px <= f.get('w', 1920) + 50 and -50 <= py <= f.get('h', 1080) + 50
                    if h.miss + 1 <= (AIR_MISS if h.air else MAX_MISS) and inside:
                        dv = 1.0 if h.air else 0.9
                        new.append(Hyp(h.cost + MISS_COST, px, py, vx * dv, vy * dv, h.miss + 1, 'predicted',
                                       h.seen_k, h.seen_x, h.seen_y, None, None, h.beyond, h.node, -1, h.ax, h.ay, h.air))
                    if touch and not h.air and h.miss == 0 and inside and math.hypot(vx, vy) > 5:
                        # kicked: the ball may now be in the air - a branch with a curve and a wider window
                        new.append(Hyp(h.cost + MISS_COST + AIR_COST, px, py, vx, vy, 1, 'predicted', h.seen_k,
                                       h.seen_x, h.seen_y, None, None, h.beyond, h.node, -1, 0.0, 0.0, True))
                    if h.miss + 1 > (AIR_MISS if h.air else MAX_MISS) or not inside:
                        ln = line_of(f, h.x, h.y)               # lost next to a line = went out there
                        new.append(Hyp(h.cost + MISS_COST, None, None, 0, 0, 0, 'out' if ln else 'lost', h.seen_k,
                                       h.seen_x, h.seen_y, ln, k if ln else None, 0, h.node, -2))
                continue
            # no live ball: out of play, lost, or after a cut
            if an is None or an[0] == 'none':
                st = h.state if h.state in ('out', 'lost') else 'lost'
                if st == 'out' and k - h.out_k > OUT_MAX:
                    st = 'lost'
                new.append(h._replace(cost=h.cost + MISS_COST * 0.4, state=st, x=None, y=None, parent=h.node, node=-2))
            for i, (cx, cy, cf, st, still) in enumerate(cands):
                if st == 'label':
                    start(h, i, cx, cy, cf, st); continue
                if cf < BIRTH_CONF and not (h.state == 'out' and still):
                    continue
                if h.state == 'out' and k - h.out_k <= OUT_MAX:
                    # A: the new ball, lying still on the line it went out over, with a player at it
                    if still and kick(f, cx, cy) and restart_zone(f, cx, cy, h.out_line):
                        start(h, i, cx, cy, max(cf, 0.5), st, extra=-BIRTH / 2)
                        continue
                    # B: the used ball, carried back by a player from where it went out
                    # C: the restart ball already back on the pitch (thrown / kicked in) near where it went out
                    dm, ds = seen_from(h, cx, cy)
                    if dm is not None and dm <= WALK * ds + 2.0 and kick(f, cx, cy):
                        start(h, i, cx, cy, cf, st)
                    elif dm is not None and dm <= THROW * ds + 2.0 and not beyond(f, cx, cy) and cf >= BIRTH_CONF:
                        start(h, i, cx, cy, cf, st, extra=BIRTH / 2)
                    # D: a strong moving box well inside the lines = the ball is back in play anywhere
                    elif cf >= BACK_IN_CONF and not still and line_of(f, cx, cy) is None:
                        start(h, i, cx, cy, cf, st, extra=BIRTH)
                    continue
                # lost (or a cut): a new start only where the ball could physically have travelled
                if h.seen_k is not None and not gap:
                    dm, ds = seen_from(h, cx, cy)
                    # on the pitch, or in the image (a ball in the air projects far away on the ground)
                    if dm is not None and dm > V_MAX * ds + REACH_M and seen_px(h, cx, cy)[0] > KICK_V * (k - h.seen_k):
                        continue
                start(h, i, cx, cy, cf, st)
        if an and an[0] == 'ball':                                      # hard anchor: only tracks at the label
            new = [h for h in new if h.node == 0 and h.state == 'label']
            if not new:
                best = min(beam, key=lambda h: h.cost)
                new = [Hyp(best.cost + BIRTH, an[1], an[2], 0.0, 0.0, 0, 'label', k, an[1], an[2], None, None, 0,
                           best.node, 0)]
        best = {}
        for h in new:
            key = (h.node, h.state, h.air) if h.node >= 0 else (h.state, h.out_line, round(h.x or -1), round(h.y or -1), h.air)
            if key not in best or h.cost < best[key].cost:
                best[key] = h
        beam = sorted(best.values(), key=lambda h: h.cost)[:BEAM]
        nodes.append([(h.parent, h.x, h.y, h.state, cands[h.node][2] if h.node >= 0 else 0.0) for h in beam])
        m = beam[0].cost
        beam = [h._replace(cost=h.cost - m, parent=None, node=j) for j, h in enumerate(beam)]
        prev_f = f
    out = [None] * len(frames); j = 0
    for k in range(len(frames) - 1, -1, -1):
        p, x, y, st, cf = nodes[k][j]
        out[k] = (frames[k]['t'], x, y, st, cf)
        j = p if p is not None and p >= 0 else 0
    return fill_gaps(frames, extend_back(frames, out))


BACK_OUT = 30                 # going back in time, the ball may be past a line for at most 3 s (then brought in)


def extend_back(frames, out):
    """From the first sighting after a loss, follow the ball back in time: predict where it was one frame
    earlier (its velocity reversed, camera-compensated) and take the nearest ball box / ball-network peak in a
    window that widens while nothing is found. Past a line it is kept for at most BACK_OUT frames (a ball
    brought in by a player - 'held'); spare balls lying still are not taken."""
    seen = ('label', 'detected', 'held')
    for k in range(1, len(out)):
        if out[k][3] not in seen or out[k - 1][3] not in ('lost', 'out'):
            continue
        x, y = out[k][1], out[k][2]
        if k + 1 < len(out) and out[k + 1][3] in seen and frames[k + 1]['t'] - frames[k]['t'] < 0.5:
            x1, y1 = to_frame(frames[k + 1], frames[k], out[k + 1][1], out[k + 1][2])
            vx, vy = x1 - x, y1 - y
        else:
            vx, vy = 0.0, 0.0
        path, miss, nout, j = [], 0, 0, k - 1
        while j >= 0 and out[j][3] in ('lost', 'out') and miss < MAX_MISS and frames[j + 1]['t'] - frames[j]['t'] < 0.5:
            f = frames[j]
            x0, y0 = to_frame(frames[j + 1], f, x, y)          # the last position, in this frame
            px, py = x0 - vx, y0 - vy
            r = min(R0 + R_STEP * miss, 2 * R0)
            cands = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, b[4]) for i, b in enumerate(f['balls'])
                     if not f['static'][i]] + [q for q in f.get('net', ()) if q[2] >= NET_MIN]
            best = min(((math.hypot(cx - px, cy - py) / r - cf, cx, cy, cf) for cx, cy, cf in cands
                        if math.hypot(cx - px, cy - py) <= r), default=None)
            if best:
                _, cx, cy, cf = best
                vx, vy = (x0 - cx) / (miss + 1), (y0 - cy) / (miss + 1)
                bl = beyond(f, cx, cy)
                nout = nout + 1 if bl else 0
                if nout > BACK_OUT or (bl and not at_player(f, cx, cy)):
                    break                                  # out of play: a ball lying past a line is not followed
                if out[j][3] == 'out' and not bl:
                    break                                  # the tracker had the ball out: a box on the pitch then is another ball
                path.append((j, cx, cy, 'held' if bl else 'detected', cf)); miss = 0; x, y = cx, cy
            else:
                path.append((j, px, py, 'predicted', 0.0)); miss += 1; x, y = px, py
            j -= 1
        while path:
            while path and path[-1][3] == 'predicted':       # no guesses beyond the earliest sighting
                path.pop()
            if not path:
                break
            j0 = path[-1][0] - 1                             # joins a track before it: only if physically possible
            if j0 < 0 or out[j0][3] not in seen:
                break
            ax, ay = to_frame(frames[j0], frames[path[-1][0]], out[j0][1], out[j0][2])
            if math.hypot(ax - path[-1][1], ay - path[-1][2]) <= KICK_V:
                break
            path.pop()
        for j, cx, cy, st, cf in path:
            out[j] = (frames[j]['t'], cx, cy, st, cf)
    return out


def fill_gaps(frames, out, max_run=AIR_MISS):
    """Once the ball is seen again, the coasting guesses before it are replaced by the path between the two
    sightings (interpolated in each frame's own coordinates, so a panning camera does not bend it)."""
    seen = ('label', 'detected', 'held')
    k = 0
    while k < len(out):
        if out[k][3] != 'predicted':
            k += 1; continue
        e = k
        while e < len(out) and out[e][3] == 'predicted':
            e += 1
        s = k - 1
        if s >= 0 and e < len(out) and out[s][3] in seen and out[e][3] in seen and e - s - 1 <= max_run:
            ax, ay = to_frame(frames[s], frames[e], out[s][1], out[s][2])
            fast = math.hypot(out[e][1] - ax, out[e][2] - ay) > KICK_V * (e - s)
            for i in range(k, e):
                if fast:                                     # no ball covers that: not one ball - unknown in between
                    out[i] = (out[i][0], None, None, 'lost', 0.0); continue
                ax, ay = to_frame(frames[s], frames[i], out[s][1], out[s][2])
                bx, by = to_frame(frames[e], frames[i], out[e][1], out[e][2])
                a = (i - s) / (e - s)
                out[i] = (out[i][0], ax + a * (bx - ax), ay + a * (by - ay), 'predicted', 0.0)
        k = e
    return out


def jumps(frames, res, px=150.0):
    """Steps between neighbouring analysed frames that move more than px after camera compensation (no label
    involved): physically implausible for a 10-fps ball track."""
    n = 0; where = []
    for k in range(1, len(res)):
        a, b = res[k - 1], res[k]
        if a[1] is None or b[1] is None or b[0] - a[0] > 0.15 or 'label' in (a[3], b[3]):
            continue
        x, y = to_frame(frames[k - 1], frames[k], a[1], a[2])
        if math.hypot(b[1] - x, b[2] - y) > px:
            n += 1; where.append(round(b[0], 1))
    return n, where


def frame_index(frames, labs):
    ts = [f['t'] for f in frames]; idx = {}
    for r in labs:
        k = min(bisect.bisect_left(ts, r['t']), len(ts) - 1)
        if k and abs(ts[k - 1] - r['t']) < abs(ts[k] - r['t']):
            k -= 1
        if abs(ts[k] - r['t']) < 0.02:
            idx[id(r)] = k
    return idx


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--balls', required=True); ap.add_argument('--players', required=True)
    ap.add_argument('--holdout', action='store_true', help='anchor only on training labels, score the held-out ones')
    ap.add_argument('--out', default='results/ballnet/fused')
    ap.add_argument('--extra', nargs='*', default=[], help='hole frames pkl.gz (fill_holes.py)')
    ap.add_argument('--vlm', nargs='*', default=[], help='open-vocabulary box csv(s) frame,t,x,y,score (yoloe_frames.py)')
    ap.add_argument('--net', nargs='*', default=[], help='ball-network csv(s) frame,x,y,score (net_frames.py)')
    a = ap.parse_args()
    fb = pickle.load(gzip.open(a.balls))['frames']
    fp = pickle.load(gzip.open(a.players))['frames']
    tp = [f['t'] for f in fp]
    for f in fb:                                   # players from the player file (same analysed frames)
        k = min(bisect.bisect_left(tp, f['t']), len(tp) - 1)
        f['persons'] = fp[k]['persons'] if abs(tp[k] - f['t']) < 0.02 else []
    for p in a.extra:                              # frames detected in the holes (fill_holes.py)
        ex = pickle.load(gzip.open(p))['frames']
        fb = sorted(fb + ex, key=lambda f: f['t'])
        print(f'{len(ex)} hole frames added from {p}', flush=True)
    fb = [f for f in fb if D.in_play(f['t'])]
    netp = {}
    for p in a.net:
        for q in csv.DictReader(open(p)):
            netp[int(q['frame'])] = (float(q['x']), float(q['y']), float(q['score']))
    vlm = collections.defaultdict(list)            # open-vocabulary boxes (yoloe_frames.py), several per frame
    for p in a.vlm:
        for q in csv.DictReader(open(p)):
            if q['x']:
                vlm[int(q['frame'])].append((float(q['x']), float(q['y']), 0.9 * float(q['score'])))
    for f in fb:
        fr = round(f['t'] * D.FPS)
        q = netp.get(fr)
        f['net'] = ([q] if q else []) + vlm.get(fr, [])
    if vlm:
        print(f"open-vocabulary boxes on {len(vlm)} frames", flush=True)
    if netp:
        print(f"ball-network peaks on {sum(bool(f['net']) for f in fb)} frames", flush=True)
    mark_static(fb)
    mark_still(fb)
    print(f"static boxes: {sum(sum(f['static']) for f in fb)} of {sum(len(f['balls']) for f in fb)}", flush=True)
    labs = load_labels()
    held = lambda r: r['src'] == 'review' or D.is_val(r['t'])
    idx = frame_index(fb, labs)
    anchors = {}
    for r in labs:
        if r['kind'] == 'not_here' or id(r) not in idx or (a.holdout and held(r)):
            continue
        anchors[idx[id(r)]] = ('ball', r['x'], r['y']) if r['kind'] == 'ball' else ('none',)
    print(f'{len(fb)} analysed frames in play, {len(anchors)} anchor frames', flush=True)
    res = track(fb, anchors)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, 'track.csv'), 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['t', 'x', 'y', 'state', 'conf'])
        for t, x, y, st, cf in res:
            w.writerow([round(t, 3), '' if x is None else round(x, 1), '' if y is None else round(y, 1), st, round(cf, 3)])
    states = collections.Counter(r[3] for r in res)
    # score against labels that were not anchors (all labels in --holdout, else none are independent)
    rows = []
    yolo = lambda k: max(fb[k]['balls'], key=lambda b: b[4], default=None)
    for r in labs:
        if id(r) not in idx or (a.holdout and not held(r)):
            continue
        k = idx[id(r)]; t, x, y, st, cf = res[k]
        if a.holdout and k in anchors:
            continue                                  # another label on the same frame was an anchor
        pt = (x, y, 1.0) if x is not None and st in LIVE else (0, 0, 0.0)
        yb = yolo(k); yp = ((yb[0] + yb[2]) / 2, (yb[1] + yb[3]) / 2, yb[4]) if yb else (0, 0, 0.0)
        rows.append((r, verdict(r, pt, 0.5), verdict(r, yp, 0.5), st))
    net = {}
    if os.path.exists('results/ballnet/eval/pred.csv'):
        for q in csv.DictReader(open('results/ballnet/eval/pred.csv')):
            net[(q['src'], int(q['frame']))] = q['verdict']
    lines = [f'# Fused ball tracker{" (held-out labels only)" if a.holdout else ""}', '',
             f'{len(fb)} analysed frames in play (10 fps), {len(anchors)} hand-labelled anchor frames.', '',
             'States: ' + ', '.join(f'{k} {v}' for k, v in states.most_common()), '']
    nj, wj = jumps(fb, res)
    lines += [f'Implausible steps (> 150 px in 0.1 s after camera compensation, no hand label involved): {nj}', '']
    open(os.path.join(a.out, 'jumps.txt'), 'w').write('\n'.join(map(str, wj)) + '\n')
    if rows:
        def rate(sel, col):
            b = [x for x in rows if sel(x[0]) and x[0]['kind'] == 'ball']; n = [x for x in rows if sel(x[0]) and x[0]['kind'] == 'none']
            hb = sum(col(x) == 'hit' for x in b); hn = sum(col(x) == 'right' for x in n)
            return f'{hb}/{len(b)} ({hb / max(len(b), 1):.0%}) | {hn}/{len(n)} ({hn / max(len(n), 1):.0%})'
        groups = [('ball_review (never anchored)', lambda r: r['src'] == 'review'),
                  ('validation blocks', lambda r: r['src'] != 'review' and D.is_val(r['t']))] if a.holdout else \
                 [('all labels (anchored: sanity check)', lambda r: True)]
        lines += ['| labels | method | ball frames hit | no-ball frames right |', '|---|---|---|---|']
        for g, sel in groups:
            lines.append(f'| {g} | fused tracker | {rate(sel, lambda x: x[1])} |')
            lines.append(f'| {g} | YOLO best box | {rate(sel, lambda x: x[2])} |')
            if net:
                lines.append(f'| {g} | ball network run1 | {rate(sel, lambda x: net.get((x[0]["src"], x[0]["frame"]), ""))} |')
        st = collections.Counter((x[3], x[1]) for x in rows if x[0]['kind'] == 'ball')
        lines += ['', 'Ball frames by tracker state: ' + ', '.join(f'{s}/{v} {c}' for (s, v), c in sorted(st.items()))]
    open(os.path.join(a.out, 'report.md'), 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
