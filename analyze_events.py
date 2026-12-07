#!/usr/bin/env python3
"""Light pass (no GPU): turn detect_match.py detections into the three filters.

  stage2_players_in_zone.csv   stretches with at least one player inside an assist zone
  stage3_ball_in_zone.csv      a player has the ball inside an assist zone (possession)
  stage4_actions.csv           what the player did with it: shot / cross / pass / pass into box / dribble into box,
                               or 'lost' (taken by an opponent) / 'kept' (nothing decisive) - those are not significant

Optional: --video (+ --video-offset/--video-scale for a cut/rescaled copy) renders one annotated clip per
stage-4 action into <out>/clips/.

Coordinates are metres in the goal's own system: u along the goal line (0 = goal centre, + = camera side),
d = distance from the goal line into the field.
"""
import bisect, argparse, collections, csv, gzip, math, os, pickle
import cv2, numpy as np
import ball_track
from assist_zone_events import make_zones, zone_of, project, draw_zones, fmt_t, TEAM_BGR

POSSESS_M = 1.8          # ball within this many metres of a player's feet = his ball
BALL_MAX_SPEED = 40      # m/s: faster jumps between detections are not the same ball
BALL_HOLD_S = 0.5
BALL_HOLD_NEAR_S = 1.0  # hidden at a player's feet: keep the ball this long
ACQ_CONF, ACQ_NEAR_CONF = 0.25, 0.10   # to start tracking: confident, or less confident but at a player's feet
MIN_PLAYER_FRAMES = 3    # stage 2: frames inside to count
MIN_POSS_FRAMES = 2      # stage 3: frames with the ball to count as possession
BODY_CONF = 0.5         # a 'ball' on a player's body below this confidence is a shirt/knee/head
PITCH_MARGIN = 15.0      # (tuned on the human labels) m beyond the pitch where a ball candidate is still kept
OFF_PITCH_COST = 0.5     # reward taken off a candidate beyond the pitch lines
STATIC_S, STATIC_FRAC = 2.0, 1.01  # 1.01 = off: tuned on the human labels (it dropped the real ball); was 0.4.
# 'ball' at the same spot (+-1 m) in 40% of frames over +-2 s = object, not the ball
MAX_APPARENT = 45.0     # m/s: fastest apparent (ground-projected) ball movement
KICK_SPEED = 8.0         # m/s: ball leaving faster than this = a kick (pass / cross / shot)
AFTER_S = 2.0            # s after the release that are looked at
BOX = (20.16, 16.5)      # penalty box half-width, depth
GOAL_HALF = 3.66
TRACKER = 'viterbi'       # ball: 'viterbi' (ball_track.py) or 'greedy' (old)
HEIGHTS = None           # {video t: 'ground' | 'air' | 'unsure'}: labelled ball height (ball_truth.load_heights)
BALLNET = None            # {video t: (px, py, score)}: the ball network's peak (ballnet/predict.py); an extra candidate
BALLNET_MIN = 0.5         # network score from which its point is used
ANCHORS = None            # {video t: (px, py) | None}: human-labelled game ball (ball_truth.load_truth); the track
ANCHOR_BONUS = 50.0       # is forced through these (None = no ball in that frame)
CORRIDOR_S, CORRIDOR_PX = 1.2, 60.0   # labels <= 1.2 s apart: only balls near the line between them (px, at least)


TEAM_WIN_S = 1.5      # seconds either side used to decide a player's team


def team_of(fr):
    r, g = fr
    if max(r, g) < 0.12:
        return 'other'
    return 'red' if r > g else 'green'


def load(path):
    with gzip.open(path, 'rb') as f:
        return pickle.load(f)


def stretches(frames, gap=1.0):
    """Split analysed frames into continuous stretches: a gap > 1 s, or the camera passing from one goal to the
    other, starts a new stretch.  Frames with the goal flag off (the goal leaving the view) stay with the goal
    before them."""
    cur = []; g = None
    for f in frames:
        if cur and (f['t'] - cur[-1]['t'] > gap or (f['goal'] and g and f['goal'] != g)):
            yield cur; cur = []; g = None
        cur.append(f); g = f['goal'] or g
    if cur:
        yield cur


HALF_TIME, MATCH_END = (2910.0, 3690.0), 6880.0   # s of video: not played (half time) / after the final whistle


def goal_views(frames, video_len=None, half_split=3300):
    """The video times the analysis works on: YES = every analysed stretch (camera on a goal, including the few
    seconds while the goal leaves the view = keep_s), NO = the rest of the video.  Original video times."""
    end = video_len or frames[-1]['t'] + 1
    yes = []
    for st in stretches([f for f in frames if f['t'] < MATCH_END]):
        g = stretch_goal(st)
        if g:
            keep = sum(1 for f in st if not f['goal']) / max(1e-6, (len(st) - 1) / max(1e-6, st[-1]['t'] - st[0]['t']))
            yes.append(dict(start_s=st[0]['t'], end_s=st[-1]['t'], goal=g, keep_s=round(keep, 1)))
    cuts = [(r['start_s'], r['end_s'], 'YES') for r in yes] + [(*HALF_TIME, 'half time'), (MATCH_END, end, 'after the final whistle')]
    rows, cur = [], 0.0
    for s0, s1, kind in sorted(cuts):
        if s0 > cur + 0.05:
            rows.append(dict(reel='NO', start_s=cur, end_s=s0, goal='', keep_s='', note=''))
        if kind != 'YES' and s1 > max(s0, cur):
            rows.append(dict(reel='excluded', start_s=max(s0, cur), end_s=s1, goal='', keep_s='', note=kind))
        cur = max(cur, s1)
    if cur < end - 0.05:
        rows.append(dict(reel='NO', start_s=cur, end_s=end, goal='', keep_s='', note=''))
    rows += [dict(r, reel='YES', note='') for r in yes]
    rows.sort(key=lambda r: r['start_s'])
    n = collections.Counter()
    for r in rows:
        n[r['reel']] += 1; r['n'] = n[r['reel']]
        r['start'], r['end'] = fmt_t(r['start_s']), fmt_t(r['end_s'])
        r['seconds'] = round(r['end_s'] - r['start_s'], 1)
        r['half'] = 1 if r['start_s'] < half_split else 2
        r['start_s'], r['end_s'] = round(r['start_s'], 2), round(r['end_s'], 2)
    return rows


def stretch_goal(st):
    c = collections.Counter(f['goal'] for f in st if f['goal'])
    return c.most_common(1)[0][0] if c else None


def build(st, goal, pitch=(-36.0, 34.8, -0.8, 60.0), anchors=None):
    """Per frame: players [(tid, team, u, d, box)], ball (u, d, px, py, detected) or None.
    anchors (default ANCHORS): human-labelled game ball per video time - that frame's only candidate."""
    anchors = ANCHORS if anchors is None else anchors
    # team per (frame, id) from that id's shirt colours within +-TEAM_WIN_S: ByteTrack ids switch between players,
    # so a whole-stretch average mixes shirts and turned red attackers green
    hist = collections.defaultdict(list)
    for f in st:
        for p in f['persons']:
            hist[p[4]].append((f['t'], p[6], p[7]))
    team_at = {}
    for tid, h in hist.items():
        tt = [x[0] for x in h]; cs = np.cumsum([[0.0, 0.0]] + [[x[1], x[2]] for x in h], axis=0)
        for k, t in enumerate(tt):
            j0 = bisect.bisect_left(tt, t - TEAM_WIN_S); j1 = bisect.bisect_right(tt, t + TEAM_WIN_S)
            team_at[(t, tid)] = team_of((cs[j1] - cs[j0]) / (j1 - j0))
    # ball candidates on the pitch, minus low-confidence 'balls' on a player's body (shirt, knee, head)
    all_cands = []
    for f in st:
        cs = []
        I2W = f['views'].get(goal)
        if I2W is not None and f['balls']:
            w = project(I2W, [((b[0] + b[2]) / 2, b[3]) for b in f['balls']])
            for b, (u, d) in zip(f['balls'], w):
                cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
                on_body = any(p[0] <= cx <= p[2] and p[1] <= cy <= p[1] + 0.75 * (p[3] - p[1]) for p in f['persons'])
                spot = math.hypot(u, d - 11.0) <= 0.8 and b[4] < BODY_CONF           # the penalty spot
                m = PITCH_MARGIN                       # a ball in the air projects beyond the lines: kept, but
                inside = pitch[0] <= u <= pitch[1] and pitch[2] <= d <= pitch[3]   # it costs OFF_PITCH_COST
                if pitch[0] - m <= u <= pitch[1] + m and pitch[2] - m <= d <= pitch[3] + m and not (on_body and b[4] < BODY_CONF) and not spot:
                    cs.append((float(u), float(d), b[4], cx, cy, 0.0 if inside else -OFF_PITCH_COST))
        nb = BALLNET.get(round(f['t'], 2)) if BALLNET else None
        if nb and nb[2] >= BALLNET_MIN and I2W is not None:      # the network's ball: boosts a matching candidate, else joins
            near = [i for i, c in enumerate(cs) if math.hypot(c[3] - nb[0], c[4] - nb[1]) <= 12]
            if near:
                i = max(near, key=lambda i: cs[i][2]); cs[i] = (*cs[i][:2], max(cs[i][2], nb[2]), *cs[i][3:])
            else:
                (u, d), = project(I2W, [(nb[0], nb[1])])
                m = PITCH_MARGIN; inside = pitch[0] <= u <= pitch[1] and pitch[2] <= d <= pitch[3]
                if pitch[0] - m <= u <= pitch[1] + m and pitch[2] - m <= d <= pitch[3] + m:
                    cs.append((float(u), float(d), nb[2], nb[0], nb[1], 0.0 if inside else -OFF_PITCH_COST))
        all_cands.append(cs)
    ts = [f['t'] for f in st]

    def is_static(k, c):
        """Spare balls, cones, penalty spot: a 'ball' found at the same spot through most of +-STATIC_S seconds."""
        j0 = bisect.bisect_left(ts, ts[k] - STATIC_S); j1 = bisect.bisect_right(ts, ts[k] + STATIC_S)
        if ts[j1 - 1] - ts[j0] < 1.5 * STATIC_S:
            return False
        hit = sum(1 for j in range(j0, j1) if any(abs(o[0] - c[0]) <= 1.0 and abs(o[1] - c[1]) <= 1.0 for o in all_cands[j]))
        return hit >= STATIC_FRAC * (j1 - j0)

    pls = []
    for f in st:
        I2W = f['views'].get(goal); pl = []
        if I2W is not None and f['persons']:
            w = project(I2W, [((p[0] + p[2]) / 2, p[3]) for p in f['persons']])
            for p, (u, d) in zip(f['persons'], w):
                if p[4] != -1 and pitch[0] <= u <= pitch[1] and pitch[2] <= d <= pitch[3]:   # -1: no track id
                    pl.append((p[4], team_at.get((f['t'], p[4]), 'other'), float(u), float(d), p[:4]))
        pls.append(pl)
    near = lambda c, pl: min([math.hypot(c[0] - p[2], c[1] - p[3]) for p in pl] or [99])
    cands = [[c for c in all_cands[k] if not is_static(k, c)] if st[k]['views'].get(goal) is not None else []
             for k in range(len(st))]
    cands = [[(*c[:5], near(c, pls[k]), c[5]) for c in cs] for k, cs in enumerate(cands)]
    no_ball = set()
    if anchors:                     # labelled frames: the real ball (even one the filters above dropped) or nothing
        akeys = sorted(anchors)
        for k, f in enumerate(st):
            j = bisect.bisect_left(akeys, f['t'] - 0.03)
            I2W = f['views'].get(goal)
            if j >= len(akeys) or abs(akeys[j] - f['t']) > 0.03 or I2W is None:
                continue
            a = anchors[akeys[j]]
            if a is None:
                cands[k] = []; no_ball.add(k); continue
            box = min(f['balls'], key=lambda b: math.hypot((b[0] + b[2]) / 2 - a[0], (b[1] + b[3]) / 2 - a[1]), default=None)
            if box is not None and math.hypot((box[0] + box[2]) / 2 - a[0], (box[1] + box[3]) / 2 - a[1]) < 18:
                ground, conf = ((box[0] + box[2]) / 2, box[3]), box[4]
            else:
                ground, conf = (a[0], a[1] + 6), 0.5
            (u, d), = project(I2W, [ground])
            c = (float(u), float(d), conf, a[0], a[1])
            cands[k] = [(*c, near(c, pls[k]), ANCHOR_BONUS)]
    synth = set()
    if anchors:                     # between two labels close in time the ball is near the line joining them
        pos = sorted((k, cands[k][0][3], cands[k][0][4]) for k in range(len(st))
                     if cands[k] and len(cands[k][0]) > 6 and cands[k][0][6] >= ANCHOR_BONUS)
        for (ka, xa, ya), (kb, xb, yb) in zip(pos, pos[1:]):
            if ts[kb] - ts[ka] > CORRIDOR_S or any(ka < k < kb for k in no_ball):
                continue
            r = max(CORRIDOR_PX, 0.5 * math.hypot(xb - xa, yb - ya))
            for k in range(ka + 1, kb):
                w = (ts[k] - ts[ka]) / (ts[kb] - ts[ka]); px, py = xa + w * (xb - xa), ya + w * (yb - ya)
                cands[k] = [c for c in cands[k] if math.hypot(c[3] - px, c[4] - py) <= r]
                I2W = st[k]['views'].get(goal)
                if not cands[k] and I2W is not None:              # nothing seen: the ball is on the line
                    (u, d), = project(I2W, [(px, py + 6)])
                    c = (float(u), float(d), 0.3, px, py)
                    cands[k] = [(*c, near(c, pls[k]), 0.0)]; synth.add((k, px, py))
    if TRACKER == 'viterbi':        # best path through the whole stretch + gap filling (ball_track.py)
        balls = ball_track.track(ts, cands)
        for k, px, py in synth:     # a ball placed on the line is drawn as filled in, not detected
            if balls[k] and abs(balls[k][2] - px) < 1e-3 and abs(balls[k][3] - py) < 1e-3:
                balls[k] = (*balls[k][:4], False)
    else:
        balls = greedy(st, cands, pls, near)
    out = []; last = None
    for k, f in enumerate(st):
        if f['views'].get(goal) is None:
            out.append(None); continue
        ball = None if k in no_ball else balls[k]
        if k in no_ball:
            last = None
        elif ball:
            last = (*ball[:4], True, f['t'])
        elif last and (f['t'] - last[5] <= BALL_HOLD_S or
                       (f['t'] - last[5] <= BALL_HOLD_NEAR_S and near(last, pls[k]) <= POSSESS_M)):
            ball = (*last[:4], False)          # ball lost at a player's feet: keep it there a moment
        out.append(dict(t=f['t'], players=pls[k], ball=ball))
    air_fix(out)
    return out


AIR_GAP_S = 3.0          # an air run is bridged only between ground positions at most this far apart


def air_fix(out, heights=None):
    """Frames a person marked 'air': the pixel position is kept (it is the truth), but the pitch position from the
    homography is wrong (it assumes the ball touches the grass, so a high ball lands metres away).  In flight the
    horizontal speed is constant (gravity only pulls down), so the pitch position goes in a straight line, at an
    even pace, from the last ground position before the flight to the first one after it."""
    heights = HEIGHTS if heights is None else heights
    if not heights:
        return
    hk = sorted(heights)

    def h(t):
        j = bisect.bisect_left(hk, t - 0.06)
        return heights[hk[j]] if j < len(hk) and abs(hk[j] - t) <= 0.06 else None
    marks = [h(b['t']) if b else None for b in out]
    air = [m == 'air' for m in marks]
    for k in range(len(out)):            # unlabelled frames inside a flight are in the air too
        if not air[k] and marks[k] is None:
            pa = next((air[j] for j in range(k - 1, max(-1, k - 4), -1) if marks[j]), False)
            na = next((air[j] for j in range(k + 1, min(len(out), k + 4)) if marks[j]), False)
            air[k] = pa and na
    k = 0
    while k < len(out):
        if not (air[k] and out[k] and out[k]['ball']):
            k += 1; continue
        j = k
        while j + 1 < len(out) and air[j + 1]:
            j += 1
        p = next((i for i in range(k - 1, -1, -1) if out[i] and out[i]['ball'] and not air[i]), None)
        q = next((i for i in range(j + 1, len(out)) if out[i] and out[i]['ball'] and not air[i]), None)
        if p is not None and q is not None and out[q]['t'] - out[p]['t'] <= AIR_GAP_S:
            (u0, d0), (u1, d1) = out[p]['ball'][:2], out[q]['ball'][:2]
            t0, t1 = out[p]['t'], out[q]['t']
            for i in range(k, j + 1):
                b = out[i]
                if b and b['ball']:
                    w = (b['t'] - t0) / (t1 - t0)
                    b['ball'] = (u0 + w * (u1 - u0), d0 + w * (d1 - d0), *b['ball'][2:])
                    b['air'] = True
        else:
            for i in range(k, j + 1):
                if out[i]:
                    out[i]['air'] = True
        k = j + 1


def greedy(st, cands, pls, near):
    """The old frame-by-frame choice (kept for comparison: --tracker greedy)."""
    res = []; last = None
    for k, f in enumerate(st):
        cs, pl, ball = cands[k], pls[k], None
        if cs:
            if last and f['t'] - last[5] <= BALL_HOLD_NEAR_S + 0.3:
                dt = max(f['t'] - last[5], 1e-3)
                ok = [c for c in cs if math.hypot(c[0] - last[0], c[1] - last[1]) <= BALL_MAX_SPEED * dt + 1.5]
                if ok:
                    c = min(ok, key=lambda c: math.hypot(c[0] - last[0], c[1] - last[1]) - 2 * c[2])
                    ball = (c[0], c[1], c[3], c[4], True)
            if ball is None:
                ok = [c for c in cs if c[2] >= ACQ_CONF or (c[2] >= ACQ_NEAR_CONF and near(c, pl) <= 2.0)]
                if ok:
                    c = min(ok, key=lambda c: min(near(c, pl), 30) - 5 * c[2])
                    ball = (c[0], c[1], c[3], c[4], True)
        if ball:
            last = (*ball[:4], True, f['t'])
        res.append(ball)
    return res


def heading_into(p0, p1, target):
    """Does the line p0->p1, extended, pass the goal line (d=0) inside |u|<target?"""
    (u0, d0), (u1, d1) = p0, p1
    if d1 >= d0 - 0.5:
        return False
    k = d0 / max(d0 - d1, 1e-6)
    return abs(u0 + (u1 - u0) * k) <= target


def classify(poss, frames, i_end, team):
    """Look at the ball after the possession ends (frame index i_end) and name the action."""
    t_rel = frames[i_end]['t']; p0 = poss['last_ball']
    traj = []; nxt = None
    for f in frames[i_end + 1:]:
        if f is None or f['t'] - t_rel > AFTER_S:
            break
        if f['ball'] and f['ball'][4]:
            traj.append((f['t'], f['ball'][0], f['ball'][1]))
            near = [(math.hypot(p[2] - f['ball'][0], p[3] - f['ball'][1]), p) for p in f['players'] if p[1] != 'other']
            if near:
                dm, p = min(near, key=lambda x: x[0])
                if dm <= POSSESS_M and p[0] != poss['tid'] and f['t'] - t_rel > 0.2 and nxt is None:
                    nxt = (f['t'], p[1], p[2], p[3])
    # a ball cannot get further from where it was released than MAX_APPARENT m/s allows: such points are a
    # different object.  Speed = distance from the release point over >= 0.3 s (single-frame jitter is not a kick)
    traj = [(t, u, d) for t, u, d in traj if math.hypot(u - p0[0], d - p0[1]) <= MAX_APPARENT * (t - t_rel) + 1.0]
    speeds = [math.hypot(u - p0[0], d - p0[1]) / (t - t_rel) for t, u, d in traj if 0.3 <= t - t_rel <= 1.2]
    vmax = max(speeds) if speeds else 0.0
    end = (traj[min(len(traj) - 1, 8)][1:] if traj else p0)
    airborne = vmax > 30                                   # ground projection of a ball in the air moves unnaturally fast
    in_box = lambda u, d: abs(u) <= BOX[0] and 0 <= d <= BOX[1]
    info = dict(ball_speed=round(vmax, 1), airborne=airborne, next_team=nxt[1] if nxt else '', end_u=round(end[0], 1),
                end_d=round(end[1], 1))
    if vmax >= KICK_SPEED or airborne:
        if heading_into(p0, end, GOAL_HALF + 2) and math.hypot(end[0] - p0[0], end[1] - p0[1]) > 3:
            return 'shot', info
        if in_box(*end) or (traj and any(in_box(u, d) for _, u, d in traj[:8])):
            return ('cross' if airborne else 'pass into box'), info
        if nxt and nxt[1] == team:
            return 'pass', info
        return 'kick', info
    if nxt and nxt[1] != team and nxt[0] - t_rel < 1.0:
        return 'lost', info
    if poss['entered_box']:
        return 'dribble into box', info
    if nxt and nxt[1] == team:
        return 'pass', info
    return 'kept', info


def analyze(data, half_split=None):
    meta, frames = data['meta'], data['frames']
    fps = meta['analysis_fps']
    s2, s3, s4 = [], [], []
    for st in stretches(frames):
        g = stretch_goal(st)
        if g is None:
            continue
        zones = make_zones(g)
        fr = build(st, g)
        track = [(f['t'], f['ball'][2], f['ball'][3]) for f in fr if f and f['ball'] and f['ball'][4]]
        # ---- stage 2: players in a zone
        run = None
        for f in fr:
            if f is None:
                continue
            inside = [(zone_of(p[2], p[3], zones), p) for p in f['players'] if p[1] != 'other']
            inside = [(z, p) for z, p in inside if z]
            if inside:
                if run and f['t'] - run['end'] <= 1.0:
                    run['end'] = f['t']; run['n'] += 1; run['zones'].update(z for z, _ in inside)
                    run['teams'].update(p[1] for _, p in inside); run['maxp'] = max(run['maxp'], len(inside))
                else:
                    if run and run['n'] >= MIN_PLAYER_FRAMES:
                        s2.append(run)
                    run = dict(goal=g, start=f['t'], end=f['t'], n=1, zones=collections.Counter(z for z, _ in inside),
                               teams=collections.Counter(p[1] for _, p in inside), maxp=len(inside))
        if run and run['n'] >= MIN_PLAYER_FRAMES:
            s2.append(run)
        # ---- stage 3: possession in a zone (+ stage 4 on release)
        cur = None
        for i, f in enumerate(fr):
            holder = None
            if f and f['ball']:
                bu, bd = f['ball'][:2]
                near = [(math.hypot(p[2] - bu, p[3] - bd), p) for p in f['players'] if p[1] != 'other']
                if near:
                    dm, p = min(near, key=lambda x: x[0])
                    if dm <= POSSESS_M:
                        holder = p
            same = holder and cur and holder[0] == cur['tid'] and f['t'] - cur['end'] <= 0.6
            if same:
                cur['end'] = f['t']; cur['n'] += 1; cur['i_end'] = i; cur['last_ball'] = f['ball'][:2]
                z = zone_of(holder[2], holder[3], zones, -0.5) or zone_of(f['ball'][0], f['ball'][1], zones, -0.5)
                if z:
                    cur['zone'] = cur['zone'] or z; cur['n_zone'] += 1
                if abs(holder[2]) < 9.16 and holder[3] <= BOX[1] and cur['n_zone'] > 0:
                    cur['entered_box'] = True                      # carried from the zone into the middle of the box
                continue
            if cur and (holder is None and f and f['t'] - cur['end'] <= 0.6):
                continue                                           # short loss of the ball detection
            if cur:
                finish(cur, fr, s3, s4)
                cur = None
            if holder:
                z = zone_of(holder[2], holder[3], zones, -0.5) or zone_of(f['ball'][0], f['ball'][1], zones, -0.5)
                cur = dict(goal=g, tid=holder[0], team=holder[1], start=f['t'], end=f['t'], n=1, i_end=i,
                           zone=z, n_zone=1 if z else 0, last_ball=f['ball'][:2], entered_box=False, start_pos=holder[2:4])
        if cur:
            finish(cur, fr, s3, s4)
        for e in s4:
            if 'ball_track' not in e and st[0]['t'] <= e['start'] <= st[-1]['t']:
                e['ball_track'] = [x for x in track if e['start'] - 3 <= x[0] <= e['end'] + 4]
    # ---- attacking team per goal (and half): the DEFENDING team stands deeper - its 4 players nearest
    # the goal line are closer to it than the attackers' 4 nearest (goalkeepers are 'other' and ignored)
    votes = collections.defaultdict(collections.Counter)
    for st in stretches(frames):
        g = stretch_goal(st)
        if g is None:
            continue
        for f in build(st, g)[::5]:
            if f is None:
                continue
            ds = {tm: sorted(p[3] for p in f['players'] if p[1] == tm)[:4] for tm in ('red', 'green')}
            if all(len(v) >= 3 for v in ds.values()):
                deeper = min(ds, key=lambda tm: np.mean(ds[tm]))
                half = 0 if half_split is None or f['t'] < half_split else 1
                votes[(g, half)]['green' if deeper == 'red' else 'red'] += 1
    att = {k: c.most_common(1)[0][0] for k, c in votes.items()}
    for p in s3 + s4:
        half = 0 if half_split is None or p['start'] < half_split else 1
        p['attacking'] = att.get((p['goal'], half)) == p['team']
    print('attacking-team votes:', {f'{g} half {h + 1}': dict(c) for (g, h), c in votes.items()})
    return s2, s3, s4, att


def finish(cur, fr, s3, s4):
    if cur['n'] < MIN_POSS_FRAMES or not cur['n_zone']:
        return
    s3.append(cur)
    action, info = classify(cur, fr, cur['i_end'], cur['team'])
    s4.append(dict(cur, action=action, **info))


SIGNIFICANT = {'shot', 'cross', 'pass into box', 'pass', 'dribble into box', 'kick'}


def render(events, data, video, out, offset=0.0, scale=1.0, pre=2.0, post=2.5):
    """One clip per event, drawn on the (possibly cut / rescaled) video."""
    os.makedirs(os.path.join(out, 'clips'), exist_ok=True)
    cap = cv2.VideoCapture(video); vfps = cap.get(cv2.CAP_PROP_FPS) or 30
    frames = data['frames']; times = np.array([f['t'] for f in frames])
    S = np.diag([scale, scale, 1.0])
    for k, e in enumerate(events, 1):
        t0, t1 = e['start'] - pre, e['end'] + post
        name = f"{k:03d}_{fmt_t(e['start']).replace(':', '-')[:-3]}_{e['zone']}_{e['team']}_{e['action'].replace(' ', '-')}.mp4"
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0, t0 - offset) * 1000)
        ok, img = cap.read()
        if not ok:
            continue
        h, w = img.shape[:2]
        vw = cv2.VideoWriter(os.path.join(out, 'clips', name), cv2.VideoWriter_fourcc(*'mp4v'), vfps, (w, h))
        zones = make_zones(e['goal'])
        while ok and cap.get(cv2.CAP_PROP_POS_MSEC) / 1000 + offset <= t1:
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000 + offset
            j = int(np.argmin(np.abs(times - t)))
            f = frames[j]
            if abs(times[j] - t) < 0.2 and e['goal'] in f['views']:
                W2I = S @ np.linalg.inv(f['views'][e['goal']])
                img = draw_zones(img, W2I, zones, {e['zone']: [1]} if e['start'] <= t <= e['end'] else {})
                tids = {tid for a_, b_, tid in e.get('touches', [(e['start'], e['end'], e['tid'])]) if a_ - 1 <= t <= b_ + 1}
                for p in f['persons']:
                    if p[4] in tids:
                        x1, y1, x2, y2 = [int(v * scale) for v in p[:4]]
                        cv2.rectangle(img, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3), (0, 255, 255), 2)
            trail = [(int(x * scale), int(y * scale)) for tt, x, y in e.get('ball_track', []) if t - 1.5 <= tt <= t]
            for a_, b_ in zip(trail, trail[1:]):
                cv2.line(img, a_, b_, (255, 255, 255), 2)
            if trail:
                cv2.circle(img, trail[-1], max(6, int(14 * scale)), (255, 255, 255), 2)
            lab = f"{e.get('label', e['action']).upper()}  {e['team']}  {e['zone']}  {fmt_t(t)[:-3]}"
            cv2.putText(img, lab, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, .8 * max(scale, .6), (0, 0, 0), 5)
            cv2.putText(img, lab, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, .8 * max(scale, .6), (0, 255, 255), 2)
            vw.write(img)
            ok, img = cap.read()
        vw.release()


MOMENT_GAP = 3.0
RANK = ['shot', 'cross', 'pass into box', 'dribble into box', 'pass', 'kick']


def moments(sig):
    """Touches of one play (same goal and team, < MOMENT_GAP s apart) -> one moment, named after its best action."""
    out = []
    for e in sorted(sig, key=lambda e: e['start']):
        m = out[-1] if out else None
        if m and m['goal'] == e['goal'] and m['team'] == e['team'] and e['start'] - m['end'] <= MOMENT_GAP:
            m['end'] = max(m['end'], e['end']); m['parts'].append(e)
            m['touches'].append((e['start'], e['end'], e['tid']))
            m['ball_track'] = sorted(set(m['ball_track']) | set(e.get('ball_track', [])))
        else:
            out.append(dict(goal=e['goal'], team=e['team'], zone=e['zone'], start=e['start'], end=e['end'], tid=e['tid'],
                            parts=[e], touches=[(e['start'], e['end'], e['tid'])], ball_track=list(e.get('ball_track', []))))
    for m in out:
        acts = [x['action'] for x in m['parts']]
        m['action'] = min(acts, key=RANK.index)
        m['label'] = m['action'] + (f" (+{len(acts) - 1})" if len(acts) > 1 else '')
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('detections'); ap.add_argument('--out', default='events_out')
    ap.add_argument('--half-split', type=float, default=3300, help='s: teams change ends here (0 = ignore)')
    ap.add_argument('--video', help='draw clips for the significant actions on this video')
    ap.add_argument('--video-offset', type=float, default=0, help='s: the video starts at this match time')
    ap.add_argument('--video-scale', type=float, default=1.0, help='video size / 1920')
    ap.add_argument('--all-teams', action='store_true', help='also clips for defenders')
    ap.add_argument('--tracker', choices=['viterbi', 'greedy'], default='viterbi', help='ball tracker')
    ap.add_argument('--only', help='clips only for moments of these actions, e.g. "shot" or "shot,cross"')
    a = ap.parse_args()
    global TRACKER; TRACKER = a.tracker
    data = load(a.detections); os.makedirs(a.out, exist_ok=True)
    vlen = data['frames'][-1]['t'] + 0.5
    if a.video:
        c = cv2.VideoCapture(a.video); vlen = c.get(7) / (c.get(5) or 30) + a.video_offset
    n0 = len(data['frames']); data['frames'] = [f for f in data['frames'] if f['t'] < MATCH_END]
    print(f'{n0 - len(data["frames"])} analysed frames after the final whistle ({fmt_t(MATCH_END)}) left out')
    s2, s3, s4, att = analyze(data, a.half_split or None)
    print('attacking team:', {f'{g} half {h + 1}': t for (g, h), t in att.items()})

    def write(name, rows, cols):
        with open(os.path.join(a.out, name), 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f); w.writerow(cols)
            for r in rows:
                w.writerow([fmt_t(r[c]) if c in ('start', 'end') else r.get(c, '') for c in cols])
    for r in s2:
        r['zones_'] = ' '.join(r['zones']); r['teams_'] = ' '.join(f'{t}:{n}' for t, n in r['teams'].items())
    gv = goal_views(data['frames'], vlen)
    with open(os.path.join(a.out, 'goal_view_times.csv'), 'w', newline='') as f:
        cols = ['reel', 'n', 'start', 'end', 'start_s', 'end_s', 'seconds', 'goal', 'half', 'keep_s', 'note']
        w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore'); w.writeheader(); w.writerows(gv)
    print('goal view times:', {k: f"{sum(r['seconds'] for r in gv if r['reel'] == k) / 60:.1f} min in "
                               f"{sum(1 for r in gv if r['reel'] == k)} stretches" for k in ('YES', 'NO', 'excluded')})
    write('stage2_players_in_zone.csv', s2, ['start', 'end', 'goal', 'zones_', 'teams_', 'maxp'])
    write('stage3_ball_in_zone.csv', s3, ['start', 'end', 'goal', 'zone', 'team', 'attacking', 'tid'])
    write('stage4_actions.csv', s4, ['start', 'end', 'goal', 'zone', 'team', 'attacking', 'action', 'ball_speed',
                                     'airborne', 'next_team', 'end_u', 'end_d', 'tid'])
    sig = [e for e in s4 if e['action'] in SIGNIFICANT and (e['attacking'] or a.all_teams)]
    print(f"stage 2: {len(s2)} stretches with players in a zone | stage 3: {len(s3)} possessions in a zone | "
          f"stage 4: {len(s4)} -> {len(sig)} significant actions {dict(collections.Counter(e['action'] for e in sig))}")
    moms = moments(sig)
    for m in moms:
        m['actions_'] = ', '.join(f"{fmt_t(x['start'])[2:-3]} {x['action']}" for x in m['parts'])
    write('stage4_moments.csv', moms, ['start', 'end', 'goal', 'zone', 'team', 'action', 'actions_'])
    print(f"   = {len(moms)} moments (actions less than {MOMENT_GAP:.0f} s apart are one play): "
          f"{dict(collections.Counter(m['action'] for m in moms))}")
    if a.video:
        keep = set(a.only.split(',')) if a.only else None
        render([m for m in moms if keep is None or m['action'] in keep], data, a.video, a.out, a.video_offset, a.video_scale)
        print('clips ->', os.path.join(a.out, 'clips'))


if __name__ == '__main__':
    main()
