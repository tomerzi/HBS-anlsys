#!/usr/bin/env python3
"""The red attack at 0:15:27-0:15:40 as a 16:9 video (designed and written at 2560x1440 by default).

Layout: the match video on the left, kept clean (players, ball, the assist zone); under it a strip with the
event of the moment, the ball's live numbers and a timeline of the move (ball height + numbered touches);
on the right the tactical map, the move in numbers, who has the ball and a feed of the touches.
Then four chapters, joined by whip transitions: the move in numbers, where it happened (zone heatmaps),
the analyst's page and the questions the video answers, in words.

All drawing helpers, the ball, the touches, the players on every frame and the numbers come from
demo_minimap.py (same folder); this file only lays them out.

  python demo_wide.py --out demo/attack_wide.mp4 [--slow 2] [--height 1080] [--still T --out pic.jpg]
"""
import argparse, math, os, pickle, subprocess

import cv2, numpy as np

import demo_minimap as dm
from demo_minimap import (BALL, BG, EST, EST_C, EST_BG, GOLD, GREEN, GREY, INK, MUTED, RED, TEAM, WHITE, ZONE,
                          AIR_M, BAR, BOX, D0, D1, U0, U1, FPS, UI, bgr, blend, dashed, ease, fmt, font, pill)
import analyze_events as ae
import draw_assist_clips as dac
import players_track as ptk
import gaze as gz

GAZE = None                                           # per frame {tid: (du, dd)}, from gaze.py
GAZE_PKL = os.path.join(dm.ROOT, 'demo', 'clip_gaze.pkl')
POSE_PKL = os.path.join(dm.ROOT, 'demo', 'clip_pose.pkl')
CONE_M, CONE_DEG = 3.4, 22

CW, CH = 2560, 1440                                   # the canvas
M = 28                                                # outer margin
VX, VY, VWD, VHT = M, M, 1792, 1008                   # where the match video sits
PX0, PX1 = VX + VWD + 28, CW - M                      # right panel
SY0, SY1 = VY + VHT + 24, CH - M                      # strip under the video
CARD = (20, 25, 34, 240)
CARD_HI = (28, 34, 46, 255)
TRANS_S = 0.45
OUTRO_S, HEAT_S, ANALYST_S, QA_S, GAZE_S, VISION_S = 4.0, 7.0, 8.0, 12.0, 9.0, 10.0
SR_CLIP = os.environ.get('SR_CLIP', '')                 # the clip after Real-ESRGAN, 1920x1080 (sr_frames.py)
CHAPTERS = ['המהלך', 'במספרים', 'איפה', 'ניתוח', 'מבט', 'לוח', 'תנועה', 'בעיטה', 'שאלות', 'הסיפור', 'הערך']


def back_out(x, s=1.7):
    """Ease with a small overshoot: the pop of cards and numbers."""
    x = min(max(x, 0.0), 1.0) - 1
    return 1 + (s + 1) * x ** 3 + s * x ** 2


def canvas():
    g = np.linspace(0, 1, CH)[:, None, None]
    top, bot = np.array(bgr((14, 18, 27)), np.float32), np.array(bgr((8, 10, 15)), np.float32)
    return (top * (1 - g) + bot * g).repeat(CW, 1).astype(np.uint8)


_BASE = None


def base():
    global _BASE
    if _BASE is None:
        _BASE = canvas()
    return _BASE.copy()


_MASK = None


def put_video(img, frame):
    """The match picture into its slot, with rounded corners."""
    global _MASK
    if _MASK is None:
        m = np.zeros((VHT, VWD), np.uint8)
        cv2.rectangle(m, (22, 0), (VWD - 22, VHT), 255, -1); cv2.rectangle(m, (0, 22), (VWD, VHT - 22), 255, -1)
        for c in ((22, 22), (VWD - 23, 22), (22, VHT - 23), (VWD - 23, VHT - 23)):
            cv2.circle(m, c, 22, 255, -1, cv2.LINE_AA)
        _MASK = (m.astype(np.float32) / 255)[..., None]
    v = cv2.resize(frame, (VWD, VHT), interpolation=cv2.INTER_AREA).astype(np.float32)
    roi = img[VY:VY + VHT, VX:VX + VWD].astype(np.float32)
    img[VY:VY + VHT, VX:VX + VWD] = (roi * (1 - _MASK) + v * _MASK).astype(np.uint8)


_VIG = None
_CL = cv2.createCLAHE(clipLimit=1.6, tileGridSize=(8, 8))
EXPO = 0.62   # one fixed exposure curve for the whole clip (lifts the median from ~0.27 to ~0.44, no flicker)


def light(img):
    """Brighter, cleaner light for the match: chroma noise smoothed (edge-preserving), soft local contrast,
    a fixed exposure lift with the highlights rolled off, luminance-only sharpening, vibrance on the
    dull colours, a touch less orange and a gentle vignette."""
    global _VIG
    lab8 = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab8[..., 1] = cv2.bilateralFilter(lab8[..., 1], 7, 12, 5)
    lab8[..., 2] = cv2.bilateralFilter(lab8[..., 2], 7, 12, 5)
    L8 = cv2.bilateralFilter(lab8[..., 0], 5, 10, 3)
    L = (0.6 * L8.astype(np.float32) + 0.4 * _CL.apply(L8).astype(np.float32)) / 255
    L = L ** EXPO
    L = L - 0.12 * np.clip(L - 0.85, 0, None) ** 1.3
    L = L + 0.10 * np.sin((L - 0.5) * np.pi) * (1 - np.abs(2 * L - 1))
    L = np.clip(L + 0.55 * (L - cv2.GaussianBlur(L, (0, 0), 1.3)) + 0.25 * (L - cv2.GaussianBlur(L, (0, 0), 10)), 0, 1)
    lab = lab8.astype(np.float32); lab[..., 0] = L * 255
    a, b = lab[..., 1] - 128, lab[..., 2] - 128
    v = 1.08 + 0.4 * (1 - np.clip(np.sqrt(a * a + b * b) / 50, 0, 1))
    lab[..., 1] = a * v + 128; lab[..., 2] = b * v - 2 + 128
    out = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR).astype(np.float32)
    if _VIG is None:
        _VIG = {}
    if out.shape[:2] not in _VIG:
        h, w = out.shape[:2]; yy, xx = np.mgrid[0:h, 0:w]
        r = ((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2
        _VIG[out.shape[:2]] = (1 - 0.07 * np.clip(r - 0.4, 0, 1))[..., None].astype(np.float32)
    return np.clip(out * _VIG[out.shape[:2]], 0, 255).astype(np.uint8)


def state(tr, ball, ev, t):
    """dm.state plus where each player is looking and who is looking at the ball."""
    st = dm.state(tr, ball, ev, t)
    if st is None:
        return None
    k = int(round((t - dm.T_START) * FPS))
    st['gaze'] = GAZE[k] if GAZE is not None and 0 <= k < len(GAZE) else {}
    b = st['b']
    if b and SHOT is not None and SHOT['tk'] <= t <= SHOT['sim']['T'][-1]:
        p, v, w, turn = shot_at(t)
        b = st['b'] = dict(b, X=float(p[0]), Y=float(p[1]), h=float(max(p[2] - sp.R, 0)), turn=turn)
    st['watch'] = gz.watching(st['players'], st['gaze'], (b['X'], b['Y']) if b else None)
    st['looks_at'] = gz.targets(st['players'], st['gaze'], (b['X'], b['Y']) if b else None)
    return st


def role(tm, u, d):
    """Who a pawn without a team is.  Checked by eye (a VLM pass over crops of every such player): the one in front
    of the goal is the defending goalkeeper, the one past the touchline carries a flag, the rest is the referee."""
    if tm != 'other':
        return tm
    if d < 6 and abs(u) < 9:
        return 'gk'
    if abs(u) > 33.5:
        return 'line'
    return 'ref'


ROLE_TXT = {'gk': 'שוער', 'line': 'עוזר שופט', 'ref': 'שופט'}


_HOLD = {}


def hold(key, t, fn, step=1.0):
    """fn(), sampled once per `step` seconds of t: a number on screen should stay long enough to be read."""
    q = math.floor(t / step + 1e-9)
    c = _HOLD.get(key)
    if c is None or c[0] != q:
        c = _HOLD[key] = (q, fn())
    return c[1]


PEAK = {}                                              # the top of each piece of the ball's flight


def flight_top(t, b):
    """How high this flight goes: one number for the whole flight, not a counter running with the ball."""
    if SHOT is not None and SHOT['tk'] <= t:
        if t < SHOT['bar_t']:
            s = SHOT['sim']; k = int(round((SHOT['bar_t'] - s['T'][0]) / sp.DT))
            return float(s['P'][:k, 2].max() - sp.R)
        if t < SHOT['land_t']:
            return SHOT['apex'] - sp.R
        return None
    return PEAK.get(b.get('piece'))


def cone_pts(u, d, v, radius, n=9):
    """The vision cone of a player on the pitch: apex at the feet, an arc of CONE_DEG each side."""
    a0 = math.atan2(v[1], v[0]); pts = [(u, d)]
    for i in range(n):
        a = a0 + math.radians(-CONE_DEG + 2 * CONE_DEG * i / (n - 1))
        pts.append((u + radius * math.cos(a), d + radius * math.sin(a)))
    return pts


def gaze_len(u, d, v, players, R, half=30):
    """How far a player's gaze mark may reach before it runs into another player: half the way to the nearest one ahead."""
    a0 = math.atan2(v[1], v[0]); L = R
    for _, _, u2, d2, *_ in players:
        dx, dy = u2 - u, d2 - d; dist = math.hypot(dx, dy)
        if dist < 0.3:
            continue
        da = abs((math.atan2(dy, dx) - a0 + math.pi) % (2 * math.pi) - math.pi)
        if da < math.radians(half):
            L = min(L, 0.5 * dist)
    return max(L, 0.9)


def arrow_pts(u, d, v, L, w=0.22, hw=0.6, hl=0.8):
    """A flat arrow on the grass: a thin shaft and a head, L metres from the feet."""
    n = math.hypot(*v) or 1; ex, ey = v[0] / n, v[1] / n; nx, ny = -ey, ex
    s0 = 0.35; s1 = max(L - hl, s0 + 0.1)
    P_ = [(s0, -w), (s1, -w), (s1, -hw), (L, 0), (s1, hw), (s1, w), (s0, w)]
    return [(u + a * ex + b * nx, d + a * ey + b * ny) for a, b in P_]


# ------------------------------------------------------------------ the match video: only what is on the pitch
def draw_video(img, st, t, calm=False):
    if not st:
        return img
    ov = img.copy()
    polys = {z: dm.zone_poly(st['W2I'], z, st['zones']) for z in st['zones_show']}
    for z, p in polys.items():
        if p is not None:
            cv2.fillPoly(ov, [p], bgr(ZONE))
    blend(img, ov, 0.26 if st.get('ball_zone') else 0.10)
    for z, p in polys.items():
        if p is not None:
            cv2.polylines(img, [p], True, bgr(ZONE), 5 if z in st['inside'] else 2, cv2.LINE_AA)
    pulse = 0.5 + 0.5 * math.sin(t * 9)
    pl = sorted(st['players'], key=lambda p: p[4][3])
    looks = []                                        # where each player looks: a cone on the grass, fading out
    for tid, tm, u, d, box in pl:
        v = st['gaze'].get(tid)
        if v is not None and tm != 'other':
            looks.append((np.array([(box[0] + box[2]) / 2, box[3]]), dm.to_img(st['W2I'], u, d), u, d, v, tm,
                          st.get('looks_at', {}).get(tid) == 'ball'))
    for on_ball in (() if calm else (False, True)):     # looking at the ball: solid; elsewhere: faint
        arr = img.copy(); outl = []
        for foot, base_, u, d, v, tm, ob in looks:
            if ob != on_ball:
                continue
            L = gaze_len(u, d, v, st['players'], CONE_M)
            p = np.array([foot + dm.to_img(st['W2I'], a, b_) - base_ for a, b_ in arrow_pts(u, d, v, L)], np.int32)
            cv2.fillPoly(arr, [p], bgr(TEAM[tm]), cv2.LINE_AA); outl.append(p)
        if outl:
            blend(img, arr, 0.85 if on_ball else 0.4)
            if on_ball:
                cv2.polylines(img, outl, True, bgr(INK), 1, cv2.LINE_AA)
    b = st['b']
    if b:
        pts = [(int(r['x']), int(r['y'])) for r in st['trail']]; n = len(pts)
        c = (int(b['x']), int(b['y']))
        ov = img.copy()
        for k, (p, q) in enumerate(zip(pts, pts[1:])):
            f = (k + 1) / max(n - 1, 1)
            if math.dist(q, c) < 22:
                if math.dist(p, c) < 22:
                    continue
                v = np.subtract(q, p); L = max(np.hypot(*v), 1e-6)
                q = tuple(int(x) for x in np.add(p, v * max(0.0, (math.dist(p, c) - 22) / L)))
            cv2.line(ov, p, q, bgr(BALL), max(1, int(1 + 4 * f)), cv2.LINE_AA)
        blend(img, ov, 0.75)
        if b['h'] > AIR_M:
            g = tuple(int(v) for v in dm.to_img(st['W2I'], b['X'], b['Y']))
            dashed(img, g, c, WHITE, 2, 10, 8)
            sh = img.copy(); cv2.ellipse(sh, g, (22, 8), 0, 0, 360, (0, 0, 0), -1, cv2.LINE_AA); blend(img, sh, 0.65)
            cv2.ellipse(img, g, (22, 8), 0, 0, 360, bgr(BALL), 2, cv2.LINE_AA)
        r = int(22 + 2 * (0.5 + 0.5 * math.sin(t * 6)))
        for a0 in (20, 110, 200, 290):
            cv2.ellipse(img, c, (r, r), 0, a0, a0 + 50, (10, 12, 16), 8, cv2.LINE_AA)
            cv2.ellipse(img, c, (r, r), 0, a0, a0 + 50, bgr(BALL), 4, cv2.LINE_AA)
        ov = img.copy(); cv2.circle(ov, c, r + 9, bgr(BALL), 1, cv2.LINE_AA); blend(img, ov, 0.45)
        ui = UI(img)
        lab = 1 - ease((t - dm.T_START - 2.5) / 0.5)
        if lab > 0:
            al = int(255 * lab)
            ui.d.line((c[0], c[1] - 30, c[0], c[1] - 52), fill=(*BALL, al), width=2)
            pill(ui, (c[0], c[1] - 68), 'הכדור', 18, INK, BALL, pad=(12, 5), alpha=al)
        if b['h'] > AIR_M:
            top = flight_top(t, b)
            if top:
                pill(ui, (c[0] + 36, c[1]), f'באוויר, עד כ-{top:.1f} מטר', 20, INK, BALL, 'lm', (12, 5))
        if st.get('ball_zone'):
            pill(ui, (VW_R - 24, 44), 'הכדור באזור ה-Assist', 26, INK, ZONE, 'rm', (18, 9))
        img = ui.done()
    ui = UI(img)
    if not calm:
      pill(ui, (24, 1080 - 34), 'חץ על הדשא: לאן השחקן מסתכל  ·  מלא: על הכדור  ·  שקוף: למקום אחר (הערכה מתנוחת הגוף)', 20, WHITE, (12, 15, 22), 'lm',
         (14, 7), alpha=215)
    return ui.done()


VW_R = 1920                                           # the video is drawn at 1920 wide before it is scaled


# ------------------------------------------------------------------ the strip under the video
def event_text(e):
    who = {'red': 'אדום', 'green': 'ירוק'}.get(e['team'])
    if e['kind'] == 'goalline':
        sub = 'הכדור פגע במשקוף'
    elif e['top'] > AIR_M and e['name'] != 'נגיעה באוויר':
        sub = f'{e["v"]:.0f} קמ״ש  ·  עד {e["top"]:.1f} מטר באוויר'
    else:
        sub = f'{e["v"]:.0f} קמ״ש  ·  {e["dist"]:.0f} מטר מהשער'
    return e['name'], who, sub


def strip(ui, st, t, ev, ball):
    t0, t1 = ball.rows[0]['t'], ball.rows[-1]['t']
    x0, x1, y0 = VX, VX + VWD, SY0
    # the event of the moment (right), slides up when a new one comes
    past = [e for e in ev if e['t'] <= t]
    ex0 = x1 - 900
    ui.card((ex0, y0, x1, y0 + 120), fill=CARD, r=22)
    if past:
        e = past[-1]; age = t - e['t']; k = back_out(age / 0.35); a = 255
        col = TEAM.get(e['team'], WHITE) if e['kind'] == 'touch' else BALL
        dy = int((1 - k) * 40)
        name, who, sub = event_text(e)
        ui.d.rounded_rectangle((x1 - 12, y0, x1, y0 + 120), 6, fill=(*col, 255))
        ui.d.ellipse((x1 - 96, y0 + 28 + dy, x1 - 40, y0 + 84 + dy), fill=(*col, a))
        ui.text(str(e['n']), (x1 - 68, y0 + 56 + dy), 30, INK, True, 'mm', a)
        ui.text(name + (f'  ·  {who}' if who else ''), (x1 - 116, y0 + 40 + dy), 38, WHITE, True, 'rm', a)
        ui.text(sub, (x1 - 116, y0 + 86 + dy), 24, (196, 202, 212), False, 'rm', a)
        if age < 0.25:                                     # a quick flash on a new touch
            ui.d.rounded_rectangle((ex0, y0, x1, y0 + 120), 22, outline=(*col, int(255 * (1 - age / 0.25))), width=4)
    else:
        ui.text('המהלך מתחיל', (x1 - 40, y0 + 60), 38, MUTED, True, 'rm')
    # the ball now (left): three live numbers
    b = st['b'] if st else None
    first = b is not None and b['piece'] == ball.rows[0]['piece']       # the fit's first piece has no trusted speed
    tiles = hold('strip', t, lambda: [('מהירות', f'{b["v"]:.0f}' if b and not first else '–', 'קמ״ש', WHITE),
             ('גובה', f'{b["h"]:.1f}' if b else '-', 'מטר', BALL if b and b['h'] > AIR_M else WHITE),
             ('מהשער', f'{math.hypot(b["X"], b["Y"]):.0f}' if b else '-', 'מטר', WHITE)])
    tw = (ex0 - 24 - x0 - 2 * 16) / 3
    for k, (lab, val, unit, col) in enumerate(tiles):
        r = ex0 - 24 - k * (tw + 16); l = r - tw
        ui.card((l, y0, r, y0 + 120), fill=CARD, r=22)
        ui.text(lab, (r - 22, y0 + 28), 21, MUTED, False, 'rm')
        ui.text(val, (l + 24, y0 + 72), 54, col, True, 'lm')
        ui.text(unit, (r - 22, y0 + 94), 21, MUTED, False, 'rm')
    timeline(ui, t, ev, ball, y0 + 136)


_PHASES = None


def phases(ev, ball):
    """The move in chapters: build-up, the assist zone, the shot."""
    global _PHASES
    if _PHASES is None:
        zones = dm.make_zones_B(); rows = ball.rows
        shot = next((e['t'] for e in ev if 'בעיטה' in e['name']), None)
        out = []
        for r in rows:
            if shot is not None and r['t'] >= shot:
                name = 'הבעיטה'
            elif dm.zone_of(r['X'], r['Y'], zones):
                name = 'באזור ה-Assist'
            else:
                name = 'בנייה' if not any(p[0] == 'באזור ה-Assist' for p in out) else 'מעבר'
            if out and out[-1][0] == name:
                out[-1][2] = r['t']
            else:
                out.append([name, r['t'], r['t']])
        _PHASES = [p for p in out if p[2] - p[1] > 0.25]
    return _PHASES


LOOK_COL = {'ball': BALL, 'rival': WHITE, 'mate': GREY, 'goal': ZONE, 'away': (90, 98, 116)}
PHASE_COL = {'בנייה': GOLD, 'באזור ה-Assist': ZONE, 'מעבר': GREY, 'הבעיטה': BALL}


def heat(c):
    """Closeness to goal 0..1 -> cool blue to hot red."""
    stops = [(0.0, (92, 156, 255)), (0.5, (255, 228, 60)), (1.0, (255, 77, 109))]
    for (a, ca), (b, cb) in zip(stops, stops[1:]):
        if c <= b:
            f = (c - a) / (b - a)
            return tuple(int(x + (y - x) * f) for x, y in zip(ca, cb))
    return stops[-1][1]


def timeline(ui, t, ev, ball, ty0, x0=VX, x1=VX + VWD, ty1=SY1):
    """The move on one line, read right to left like the text: its phases, how far the ball is from goal,
    and every touch by name. A line marks now."""
    t0, t1 = ball.rows[0]['t'], ball.rows[-1]['t']
    ui.card((x0, ty0, x1, ty1), fill=CARD, r=22)
    gx0, gx1 = x0 + 150, x1 - 40
    X = lambda tt: gx1 - (tt - t0) / (t1 - t0) * (gx1 - gx0)          # right to left
    # header: what this is and how to read it
    hy = ty0 + 26
    ui.text('ציר המהלך', (x1 - 24, hy), 24, WHITE, True, 'rm')
    lx = x1 - 24 - ui.d.textlength('ציר המהלך', font=font(24, True)) - 36
    for i in range(30):
        ui.d.line((lx - 60 + i * 2, hy, lx - 58 + i * 2, hy), fill=(*heat(1 - i / 29), 255), width=5)
    ui.text('הקו: עד כמה הכדור קרוב לשער', (lx - 72, hy), 18, MUTED, False, 'rm')
    lx -= 72 + ui.d.textlength('הקו: עד כמה הכדור קרוב לשער', font=font(18)) + 30
    ui.d.ellipse((lx - 14, hy - 7, lx, hy + 7), fill=(*RED, 255))
    ui.text('עיגול: נגיעה, בצבע הקבוצה', (lx - 22, hy), 18, MUTED, False, 'rm')
    ui.text(f'שנייה {max(0.0, min(t, t1) - t0):.0f} מתוך {t1 - t0:.0f}', (x0 + 24, hy), 20, WHITE, True, 'lm')
    # phases
    by = ty0 + 46
    for name, a, b in phases(ev, ball):
        on = a <= t <= b + 0.05; col = PHASE_COL.get(name, GREY); xa, xb = X(b) + 3, X(a) - 3
        ui.d.rounded_rectangle((xa, by, xb, by + 24), 12, fill=(*col, 255 if on else 70) if t >= a else (40, 46, 58, 255))
        if xb - xa > ui.d.textlength(name, font=font(17, True)) + 16:
            ui.text(name, ((xa + xb) / 2, by + 12), 16, INK if on else (WHITE if t >= a else MUTED), True, 'mm')
    # distance to goal: the higher, the closer; guide lines in metres
    ca, cb = by + 36, ty1 - 44
    rows = ball.rows
    D = [math.hypot(r['X'], r['Y']) for r in rows]
    DMAX = 35.0
    Y = lambda dd: ca + min(dd, DMAX) / DMAX * (cb - ca)
    for m_ in (10, 20, 30):
        ui.d.line((gx0, Y(m_), gx1, Y(m_)), fill=(44, 50, 62, 255), width=1)
        ui.text(f'{m_} מ׳ מהשער', (x0 + 24, Y(m_)), 15, MUTED, False, 'lm')
    for r0, r1, d0, d1 in zip(rows, rows[1:], D, D[1:]):
        xa, xb = X(r0['t']), X(r1['t'])
        if r0['t'] <= t:
            col = heat(max(0.0, min(1.0, (34 - d0) / 28)))
            ui.d.polygon([(xa, Y(d0)), (xb - 0.6, Y(d1)), (xb - 0.6, cb), (xa, cb)], fill=(*col, 60))
            ui.d.line((xa, Y(d0), xb, Y(d1)), fill=(*col, 255), width=4)
        else:
            ui.d.line((xa, Y(d0), xb, Y(d1)), fill=(58, 64, 78, 255), width=2)
    ui.d.line((gx0, cb, gx1, cb), fill=(70, 76, 88, 255), width=2)
    # touches, named; when names would collide the latest touch keeps its name
    cur = max((q for q in ev if q['t'] <= t), key=lambda q: q['t'], default=None)
    order = ([cur] if cur else []) + sorted((e for e in ev if e is not cur), key=lambda e: -e['t'] if e['t'] <= t else e['t'] - 1e3)
    taken = []
    for e in order:
        lab = 'משקוף' if e['kind'] == 'goalline' else e['name']; x = X(e['t'])
        w = ui.d.textlength(lab, font=font(16, e is cur)) / 2 + 10
        if all(x + w < a or x - w > b for a, b in taken):
            taken.append((x - w, x + w)); on = e['t'] <= t
            ui.text(lab, (x, cb + 26), 16, WHITE if on else MUTED, e is cur, 'mm', 255 if on else 150)
    for e in ev:
        col = TEAM.get(e['team'], WHITE) if e['kind'] == 'touch' else BALL
        on = e['t'] <= t; x = X(e['t']); rr = 12 if on else 9
        ui.d.ellipse((x - rr, cb - rr, x + rr, cb + rr), fill=(*col, 255) if on else (30, 35, 46, 255), outline=(*col, 255), width=3)
        ui.text(str(e['n']), (x, cb), 13 if on else 11, INK if on else col, True, 'mm')
    # now
    if t0 <= t <= t1:
        k = min(range(len(rows)), key=lambda i: abs(rows[i]['t'] - t)); d_ = D[k]; xn = X(t)
        c = heat(max(0.0, min(1.0, (34 - d_) / 28)))
        ui.d.line((xn, by + 34, xn, cb), fill=(*WHITE, 230), width=2)
        ui.d.ellipse((xn - 9, Y(d_) - 9, xn + 9, Y(d_) + 9), fill=(*c, 255), outline=(*WHITE, 255), width=3)
        right = xn > gx0 + 220
        pill(ui, (xn + (-18 if right else 18), Y(d_)), f'עכשיו: {hold("tl", t, lambda: round(d_)):.0f} מ׳ מהשער', 17, INK, c, 'rm' if right else 'lm', (10, 4))


# ------------------------------------------------------------------ the right panel
class Panel:
    def __init__(self, ball, ev):
        self.ball, self.ev = ball, ev
        s = (PX1 - PX0 - 16) / (U1 - U0)
        self.P = dm.Pitch(PX0 + 8, 150, s)

    def map(self, img, st, t, by_target=False):
        P = self.P
        cv2.rectangle(img, (P.ox - 8, P.oy - 8), (P.ox + P.pw + 8, P.oy + P.ph + 8), bgr((24, 30, 40)), -1)
        P.grass(img)
        if st is None:
            P.lines(img); return None
        P.zones(img, st['zones_show'], st['inside'])
        un = P.unseen_mask(st['W2I']); P.unseen(img, un)
        P.lines(img); P.zone_edges(img, st['zones_show'], st['inside'])
        if st['last_def'] is not None:
            dashed(img, P.px(U1 - 1, st['last_def']), P.px(U0 + 1, st['last_def']), GREEN, 2, 14, 10)
        b = st['b']
        path = [r for r in self.ball.rows if r['t'] <= t]
        ov = img.copy()
        for p, q in zip(path, path[1:]):
            if p['piece'] == q['piece']:
                cv2.line(ov, P.px(p['X'], p['Y']), P.px(q['X'], q['Y']), bgr(BALL), 3, cv2.LINE_AA)
        blend(img, ov, 0.55)
        pulse = 0.5 + 0.5 * math.sin(t * 9)
        ov = img.copy()
        for tid, tm, u, d, _ in st['players']:
            v = st.get('gaze', {}).get(tid)
            if v is None or tm == 'other' or not (U0 <= u <= U1 and D0 <= d <= D1):
                continue
            col = LOOK_COL.get(st.get('looks_at', {}).get(tid), GREY) if by_target else TEAM[tm]
            cv2.fillPoly(ov, [np.array([P.px(a, b_) for a, b_ in cone_pts(u, d, v, gaze_len(u, d, v, st['players'], 7.0 if by_target else 5.5, CONE_DEG + 8))], np.int32)],
                         bgr(col), cv2.LINE_AA)
        blend(img, ov, 0.62 if by_target else 0.42)
        for tid, tm, u, d, _ in sorted(st['players'], key=lambda p: p[1] == 'red'):
            if not (U0 <= u <= U1 and D0 <= d <= D1):
                continue
            c = P.px(u, d)
            cv2.circle(img, (c[0] + 2, c[1] + 3), 12, (6, 8, 10), -1, cv2.LINE_AA)
            cv2.circle(img, c, 12, bgr(TEAM[tm]), -1, cv2.LINE_AA); cv2.circle(img, c, 12, bgr(WHITE), 2, cv2.LINE_AA)
            if tid == st['holder']:
                cv2.circle(img, c, int(18 + 5 * pulse), bgr(WHITE), 3, cv2.LINE_AA)
        c = None
        if b:
            g = P.px(b['X'], b['Y']); c = g
            if b['h'] > AIR_M:
                sh = img.copy(); cv2.ellipse(sh, g, (13, 5), 0, 0, 360, (0, 0, 0), -1, cv2.LINE_AA); blend(img, sh, 0.7)
                c = (g[0], max(g[1] - int(min(b['h'], 8) * 6) - 6, P.oy + 12))
                dashed(img, g, c, BALL, 2, 5, 4)
            dm.glow(img, c, 14, BALL, 0.8)
        return c

    def draw(self, img, st, t):
        P = self.P
        c = self.map(img, st, t)
        ui = UI(img)
        for e in self.ev:
            if e['t'] <= t:
                x, y = P.px(e['X'], e['Y'])
                col = TEAM.get(e['team'], WHITE) if e['kind'] == 'touch' else BALL
                ui.d.ellipse((x - 11, y - 11, x + 11, y + 11), fill=(*col, 240), outline=(*INK, 255), width=2)
                ui.text(str(e['n']), (x, y), 13, INK, True, 'mm')
        if c:
            dm.ball_icon(ui, c, 11)
        if st and st['last_def'] is not None:
            a = P.px(U1 - 1, st['last_def'])
            pill(ui, (a[0] + 4, a[1]), 'קו ההגנה', 14, INK, GREEN, 'lm', (8, 4))
        ui.text('השער', P.px(0, -2.6), 14, WHITE, True, 'mm')
        # header
        ui.text('מבט מלמעלה', (PX1, 52), 40, WHITE, True, 'rm')
        ui.text('השער למעלה  ·  משולש: כיוון המבט  ·  מקווקו: לא נראה', (PX1, 100), 20, MUTED, False, 'rm')
        pill(ui, (PX0, 58), 'מיקומים משוערים', 17, EST_C, EST_BG, 'lm', (12, 6), outline=(*EST_C, 200))
        if st:
            self.below(ui, st, t)
        return ui.done()

    def below(self, ui, st, t):
        P = self.P; x0, x1 = PX0, PX1
        y = P.oy + P.ph + 26
        s = st['so_far']; b = st['b']
        c = dac.tactics.counts({**st, 'ball': (b['X'], b['Y']) if b else None})
        tw = (x1 - x0 - 16) / 2
        tiles = [('נגיעות', f'{s["touches"]}', WHITE), ('מהירות שיא, קמ״ש', f'{s["vmax"]:.0f}', WHITE),
                 ('גובה שיא, מטר', f'{s["hmax"]:.1f}', BALL), ('ברחבה, אדום מול ירוק', None, WHITE)]
        for k, (lab, val, col) in enumerate(tiles):
            r = x1 - (k % 2) * (tw + 16); l = r - tw; yy = y + (k // 2) * 128
            ui.card((l, yy, r, yy + 112), fill=CARD, r=18)
            ui.text(lab, (r - 18, yy + 28), 19, MUTED, False, 'rm')
            if val is None:
                ui.text(str(c['red_in_box']), (r - 18, yy + 76), 46, RED, True, 'rm')
                ui.text('מול', (r - 74, yy + 78), 19, MUTED, False, 'rm')
                ui.text(str(c['green_in_box']), (r - 124, yy + 76), 46, GREEN, True, 'rm')
            else:
                ui.text(val, (r - 18, yy + 76), 46, col, True, 'rm')
        y += 2 * 128 + 4
        # who has the ball, is it in an assist zone
        hold = None
        if st['holder'] is not None:
            hold = next((tm for tid, tm, *_ in st['players'] if tid == st['holder']), None)
        ui.card((x0, y, x1, y + 84), fill=CARD, r=18)
        txt = {'red': ('האדומים', RED), 'green': ('הירוקים', GREEN)}.get(hold, ('אף שחקן, הכדור בתנועה', MUTED))
        ui.text('הכדור אצל', (x1 - 18, y + 42), 22, MUTED, False, 'rm')
        ui.text(txt[0], (x1 - 150, y + 42), 30, txt[1], True, 'rm')
        if st.get('ball_zone'):
            pill(ui, (x0 + 16, y + 42), 'באזור Assist', 20, INK, ZONE, 'lm', (12, 6))
        y += 100
        # where each team is looking, now
        ui.card((x0, y, x1, y + 182), fill=CARD, r=18)
        ui.text('לאן מסתכלים עכשיו', (x1 - 18, y + 28), 22, WHITE, True, 'rm')
        lx = x1 - 18
        for tg in ('ball', 'rival', 'mate', 'goal', 'away'):
            ui.d.ellipse((lx - 14, y + 153, lx, y + 167), fill=(*LOOK_COL[tg], 255))
            ui.text(gz.TARGET_HE[tg], (lx - 20, y + 160), 16, MUTED, False, 'rm')
            lx -= 44 + ui.d.textlength(gz.TARGET_HE[tg], font=font(16))
        for j, (tm, col, name) in enumerate((('red', RED, 'אדום'), ('green', GREEN, 'ירוק'))):
            yy = y + 70 + j * 46
            ui.text(name, (x1 - 18, yy), 22, col, True, 'rm')
            cnt = {}
            for tid, tg in st.get('looks_at', {}).items():
                if any(p[0] == tid and p[1] == tm for p in st['players']):
                    cnt[tg] = cnt.get(tg, 0) + 1
            n = sum(cnt.values()); bx1 = x1 - 90; bx0 = x0 + 230
            ui.d.rounded_rectangle((bx0, yy - 11, bx1, yy + 11), 11, fill=(34, 40, 52, 255))
            xx = bx1
            for tg in ('ball', 'rival', 'mate', 'goal', 'away'):
                if cnt.get(tg) and n:
                    w_ = (bx1 - bx0) * cnt[tg] / n
                    ui.d.rounded_rectangle((min(xx - w_ + 2, xx - 1), yy - 11, xx, yy + 11), 6, fill=(*LOOK_COL[tg], 255))
                    if w_ > 26:
                        ui.text(str(cnt[tg]), (xx - w_ / 2, yy), 16, INK, True, 'mm')
                    xx -= w_
            top = max(cnt, key=cnt.get) if cnt else None
            ui.text(f'הכי הרבה: {gz.TARGET_HE[top]}' if top else 'לא ידוע', (bx0 - 14, yy), 17, MUTED, False, 'rm')
        y += 198
        # feed of the touches so far, newest on top
        ui.card((x0, y, x1, CH - M), fill=CARD, r=18)
        ui.text('הנגיעות עד עכשיו', (x1 - 18, y + 32), 22, WHITE, True, 'rm')
        past = [e for e in self.ev if e['t'] <= t][::-1]
        rows_fit = int((CH - M - y - 64) // 62)
        for k, e in enumerate(past[:rows_fit]):
            yy = y + 84 + k * 62
            age = t - e['t']; dx = int((1 - back_out(age / 0.35)) * 60) if k == 0 else 0
            col = TEAM.get(e['team'], WHITE) if e['kind'] == 'touch' else BALL
            name, who, sub = event_text(e)
            ui.d.ellipse((x1 - 52 + dx, yy - 18, x1 - 16 + dx, yy + 18), fill=(*col, 255))
            ui.text(str(e['n']), (x1 - 34 + dx, yy), 18, INK, True, 'mm')
            ui.text(name + (f' · {who}' if who else ''), (x1 - 66 + dx, yy - 9), 24, WHITE, True, 'rm', 255 if k == 0 else 200)
            ui.text(sub, (x1 - 66 + dx, yy + 17), 17, MUTED, False, 'rm', 255 if k == 0 else 180)
        if not past:
            ui.text('עוד אין נגיעות', (x1 - 18, y + 84), 22, MUTED, False, 'rm')


# ------------------------------------------------------------------ one frame of the move
def frame_of(img720, t, ctx):
    tr, ball, ev, panel = ctx['tr'], ctx['ball'], ctx['ev'], ctx['panel']
    st = state(tr, ball, ev, t)
    v = light(cv2.resize(img720, (1920, 1080), interpolation=cv2.INTER_CUBIC))
    v = draw_video(v, st, t)
    img = base()
    put_video(img, v)
    img = panel.draw(img, st, t)
    ui = UI(img)
    strip(ui, st, t, ev, ball)
    return ui.done()



# ------------------------------------------------------------------ the first look: calm, the mini map in front
CVX, CVY, CVW, CVH = 28, 132, 1296, 729
CP_S = min((CW - 28 - (CVX + CVW + 40) - 16) / (U1 - U0), (CVH - 16) / (D1 - D0))


def gaze_method(ui, box, a=255):
    """How the gaze ray is found, in four steps, with a small drawing."""
    x0, y0, x1, y1 = box
    ui.card(box, fill=CARD, r=22)
    ui.text('איך נקבעת קרן המבט', (x1 - 26, y0 + 36), 26, WHITE, True, 'rm', a)
    steps = ['מודל תנוחה מאתר אצל כל שחקן 17 נקודות בגוף',
             'מיקום האף, העיניים והאוזניים ביחס לכתפיים מראה לאן הפנים פונות',
             'הכיוון מועבר מהתמונה אל המגרש ומוחלק לאורך זמן',
             'קרן מלאה: מסתכל על הכדור (בטווח של 35°). קרן שקופה: מסתכל למקום אחר']
    for i, l_ in enumerate(steps):
        y = y0 + 76 + i * 34
        ui.d.ellipse((x1 - 52, y - 13, x1 - 26, y + 13), fill=(*BALL, a))
        ui.text(str(i + 1), (x1 - 39, y), 16, INK, True, 'mm', a)
        ui.text(l_, (x1 - 64, y), 20, (206, 212, 220), False, 'rm', a)
    # the drawing: shoulders, head, nose and the ray
    cx, cy = x0 + 110, y0 + 100
    ui.d.line((cx - 44, cy + 40, cx + 44, cy + 40), fill=(*WHITE, a), width=5)
    for dx in (-44, 44):
        ui.d.ellipse((cx + dx - 7, cy + 33, cx + dx + 7, cy + 47), fill=(*WHITE, a))
    ui.d.ellipse((cx - 24, cy - 24, cx + 24, cy + 24), outline=(*WHITE, a), width=4)
    for ex in (-10, 10):
        ui.d.ellipse((cx + ex - 4 + 8, cy - 8, cx + ex + 4 + 8, cy), fill=(*WHITE, a))
    ui.d.ellipse((cx + 22, cy + 2, cx + 32, cy + 12), fill=(*BALL, a))
    ui.d.polygon([(cx + 30, cy + 7), (cx + 96, cy - 18), (cx + 96, cy + 32)], fill=(*GREEN, int(a * 0.6)))
    ui.text('אף', (cx + 27, cy + 30), 15, BALL, True, 'mm', a)
    ui.text('כתפיים', (cx, cy + 66), 15, MUTED, False, 'mm', a)


def calm_card(ui, box, head, big, sub, col, a=255):
    x0, y0, x1, y1 = box
    ui.card(box, fill=CARD, r=22)
    ui.d.rounded_rectangle((x1 - 10, y0, x1, y1), 5, fill=(*col, a))
    ui.text(head, (x1 - 30, y0 + 36), 22, MUTED, False, 'rm', a)
    ui.text(big, (x1 - 30, y0 + 98), 46, col, True, 'rm', a)
    ui.text(sub, (x1 - 30, y0 + 152), 21, (200, 206, 214), False, 'rm', a)


def frame_calm(img_src, t, ctx):
    """The first time the real scene is shown: the video quiet, the map large, a few slow numbers."""
    tr, ball, ev, panel = ctx['tr'], ctx['ball'], ctx['ev'], ctx['panel']
    st = state(tr, ball, ev, t)
    v = light(cv2.resize(img_src, (1920, 1080), interpolation=cv2.INTER_CUBIC))
    v = draw_video(v, st, t, calm=True)
    img = base()
    put_at(img, v, CVX, CVY, CVW, CVH, r=22)
    pw_ = int((U1 - U0) * CP_S)
    P_old = panel.P; panel.P = dm.Pitch((CVX + CVW + 40 + CW - 28) // 2 - pw_ // 2, CVY + 8, CP_S)
    P = panel.P
    c = panel.map(img, st, t)
    panel.P = P_old
    ui = UI(img)
    for e in ev:
        if e['t'] <= t:
            x, y = P.px(e['X'], e['Y']); col = TEAM.get(e['team'], WHITE) if e['kind'] == 'touch' else BALL
            ui.d.ellipse((x - 14, y - 14, x + 14, y + 14), fill=(*col, 240), outline=(*INK, 255), width=2)
            ui.text(str(e['n']), (x, y), 16, INK, True, 'mm')
    if c:
        dm.ball_icon(ui, c, 13)
    if st and st['last_def'] is not None:
        a_ = P.px(U1 - 1, st['last_def'])
        pill(ui, (a_[0] + 4, a_[1]), 'קו ההגנה', 16, INK, GREEN, 'lm', (8, 4))
    ui.text('השער', P.px(0, -2.6), 16, WHITE, True, 'mm')
    ui.text('המהלך, מלמעלה', (CW - 28, 56), 50, WHITE, True, 'rm')
    ui.text('כל נקודה היא שחקן, והמשולש מראה לאן הוא מסתכל  ·  השער למעלה  ·  מקווקו: אזור שהמצלמה לא רואה', (CW - 28, 104), 22,
            (200, 206, 214), False, 'rm')
    chapter_bar(ui, 0)
    # slow numbers: they change twice a second, not every frame
    tq = math.floor(t)
    sq = state(tr, ball, ev, tq) or st
    y0 = CVY + CVH + 22; y1 = y0 + 200
    past = [e for e in ev if e['t'] <= t]
    xs = [CW - 28]; wd = [560, 430, 430]
    boxes = []
    for w_ in wd:
        boxes.append((xs[-1] - w_, y0, xs[-1], y1)); xs.append(xs[-1] - w_ - 20)
    if past:
        e = past[-1]; name, who, sub = event_text(e)
        calm_card(ui, boxes[0], 'עכשיו', name, (who + '  ·  ' if who else '') + sub,
                  TEAM.get(e['team'], WHITE) if e['kind'] == 'touch' else BALL)
    else:
        calm_card(ui, boxes[0], 'עכשיו', 'המהלך מתחיל', 'מסירה ראשונה באגף', WHITE)
    n, of = sq['watch']['green'] if sq else (0, 0)
    calm_card(ui, boxes[1], 'מגנים שמסתכלים על הכדור', f'{n} מתוך {of}',
              'רוב ההגנה עוקבת אחרי הכדור' if of and n / of >= 0.6 else 'רוב ההגנה מסתכלת למקום אחר', GREEN)
    if sq:
        bq = sq['b']; cc = dac.tactics.counts({**sq, 'ball': (bq['X'], bq['Y']) if bq else None})
        calm_card(ui, boxes[2], 'ברחבה עכשיו', f'{cc["red_in_box"]} מול {cc["green_in_box"]}', 'תוקפים מול מגנים', RED)
    gaze_method(ui, (CVX, y0, xs[-1], y1))
    timeline(ui, t, ev, ball, y1 + 22, CVX, CW - 28, CH - 28)
    return ui.done()

# ------------------------------------------------------------------ chapters
def chapter_bar(ui, k, a=255):
    """Where we are: small chips at the top left, the current one lit."""
    x = M
    for i, name in list(enumerate(CHAPTERS))[::-1]:          # read right to left: the first chapter on the right
        on = i == k
        w = pill(ui, (x, 52), name, 20, INK if on else MUTED, BALL if on else (32, 38, 50), 'lm', (16, 8), alpha=a)
        x += w + 10


def page_bg(last):
    img = cv2.GaussianBlur((last * 0.16).astype(np.uint8), (0, 0), 18)
    return img


def title(ui, k, head, sub, a):
    ui.text(head, (CW - 60, 72), 64, WHITE, True, 'rm', a)
    ui.text(sub, (CW - 60, 140), 28, (200, 206, 214), False, 'rm', a)
    chapter_bar(ui, k, a)


def page_numbers(last, f, ev, ball):
    img = page_bg(last); ui = UI(img); a = int(255 * ease(f / 0.1))
    title(ui, 1, 'המהלך במספרים', '13 שניות, מהמסירה הראשונה ועד הפגיעה במשקוף', a)
    rows = ball.rows
    touches = sum(e['kind'] == 'touch' for e in ev)
    vmax = max(r['v'] for r in rows if r['piece'] != rows[0]['piece'])
    hmax = max(r['h'] for r in rows)
    if SHOT:
        hmax = max(hmax, SHOT['apex'] - sp.R)                 # after the crossbar, from the physics
    dist = sum(math.dist((p['X'], p['Y']), (q['X'], q['Y'])) for p, q in zip(rows, rows[1:]) if p['piece'] == q['piece'])
    tiles = [(touches, '{:.0f}', 'נגיעות בכדור', WHITE), (vmax, '{:.0f}', 'קמ״ש, הבעיטה החזקה', BALL),
             (hmax, '{:.1f}', 'מטר, הגובה המרבי של הכדור', BALL), (dist, '{:.0f}', 'מטר שהכדור עבר', WHITE)]
    tw, gap = 520, 36; xr = CW // 2 + (4 * tw + 3 * gap) // 2
    for k, (val, fmt_, lab, col) in enumerate(tiles):
        g = back_out((f - 0.06 * k) / 0.22); x2 = xr - k * (tw + gap); x1 = x2 - tw
        y = 420 + int((1 - g) * 80); ak = int(255 * min(1, max(0, (f - 0.06 * k) / 0.12)))
        ui.card((x1, y, x2, y + 330), fill=(22, 27, 37, int(240 * ak / 255)), r=30)
        ui.d.rounded_rectangle((x1, y, x2, y + 10), 5, fill=(*col, ak))
        cnt = val * ease((f - 0.06 * k) / 0.45)                       # numbers count up
        ui.text(fmt_.format(cnt), ((x1 + x2) // 2, y + 150), 120, col, True, 'mm', ak)
        ui.text(lab, ((x1 + x2) // 2, y + 270), 30, WHITE, False, 'mm', ak)
    if any(e['kind'] == 'goalline' for e in ev):
        g = back_out((f - 0.4) / 0.25); ak = int(255 * min(1, max(0, (f - 0.4) / 0.12)))
        w = 1500; y = 860 + int((1 - g) * 50)
        ui.card((CW // 2 - w // 2, y, CW // 2 + w // 2, y + 110), fill=(*BALL, ak), r=55)
        ui.text(f'והסיום: הכדור פוגע במשקוף ועף לגובה של כ-{(SHOT["apex"] - sp.R) if SHOT else 7:.0f} מטר', (CW // 2, y + 55), 40, INK, True, 'mm', ak)
    ag = int(255 * ease((f - 0.55) / 0.2))
    ui.text(EST, (CW // 2, 1100), 30, EST_C, False, 'mm', ag)
    ui.text('הכדור: תיוג ידני ופיזיקה  ·  השחקנים: זיהוי אוטומטי בכל פריים  ·  HBS-anlsys', (CW // 2, 1160), 26,
            MUTED, False, 'mm', ag)
    return ui.done()


def cell_counts(pts, n):
    """Average number of points in each of the 4 x 5 squares per analysed frame."""
    S = dm.cell_shares(pts) * len(pts)
    return S / max(n, 1)


def grid_frame(ui, P, a, row_x):
    """Named rows on the right of the pitch, named columns above it."""
    for d0, d1, name in dm.ROWS:
        y = (P.px(0, max(d0, D0))[1] + P.px(0, d1)[1]) // 2
        ui.text(name, (row_x, y), 24, (206, 212, 220), True, 'rm', a)
    for u0, u1, name in dm.COLS:
        x = (P.px(u1, 0)[0] + P.px(u0, 0)[0]) // 2
        ui.text(name, (x, P.oy - 24), 21, (176, 184, 196), False, 'mm', a)


def grid_lines(img, P):
    for d0, _, _ in dm.ROWS[1:]:
        cv2.line(img, P.px(U1, d0), P.px(U0, d0), (120, 136, 132), 2, cv2.LINE_AA)
    for u0, _, _ in dm.COLS[:-1]:
        cv2.line(img, P.px(u0, D0), P.px(u0, D1), (120, 136, 132), 2, cv2.LINE_AA)


def page_where(last, A, ev, f):
    img = page_bg(last)
    s = 14.0; pw, ph = int((U1 - U0) * s), int((D1 - D0) * s)
    oy = 350
    PR = dm.Pitch(CW - 60 - 170 - pw, oy, s)                 # right: who had more players where
    PL = dm.Pitch(PR.ox - 70 - 170 - pw, oy, s)              # left: where the ball was
    US = dm.cell_unseen(A['unseen'])
    n = A.get('nframes') or 1
    R, G = cell_counts(A['red'], n), cell_counts(A['green'], n)
    BS = dm.cell_shares(A['ball'])
    for P in (PR, PL):
        cv2.rectangle(img, (P.ox - 10, P.oy - 10), (P.ox + P.pw + 10, P.oy + P.ph + 10), bgr((24, 30, 40)), -1)
        P.grass(img)
    # map 1: each square in the colour of the team that had more players there
    k_in = ease((f - 0.1) / 0.4)
    ov = img.copy()
    for i, (d0, d1, _) in enumerate(dm.ROWS):
        for j, (u0, u1, _) in enumerate(dm.COLS):
            r, g = R[i, j], G[i, j]
            if r + g < 0.05:
                continue
            diff = r - g
            col = GREY if abs(diff) < 0.25 else (RED if diff > 0 else GREEN)
            k = (0.30 + 0.70 * min(1.0, abs(diff) / 2.0)) * k_in
            c = np.array(bgr(col), np.float32) * k + np.array(bgr(dm.PITCH_B), np.float32) * (1 - k)
            p, q = PR.px(u1, max(d0, D0)), PR.px(u0, d1)
            cv2.rectangle(ov, (p[0] + 2, p[1] + 2), (q[0] - 2, q[1] - 2), tuple(int(v) for v in c), -1)
    blend(img, ov, 0.9)
    # map 2: the ball, shaded by time, with its path and the touches
    dm.heat_grid(img, None, PL, BS, US, BALL, 255, f)
    for P in (PR, PL):
        P.unseen(img, P.mask_from_grid(A['unseen']) > 0.5); P.lines(img); grid_lines(img, P)
    pts = [PL.px(max(U0, min(U1, u)), max(D0, min(D1, d))) for u, d in A['ball']]
    m = int(len(pts) * min(1.0, max(0.0, (f - 0.25) / 0.45)))
    if m > 1:
        cv2.polylines(img, [np.array(pts[:m], np.int32)], False, (255, 255, 255), 3, cv2.LINE_AA)
    ui = UI(img); a = int(255 * ease(f / 0.1))
    title(ui, 2, 'איפה המהלך התרחש',
          'המגרש מחולק ל-20 אזורים. מימין: לאיזו קבוצה היו יותר שחקנים בכל אזור. משמאל: היכן היה הכדור. השער למעלה', a)
    a2 = int(255 * ease((f - 0.08) / 0.2))
    for P, head, sub, col in ((PR, 'מי שלט בכל אזור', 'מספר השחקנים הממוצע: אדום למעלה, ירוק למטה', WHITE),
                              (PL, 'איפה הכדור היה', 'אחוז מהזמן בכל אזור · הקו: מסלול הכדור · עיגול: נגיעה', BALL)):
        ui.text(head, (P.ox + P.pw + 170, 228), 40, col, True, 'rm', a2)
        ui.text(sub, (P.ox + P.pw + 170, 276), 24, (196, 202, 210), False, 'rm', a2)
        grid_frame(ui, P, a2, P.ox + P.pw + 170)
    a3 = int(255 * ease((f - 0.3) / 0.25))
    for i, (d0, d1, _) in enumerate(dm.ROWS):
        for j, (u0, u1, _) in enumerate(dm.COLS):
            p, q = PR.px(u1, max(d0, D0)), PR.px(u0, d1); cx, cy = (p[0] + q[0]) // 2, (p[1] + q[1]) // 2
            r, g = R[i, j], G[i, j]
            if US[i, j] > 0.6 and r + g < 0.05:
                ui.text('לא נראה', (cx, cy), 18, (150, 158, 170), False, 'mm', a3)
                continue
            if r + g < 0.05:
                continue
            ui.d.rounded_rectangle((cx - 44, cy - 38, cx + 44, cy + 38), 12, fill=(12, 16, 26, int(a3 * 0.78)))
            ui.text(f'{r:.1f}', (cx, cy - 17), 28, RED, True, 'mm', a3)
            ui.text(f'{g:.1f}', (cx, cy + 17), 28, GREEN, True, 'mm', a3)
    dm.heat_labels(ui, PL, BS, US, BALL, a2, f)
    for e in ev:
        if e['kind'] != 'touch' or m <= 1:
            continue
        x, y = PL.px(max(U0, min(U1, e['X'])), max(D0, min(D1, e['Y'])))
        col = TEAM.get(e['team'], WHITE)
        ui.d.ellipse((x - 13, y - 13, x + 13, y + 13), fill=(*col, a3), outline=(*INK, a3), width=2)
        ui.text(str(e['n']), (x, y), 15, INK, True, 'mm', a3)
    # what the maps say, in words
    cells = [(R[i, j] - G[i, j], i, j) for i in range(len(dm.ROWS)) for j in range(len(dm.COLS)) if R[i, j] + G[i, j] >= 0.05]
    red_up = sorted((c for c in cells if c[0] >= 0.25), reverse=True)
    if red_up:
        _, i, j = red_up[0]
        f1 = [f'{dm.ROWS[i][2]}, {dm.COLS[j][2]}', f'{R[i, j]:.1f} אדומים מול {G[i, j]:.1f} ירוקים בממוצע',
              f'עוד {len(red_up) - 1} אזורים כאלה' if len(red_up) > 1 else 'האזור היחיד שבו לתוקפים היו יותר שחקנים']
    else:
        f1 = ['בשום אזור', 'בכל אזור היו לירוקים יותר שחקנים, או מספר שווה', '']
    ser = A['series']
    rb = float(np.mean([s_['red_box'] for s_ in ser])) if ser else 0
    gb = float(np.mean([s_['green_box'] for s_ in ser])) if ser else 0
    sh = A.get('at_shot')
    f2 = [f'{rb:.1f} אדומים מול {gb:.1f} ירוקים', 'בממוצע, לאורך כל המהלך',
          f'ברגע הבעיטה: {sh["red_box"]} מול {sh["green_box"]}' if sh else '']
    f3 = ['רוב הזמן: ' + dm.where_most(BS), f'{100 * A["ball_in_box"]:.0f}% מהזמן ברחבה',
          f'{100 * A["air"]:.0f}% מהזמן באוויר, מעל הראשים']
    cw = (CW - 120 - 2 * 40) // 3; yc = PR.oy + PR.ph + 50; hc = 230
    for k, (head, col, lines) in enumerate((('היכן לתוקפים היה יתרון מספרי', RED, f1), ('ברחבה', WHITE, f2),
                                            ('הכדור', BALL, f3))):
        ak = int(255 * ease((f - 0.4 - 0.06 * k) / 0.2)); dy = int((1 - back_out((f - 0.4 - 0.06 * k) / 0.25)) * 40)
        xr = CW - 60 - k * (cw + 40); xl = xr - cw
        ui.card((xl, yc + dy, xr, yc + hc + dy), fill=(22, 27, 36, ak), r=22)
        ui.d.rounded_rectangle((xr - 10, yc + dy, xr, yc + hc + dy), 5, fill=(*col, ak))
        ui.text(head, (xr - 34, yc + 42 + dy), 28, col, True, 'rm', ak)
        ui.text(lines[0], (xr - 34, yc + 104 + dy), 40, WHITE, True, 'rm', ak)
        ui.text(lines[1], (xr - 34, yc + 154 + dy), 26, (200, 206, 214), False, 'rm', ak)
        ui.text(lines[2], (xr - 34, yc + 196 + dy), 26, (200, 206, 214), False, 'rm', ak)
    ag = int(255 * ease((f - 0.45) / 0.2)); ys = CH - 62
    x = CW - 60
    for lab, col in (('יותר אדומים', RED), ('שווה בערך', GREY), ('יותר ירוקים', GREEN)):
        ui.d.rounded_rectangle((x - 30, ys - 13, x, ys + 13), 6, fill=(*col, ag))
        ui.text(lab, (x - 42, ys), 22, (206, 212, 220), False, 'rm', ag)
        x -= 42 + 22 * len(lab) // 2 + 70
    ui.text('צבע חזק = הפרש גדול', (x, ys), 22, MUTED, False, 'rm', ag)
    pill(ui, (60, ys), EST + '  ·  השחקנים נספרו רק כשהמצלמה ראתה אותם', 22, EST_C, EST_BG, 'lm', (16, 8), alpha=ag,
         outline=(*EST_C, ag))
    return ui.done()


def moment_lines(st, ev, t):
    """What a moment shows, in words."""
    b = st['b']; out = []
    hold = next((tm for tid, tm, *_ in st['players'] if tid == st['holder']), None)
    if hold:
        out.append(('הכדור אצל ' + ('האדומים' if hold == 'red' else 'הירוקים'), TEAM[hold]))
    elif b and b['h'] > AIR_M:
        out.append((f'הכדור באוויר, כ-{b["h"]:.1f} מטר', BALL))
    else:
        out.append(('הכדור בתנועה, אף שחקן לא שולט בו', BALL))
    c = dac.tactics.counts({**st, 'ball': (b['X'], b['Y']) if b else None})
    out.append((f'ברחבה: {c["red_in_box"]} אדומים מול {c["green_in_box"]} ירוקים', WHITE))
    if st['last_def'] is not None:
        out.append((f'קו ההגנה כ-{st["last_def"]:.0f} מטר מהשער', GREEN))
    n, of = st['watch']['green']
    if of:
        out.append((f'{n} מתוך {of} ירוקים מסתכלים על הכדור', GREEN))
    n, of = st['watch']['red']
    if of:
        out.append((f'{n} מתוך {of} אדומים מסתכלים על הכדור', RED))
    return out


def page_analyst(last, A, moments, f):
    """Three moments that tell the move: the map of each, with what it shows in words; then the bottom line."""
    img = page_bg(last); W = CW
    n = len(moments); gap = 40; cw = (W - 120 - (n - 1) * gap) / n
    boxes = []
    for k, m in enumerate(moments):
        x2 = int(W - 60 - k * (cw + gap)); x1 = int(x2 - cw)
        fk = (f - 0.05 - 0.1 * k) / 0.22; gk = ease(fk); dy = int((1 - back_out(fk)) * 60)
        mp = m['map']; mw = int(cw - 40); mh = int(mp.shape[0] * mw / mp.shape[1])
        crop = cv2.resize(mp, (mw, mh), interpolation=cv2.INTER_AREA)
        y0 = 290 + dy
        if gk > 0:
            cv2.rectangle(img, (x1, y0 - 80), (x2, y0 + mh + 360), bgr((22, 27, 36)), -1)
            roi = img[y0:y0 + mh, x1 + 20:x1 + 20 + mw]
            img[y0:y0 + mh, x1 + 20:x1 + 20 + mw] = (roi * (1 - gk) + crop * gk).astype(np.uint8)
        boxes.append((x1, x2, y0, mh, gk))
    ui = UI(img); a = int(255 * ease(f / 0.1))
    title(ui, 3, 'ניתוח המהלך', 'שלושה רגעים שמספרים את הסיפור, וכיוון המבט של כל שחקן', a)
    for (x1, x2, y0, mh, gk), m in zip(boxes, moments):
        ak = int(255 * gk)
        if ak <= 0:
            continue
        ui.d.rounded_rectangle((x1, y0 - 80, x2, y0 - 70), 5, fill=(*m['col'], ak))
        ui.d.ellipse((x2 - 70, y0 - 60, x2 - 22, y0 - 12), fill=(*m['col'], ak))
        ui.text(str(m['n']), (x2 - 46, y0 - 36), 26, INK, True, 'mm', ak)
        ui.text(m['head'], (x2 - 84, y0 - 36), 34, WHITE, True, 'rm', ak)
        ui.text(fmt(m['t']), (x1 + 24, y0 - 36), 22, MUTED, False, 'lm', ak)
        for j, (txt, col) in enumerate(m['lines']):
            yy = y0 + mh + 46 + j * 58; gj = int(255 * ease((f - 0.25 - 0.1 * (x2 < W - 100) - 0.04 * j) / 0.2))
            gj = min(gj, ak)
            ui.d.ellipse((x2 - 44, yy - 8, x2 - 28, yy + 8), fill=(*col, gj))
            ui.text(txt, (x2 - 56, yy), 29, WHITE, False, 'rm', gj)
    # the bottom line, one row
    ak = int(255 * ease((f - 0.5) / 0.2)); yb = 1090
    ui.card((60, yb, W - 60, CH - 100), fill=(22, 27, 36, ak), r=24)
    ui.d.rounded_rectangle((W - 72, yb, W - 60, CH - 100), 6, fill=(*GOLD, ak))
    ui.text('השורה התחתונה', (W - 96, yb + 44), 32, GOLD, True, 'rm', ak)
    notes = A['notes']; nw = (W - 120 - 60) / len(notes)
    for k, (head, sub, col) in enumerate(notes):
        xr = W - 96 - k * nw; gk = int(255 * ease((f - 0.55 - 0.05 * k) / 0.2))
        ui.d.ellipse((xr - 16, yb + 106, xr, yb + 122), fill=(*col, gk))
        ui.text(head, (xr - 28, yb + 114), 29, WHITE, True, 'rm', gk)
        ui.text(sub, (xr - 28, yb + 160), 22, MUTED, False, 'rm', gk)
    pill(ui, (60, CH - 52), EST + '  ·  כיוון המבט: מתנוחת הגוף, לא זיהוי פנים', 22, EST_C, EST_BG,
         'lm', (16, 8), alpha=a, outline=(*EST_C, a))
    return ui.done()


def page_gaze(last, G, gmap, f):
    """Where the players looked: per team over the move, the shot moment on the map, and each beat in numbers."""
    img = page_bg(last)
    mh, mw = gmap.shape[:2]; W_ = 1180; H_ = int(mh * W_ / mw)
    x0, y0 = 60, 230
    gk = ease((f - 0.05) / 0.2)
    if gk > 0:
        roi = img[y0:y0 + H_, x0:x0 + W_]
        img[y0:y0 + H_, x0:x0 + W_] = (roi * (1 - gk) + cv2.resize(gmap, (W_, H_), interpolation=cv2.INTER_AREA) * gk).astype(np.uint8)
    ui = UI(img); a = int(255 * ease(f / 0.1))
    title(ui, 4, 'לאן השחקנים הסתכלו', 'כיוון המבט של כל שחקן לאורך המהלך, מתנוחת הגוף', a)
    ak = int(255 * gk)
    pill(ui, (x0 + 16, y0 + 30), f'רגע הבעיטה  ·  צבע המשולש = על מה הוא מסתכל', 20, INK, BALL, 'lm', (12, 6), alpha=ak)
    lx = x0 + 10; ly = y0 + H_ + 34
    for tg in ('ball', 'rival', 'mate', 'goal', 'away'):
        ui.d.ellipse((lx, ly - 9, lx + 18, ly + 9), fill=(*LOOK_COL[tg], ak))
        ui.text(gz.TARGET_HE[tg], (lx + 26, ly), 22, WHITE, False, 'lm', ak)
        lx += 60 + ui.d.textlength(gz.TARGET_HE[tg], font=font(22))
    # the two teams
    xr, xl = CW - 60, x0 + W_ + 50
    for j, (tm, col, name, role) in enumerate((('green', GREEN, 'הירוקים', 'מגנים'), ('red', RED, 'האדומים', 'תוקפים'))):
        y = 230 + j * 300; fk = (f - 0.15 - 0.08 * j) / 0.2; g = ease(fk); dx = int((1 - back_out(fk)) * 60); al = int(255 * g)
        if al <= 0:
            continue
        ui.card((xl + dx, y, xr + dx, y + 270), fill=(22, 27, 36, int(240 * g)), r=24)
        ui.d.rounded_rectangle((xr + dx - 12, y, xr + dx, y + 270), 6, fill=(*col, al))
        ui.text(name, (xr + dx - 36, y + 46), 40, col, True, 'rm', al)
        ui.text(role, (xr + dx - 50 - ui.d.textlength(name, font=font(40, True)), y + 50), 24, MUTED, False, 'rm', al)
        cnt = G[tm]; n = max(sum(cnt.values()), 1)
        bx0, bx1 = xl + dx + 30, xr + dx - 36; by = y + 110; xx = bx1
        ui.d.rounded_rectangle((bx0, by - 22, bx1, by + 22), 14, fill=(34, 40, 52, al))
        for tg in ('ball', 'rival', 'mate', 'goal', 'away'):
            w_ = (bx1 - bx0) * cnt.get(tg, 0) / n * ease((f - 0.2) / 0.3)
            if w_ <= 4:
                continue
            ui.d.rounded_rectangle((min(xx - w_ + 2, xx - 1), by - 22, xx, by + 22), 8, fill=(*LOOK_COL[tg], al))
            if w_ > 60:
                ui.text(f'{100 * cnt.get(tg, 0) / n:.0f}%', (xx - w_ / 2, by), 22, INK, True, 'mm', al)
            xx -= w_
        for k, line in enumerate(G['words'][tm]):
            ui.text(line, (xr + dx - 36, y + 172 + k * 44), 28 if k == 0 else 25, WHITE if k == 0 else (200, 206, 214), k == 0, 'rm', al)
    # each beat: how many defenders watched the ball
    y = 860; fk = (f - 0.35) / 0.2; al = int(255 * ease(fk))
    if al > 0:
        ui.text('בכל רגע: כמה מגנים ירוקים הסתכלו על הכדור', (xr, y), 30, WHITE, True, 'rm', al)
        n_ = len(G['beats']); gw = (xr - xl - (n_ - 1) * 16) / n_
        for i, (step, (k_, of)) in enumerate(G['beats']):
            x2 = xr - i * (gw + 16); x1 = x2 - gw; yy = y + 40
            gi = int(255 * ease((f - 0.38 - 0.04 * i) / 0.15))
            ui.card((x1, yy, x2, yy + 170), fill=(22, 27, 36, gi), r=20)
            ui.text(step, ((x1 + x2) / 2, yy + 34), 22, MUTED, True, 'mm', gi)
            ui.text(f'{k_}/{of}' if of else '-', ((x1 + x2) / 2, yy + 96), 54, BALL if of and k_ / of >= 0.5 else RED, True, 'mm', gi)
            ui.text('על הכדור', ((x1 + x2) / 2, yy + 146), 19, MUTED, False, 'mm', gi)
    # the finding
    fk = (f - 0.55) / 0.2; al = int(255 * ease(fk))
    if al > 0:
        y = 1110
        ui.card((xl, y, xr, y + 200), fill=(*GOLD, int(al * 0.14)), r=24, outline=(*GOLD, al), width=2)
        ui.text('הממצא', (xr - 30, y + 44), 28, GOLD, True, 'rm', al)
        for k, line in enumerate(G['finding']):
            ui.text(line, (xr - 30, y + 98 + k * 46), 30, WHITE, k == 0, 'rm', al)
    pill(ui, (60, CH - 52), 'כיוון המבט: הערכה מתנוחת הגוף (אף, עיניים, אוזניים, כתפיים), לא זיהוי פנים  ·  ' + EST, 20,
         EST_C, EST_BG, 'lm', (14, 7), alpha=a, outline=(*EST_C, a))
    return ui.done()


def page_qa(last, A, ev, ball, f):
    img = page_bg(last); W = CW
    ui = UI(img); a = int(255 * ease(f / 0.1))
    title(ui, 8, 'מה הסרטון מראה לנו', 'השאלות שאנליסט שואל, והתשובות שעולות מהנתונים', a)
    qa = dm.qa_items(A, ev, ball)
    w = A.get('watch') or {}
    if w.get('green') is not None:
        g, r = w['green'], w['red'] or 0
        ans = ('ההגנה עקבה אחרי הכדור ' + ('רוב הזמן' if g > 0.6 else 'רק בערך חצי מהזמן') +
               (', התוקפים פחות' if r < g - 0.1 else ', כמו התוקפים'))
        ws = (A.get('watch_shot') or {}).get('green')
        if ws and ws[1] and ws[0] / ws[1] < 0.5:
            ans += '. ברגע הבעיטה רוב המגנים לא הסתכלו על הכדור'
        qa = qa[1:6] + [('על מה השחקנים הסתכלו?', ans)] + qa[6:]
    cw, gx, gy = (W - 120 - 36) / 2, 36, 26
    chh = (CH - 130 - 220 - 3 * gy) / 4
    accents = [BALL, ZONE, RED, GREEN, GREEN, WHITE, BALL, GOLD]
    for n, ((q, ans), col) in enumerate(zip(qa, accents)):
        c, r = n // 4, n % 4
        x2 = W - 60 - c * (cw + gx); x1 = x2 - cw; y1 = 220 + r * (chh + gy); y2 = y1 + chh
        fk = (f - 0.1 - 0.06 * n) / 0.2
        gk = ease(fk); ak = int(255 * gk); dx = int((1 - back_out(fk)) * 80)
        if ak <= 0:
            continue
        ui.card((x1 + dx, y1, x2 + dx, y2), fill=(22, 27, 36, int(240 * gk)), r=24)
        ui.d.rounded_rectangle((x2 + dx - 12, y1, x2 + dx, y2), 6, fill=(*col, ak))
        ui.d.ellipse((x2 + dx - 92, y1 + 28, x2 + dx - 38, y1 + 82), fill=(*col, ak))
        ui.text(str(n + 1), (x2 + dx - 65, y1 + 55), 28, INK, True, 'mm', ak)
        ui.text(q, (x2 + dx - 110, y1 + 55), 38, col, True, 'rm', ak)
        words = ans.split(' '); lines, cur = [], ''
        for wd in words:
            t_ = (cur + ' ' + wd).strip()
            if font(31).getlength(t_) > cw - 150 and cur:
                lines.append(cur); cur = wd
            else:
                cur = t_
        lines.append(cur)
        for k, l_ in enumerate(lines[:3]):
            ui.text(l_, (x2 + dx - 110, y1 + 118 + k * 44), 31, WHITE, False, 'rm', ak)
    pill(ui, (60, CH - 60), EST, 22, EST_C, EST_BG, 'lm', (16, 8), alpha=a, outline=(*EST_C, a))
    return ui.done()


def rotate_page(first, f):
    """Before anything: turn the phone. A phone turns from portrait to landscape, with the words."""
    img = cv2.GaussianBlur((first * 0.22).astype(np.uint8), (0, 0), 16)
    cx, cy = CW // 2, 560
    ang = 90 * back_out((f - 0.15) / 0.4)                       # degrees, portrait -> landscape
    a = math.radians(ang); ca, sa = math.cos(a), math.sin(a)
    def rot(pts):
        return np.array([(cx + x * ca - y * sa, cy + x * sa + y * ca) for x, y in pts], np.int32)
    w, h, r = 150, 290, 34                                      # the phone, as a rounded outline
    out = []
    for qx, qy, a0 in ((w - r, -h + r, -90), (w - r, h - r, 0), (-w + r, h - r, 90), (-w + r, -h + r, 180)):
        out += [(qx + r * math.cos(math.radians(a0 + i * 9)), qy + r * math.sin(math.radians(a0 + i * 9))) for i in range(11)]
    ov = img.copy(); cv2.fillPoly(ov, [rot(out)], bgr((26, 32, 44)), cv2.LINE_AA); blend(img, ov, 0.9)
    cv2.polylines(img, [rot(out)], True, bgr(BALL), 10, cv2.LINE_AA)
    cv2.polylines(img, [rot([(-40, -h + 30), (40, -h + 30)])], False, bgr(BALL), 8, cv2.LINE_AA)
    # the curved arrow around it
    k = ease((f - 0.1) / 0.35)
    arc = [(cx + 420 * math.cos(math.radians(-150 + i * 1.2 * k)), cy + 420 * math.sin(math.radians(-150 + i * 1.2 * k)))
           for i in range(51)]
    cv2.polylines(img, [np.array(arc, np.int32)], False, bgr(WHITE), 7, cv2.LINE_AA)
    if k > 0.3:
        e = arc[-1]; p = arc[-4]; v = np.subtract(e, p); v = v / max(np.hypot(*v), 1e-6); n = (-v[1], v[0])
        tri = np.array([np.add(e, v * 30), np.add(e, np.multiply(n, 20)), np.subtract(e, np.multiply(n, 20))], np.int32)
        cv2.fillPoly(img, [tri], bgr(WHITE), cv2.LINE_AA)
    ui = UI(img); ak = int(255 * min(1, f / 0.15))
    ui.text('סובבו את הטלפון', (cx, 1080), 110, WHITE, True, 'mm', ak)
    ui.text('הסרטון בנוי למסך לרוחב', (cx, 1200), 44, (200, 206, 214), False, 'mm', ak)
    return ui.done()


def intro_page(first, f):
    """Kinetic title over the blurred first frame, words up one by one."""
    img = cv2.GaussianBlur((first * 0.28).astype(np.uint8), (0, 0), 14)
    ui = UI(img)
    k = back_out(f / 0.25); a = int(255 * min(1, f / 0.12))
    pill(ui, (CW // 2, 470 + int((1 - k) * 40)), 'אדום תוקף', 34, WHITE, RED, pad=(26, 12), alpha=a)
    words = ['התקפה', 'בדקה', '15']
    xr = CW // 2 + sum(font(140, True).getlength(w) for w in words) / 2 + 30
    for i, w in enumerate(words[::1]):
        fk = (f - 0.08 - 0.07 * i) / 0.22; g = back_out(fk); ak = int(255 * min(1, max(0, fk * 2)))
        wl = font(140, True).getlength(w)
        ui.text(w, (xr, 620 + int((1 - g) * 90)), 140, WHITE if i < 2 else BALL, True, 'rm', ak)
        xr -= wl + 40
    fk = (f - 0.35) / 0.25; ak = int(255 * min(1, max(0, fk)))
    ui.text('רגע אחד מהמשחק, כפי שהמערכת רואה אותו', (CW // 2, 770 + int((1 - ease(fk)) * 30)), 44, (214, 220, 228),
            False, 'mm', ak)
    chips = [('שחקנים בכל פריים', WHITE), ('הכדור', BALL), ('אזורי Assist', ZONE), ('מבט מלמעלה', WHITE)]
    widths = [font(28, True).getlength(l) + 56 for l, _ in chips]
    x = CW // 2 + (sum(widths) + 24 * (len(chips) - 1)) / 2
    for i, (lab, col) in enumerate(chips):
        fk = (f - 0.45 - 0.05 * i) / 0.2; ak = int(255 * min(1, max(0, fk)))
        w = font(28, True).getlength(lab) + 56
        ui.card((x - w, 880, x, 944), fill=(26, 32, 44, int(ak * 0.95)), r=32, outline=(*col, ak), width=2)
        ui.text(lab, (x - w / 2, 912), 28, col, True, 'mm', ak)
        x -= w + 24
    fk = (f - 0.6) / 0.2
    ui.text(EST, (CW // 2, 1030), 30, EST_C, False, 'mm', int(255 * min(1, max(0, fk))))
    return ui.done()


# ------------------------------------------------------------------ the ending: the move explained, step by step
STORY_W, STORY_H = 1600, 900
SX, SYV = 60, 200
FREEZE_S, STORY_SPEED, FEAT_S = 1.7, 2, 9.0
_MASKS = {}


def put_at(img, v, x, y, w, h, r=24):
    """A picture into a rounded slot."""
    if (w, h) not in _MASKS:
        m = np.zeros((h, w), np.uint8)
        cv2.rectangle(m, (r, 0), (w - r, h), 255, -1); cv2.rectangle(m, (0, r), (w, h - r), 255, -1)
        for c in ((r, r), (w - r - 1, r), (r, h - r - 1), (w - r - 1, h - r - 1)):
            cv2.circle(m, c, r, 255, -1, cv2.LINE_AA)
        _MASKS[(w, h)] = (m.astype(np.float32) / 255)[..., None]
    mk = _MASKS[(w, h)]
    v = cv2.resize(v, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)
    img[y:y + h, x:x + w] = (img[y:y + h, x:x + w] * (1 - mk) + v * mk).astype(np.uint8)


def telestrate(v, st, t, ev):
    """Pass arrows drawn on the grass of the real picture: on the ground white, through the air yellow and lifted."""
    if not st:
        return v
    pts = [e for e in ev if e['kind'] == 'touch']
    ov = v.copy()
    for a, b in zip(pts, pts[1:] + [e for e in ev if e['kind'] == 'goalline']):
        if b['t'] > t:
            break
        p = dm.to_img(st['W2I'], a['X'], a['Y']); q = dm.to_img(st['W2I'], b['X'], b['Y'])
        air = a['top'] > AIR_M
        lift = min(a['top'], 4) * 28 if air else 0
        mid = (p + q) / 2 - [0, lift + 0.08 * np.linalg.norm(q - p)]
        curve = [tuple(((1 - s_) ** 2 * p + 2 * (1 - s_) * s_ * mid + s_ ** 2 * q).astype(int)) for s_ in np.linspace(0, 1, 30)]
        col = bgr(BALL) if air else bgr(WHITE)
        for c0, c1 in zip(curve, curve[1:]):
            cv2.line(ov, c0, c1, (10, 12, 16), 9, cv2.LINE_AA)
        for c0, c1 in zip(curve, curve[1:]):
            cv2.line(ov, c0, c1, col, 4, cv2.LINE_AA)
        e_ = np.array(curve[-1], float); d_ = e_ - np.array(curve[-4], float); d_ /= max(np.linalg.norm(d_), 1e-6)
        n_ = np.array([-d_[1], d_[0]])
        tri = np.array([e_ + d_ * 16, e_ - d_ * 8 + n_ * 12, e_ - d_ * 8 - n_ * 12], np.int32)
        cv2.fillPoly(ov, [tri], col, cv2.LINE_AA)
    blend(v, ov, 0.9)
    return v


def spotlight(v, c, k):
    """Dim everything but the place that matters."""
    if k <= 0:
        return v
    h, w = v.shape[:2]
    m = np.zeros((h // 4, w // 4), np.float32)
    cv2.circle(m, (int(c[0] / 4), int(c[1] / 4)), 85, 1.0, -1)
    m = cv2.GaussianBlur(m, (0, 0), 22)
    m = cv2.resize(m, (w, h))[..., None]
    return (v * (1 - k * 0.55 * (1 - m))).astype(np.uint8)


def zoom(v, c, z):
    if z <= 1.001:
        return v
    h, w = v.shape[:2]; cw_, ch_ = int(w / z), int(h / z)
    x = int(min(max(c[0] - cw_ / 2, 0), w - cw_)); y = int(min(max(c[1] - ch_ / 2, 0), h - ch_))
    return cv2.resize(v[y:y + ch_, x:x + cw_], (w, h), interpolation=cv2.INTER_LINEAR)


EYE = {'בנייה': 'שחקנים קטנים במצלמה רחבה, חלקם מוסתרים',
       'הרמה': 'כדור קטן באוויר, בלי גובה ובלי מהירות',
       'אזור Assist': 'שום דבר על הדשא לא מסמן לאן מסוכן להגיע',
       'הרחבה': 'צפיפות מול השער, קשה לספור',
       'בעיטה': 'לא רואים לאן המגנים מסתכלים',
       'משקוף': 'לא ברור אם הכדור פגע במשקוף או עבר מעליו'}


def make_beats(ctx, A, zone_t):
    """The six moments of the move, each with what the analysis added there."""
    tr, ball, ev = ctx['tr'], ctx['ball'], ctx['ev']
    E = {e['n']: e for e in ev}
    shot = next((e for e in ev if e['name'] == 'בעיטה'), None)
    gl = next((e for e in ev if e['kind'] == 'goalline'), None)
    lob = max((r for r in ball.rows if E[2]['t'] <= r['t'] <= (zone_t or E[3]['t'])), key=lambda r: r['h'])
    out = []

    def add(t, step, head, sub, feat, value, col, focus='ball'):
        st = state(tr, ball, ev, t)
        out.append(dict(t=t, step=step, head=head, sub=sub, feat=feat, value=value, col=col, focus=focus, st=st,
                        eye=EYE.get(step, '')))
    st0 = state(tr, ball, ev, E[1]['t'] + 0.3)
    nr = sum(p[1] == 'red' for p in st0['players']); ng = sum(p[1] == 'green' for p in st0['players'])
    add(E[1]['t'] + 0.3, 'בנייה', 'האדומים בונים מהאגף', 'מסירה ראשונה, וההגנה הירוקה עדיין עומדת גבוה',
        'זיהוי ומעקב שחקנים', f'{nr} אדומים ו-{ng} ירוקים מזוהים בפריים הזה, וכך בכל פריים, גם כשמישהו מוסתר לרגע', WHITE)
    add(lob['t'], 'הרמה', 'הרמה מעל ההגנה', f'הכדור עף ב-{E[2]["v"]:.0f} קמ״ש מעל השחקנים',
        'מסלול הכדור בתלת-ממד', f'גובה {lob["h"]:.1f} מטר ומהירות בכל רגע, נתונים שהמצלמה לבדה לא נותנת', BALL)
    if zone_t:
        add(zone_t + 0.15, 'אזור Assist', 'הכדור נכנס לאזור ה-Assist', 'האזור שממנו מגיעים רוב הבישולים',
            'אזורים מסוכנים', 'המערכת מסמנת את האזור על המגרש האמיתי, ומדליקה אותו ברגע שהכדור נכנס', ZONE)
    tb = (shot['t'] - 0.6) if shot else E[8]['t']
    stb = state(tr, ball, ev, tb)
    c = dac.tactics.counts({**stb, 'ball': (stb['b']['X'], stb['b']['Y']) if stb['b'] else None})
    ln = stb['last_def']
    add(tb, 'הרחבה', 'ההגנה מציפה את הרחבה', f'{c["red_in_box"]} אדומים מול {c["green_in_box"]} ירוקים לפני הבעיטה',
        'ספירה ברחבה וקו ההגנה', f'קו ההגנה ירד ל-{ln:.0f} מטר מהשער' + (f', אחרי שהתחיל ב-{A["series"][0]["line"]:.0f}' if A['series'][0]['line'] else ''),
        GREEN, focus='box')
    if shot:
        sts = state(tr, ball, ev, shot['t'] + 0.15); n, of = sts['watch']['green']
        add(shot['t'] + 0.15, 'בעיטה', 'בעיטה חזקה לשער', f'ב-{shot["v"]:.0f} קמ״ש, מתוך הרחבה',
            'כיוון מבט', f'רק {n} מתוך {of} מגנים ירוקים הסתכלו על הכדור ברגע הבעיטה' if of else 'כיוון המבט של כל שחקן, מתנוחת הגוף', RED)
    if gl:
        add(gl['t'], 'משקוף', 'הכדור פוגע במשקוף', 'ועף גבוה למעלה',
            'פגיעה במשקוף', f'הסימולציה הפיזיקלית מראה פגיעה בחלק העליון של המשקוף, ואז עלייה לגובה של כ-{(SHOT["apex"] - sp.R) if SHOT else 7:.0f} מטר', BALL)
    return out


def story_frame(img720, t, beats, bi, fz, ctx, P2):
    """One frame of the replay. bi: the last beat reached; fz: 0..1 while frozen on it, else None."""
    tr, ball, ev = ctx['tr'], ctx['ball'], ctx['ev']
    st = state(tr, ball, ev, t)
    v = light(cv2.resize(img720, (1920, 1080), interpolation=cv2.INTER_CUBIC))
    v = draw_video(v, st, t)
    v = telestrate(v, st, t, ev)
    bt = beats[bi] if bi is not None else None
    if fz is not None and st:
        if bt['focus'] == 'box':
            c = dm.to_img(st['W2I'], 0, 10)
        else:
            b = st['b']; c = (b['x'], b['y']) if b else (960, 540)
        k = ease(fz / 0.25) * (1 - ease((fz - 0.85) / 0.15))
        v = spotlight(v, c, k)
        v = zoom(v, c, 1 + 0.22 * k)
    img = base()
    put_at(img, v, SX, SYV, STORY_W, STORY_H)
    # the reconstruction, top-down
    pm = P2
    P_old = ctx['panel'].P; ctx['panel'].P = pm
    ctx['panel'].map(img, st, t)
    ctx['panel'].P = P_old
    ui = UI(img)
    for e in ev:
        if e['t'] <= t:
            x, y = pm.px(e['X'], e['Y']); col = TEAM.get(e['team'], WHITE) if e['kind'] == 'touch' else BALL
            ui.d.ellipse((x - 14, y - 14, x + 14, y + 14), fill=(*col, 240), outline=(*INK, 255), width=2)
            ui.text(str(e['n']), (x, y), 16, INK, True, 'mm')
    title(ui, 9, 'מה ראינו', 'המהלך צעד אחר צעד, ומה הניתוח הוסיף בכל רגע', 255)
    ui.text('שחזור מלמעלה', (CW - 60, pm.oy - 30), 24, MUTED, True, 'rm')
    # what the analysis added here
    fx0, fx1, fy0, fy1 = pm.ox - 8, CW - 60, pm.oy + pm.ph + 40, SYV + STORY_H + 250
    if bt:
        g = back_out(fz / 0.3) if fz is not None else 1.0; dx = int((1 - g) * 60); al = 255 if fz is None or fz > 0.1 else int(255 * fz / 0.1)
        ui.card((fx0 + dx, fy0, fx1 + dx, fy1), fill=(22, 27, 36, 245), r=24)
        ui.d.rounded_rectangle((fx1 + dx - 12, fy0, fx1 + dx, fy1), 6, fill=(*bt['col'], al))
        ui.text('מה הניתוח הוסיף כאן', (fx1 + dx - 34, fy0 + 40), 22, MUTED, False, 'rm', al)
        ui.text(bt['feat'], (fx1 + dx - 34, fy0 + 92), 42, bt['col'], True, 'rm', al)
        words = bt['value'].split(' '); lines, cur = [], ''
        for wd in words:
            t_ = (cur + ' ' + wd).strip()
            if font(28).getlength(t_) > (fx1 - fx0 - 70) and cur:
                lines.append(cur); cur = wd
            else:
                cur = t_
        lines.append(cur)
        for j, l_ in enumerate(lines[:4]):
            ui.text(l_, (fx1 + dx - 34, fy0 + 152 + j * 42), 28, WHITE, False, 'rm', al)
        if bt['eye']:
            ye = fy1 - 120
            ui.d.line((fx0 + dx + 30, ye - 30, fx1 + dx - 34, ye - 30), fill=(52, 58, 70, al), width=2)
            ui.text('בעין, בלי ניתוח', (fx1 + dx - 34, ye + 6), 22, MUTED, False, 'rm', al)
            ui.text(bt['eye'], (fx1 + dx - 34, ye + 52), 28, (170, 178, 192), False, 'rm', al)
    # steps, and the caption of the current one
    y = SYV + STORY_H + 30
    n = len(beats); gap = 14; cwid = (STORY_W - (n - 1) * gap) / n
    for i, b in enumerate(beats):
        x2 = SX + STORY_W - i * (cwid + gap); x1 = x2 - cwid
        on = i == bi; done = bi is not None and i < bi
        ui.card((x1, y, x2, y + 60), fill=(*b['col'], 255) if on else ((40, 46, 58, 255) if done else (26, 31, 42, 255)), r=30)
        ui.text(f'{i + 1}  {b["step"]}', ((x1 + x2) / 2, y + 30), 22, INK if on else (WHITE if done else MUTED), True, 'mm')
    if bt:
        al = 255 if fz is None or fz > 0.12 else int(255 * fz / 0.12)
        ui.text(bt['head'], (SX + STORY_W, y + 130), 54, WHITE, True, 'rm', al)
        ui.text(bt['sub'], (SX + STORY_W, y + 196), 32, (200, 206, 214), False, 'rm', al)
    else:
        ui.text('המהלך, שוב, במהירות כפולה', (SX + STORY_W, y + 130), 54, MUTED, True, 'rm')
    pill(ui, (SX + 20, SYV + STORY_H - 30), 'חיצים: לאן הכדור עבר  ·  צהוב: באוויר', 20, WHITE, (12, 15, 22), 'lm', (14, 7), alpha=215)
    pill(ui, (CW - 60, CH - 52), EST, 20, EST_C, EST_BG, 'rm', (14, 7), outline=(*EST_C, 200))
    return ui.done()



# ------------------------------------------------------------------ the move on a game board
import demo_board as db

BLIND_R, BLIND_DEG, DANGER_D = 35.0, 40.0, 30.0
BOARD_SPEED, BOARD_FREEZE = 1, 2.6
BX0, BY0, BW, BH = 40, 180, 1760, 1150
_BGLOW = None                 # where the board sits on the canvas


def blind(st):
    """Attackers within DANGER_D of the goal that no defender is looking towards (defenders with a known gaze)."""
    if not st:
        return [], 0
    gzd = st.get('gaze', {})
    defs = [(u, d, gzd[tid]) for tid, tm, u, d, _ in st['players'] if tm == 'green' and tid in gzd]
    out = []
    for tid, tm, u, d, _ in st['players']:
        if tm != 'red' or d > DANGER_D:
            continue
        seen = False
        for gu, gd, v in defs:
            dx, dy = u - gu, d - gd; dist = math.hypot(dx, dy)
            if dist > BLIND_R:
                continue
            da = abs((math.atan2(dy, dx) - math.atan2(v[1], v[0]) + math.pi) % (2 * math.pi) - math.pi)
            if da < math.radians(BLIND_DEG):
                seen = True; break
        if not seen:
            out.append(tid)
    return out, len(defs)


LESSON = {'בנייה': 'הכדור רחוק מהשער. המגנים מסתכלים לכל הכיוונים ושומרים על המבנה',
          'הרמה': 'כדור גבוה מושך את העיניים: רוב המגנים מסתכלים למעלה, על הכדור',
          'אזור Assist': 'הכדור נכנס לאזור המסוכן וההגנה נסגרת לעברו',
          'הרחבה': 'הרבה מגנים ברחבה, אבל לא כולם רואים את התוקף שלידם',
          'בעיטה': 'ברגע הבעיטה: מי עוקב אחרי הכדור, ומי מאבד את התוקף שלו',
          'משקוף': 'הכדור פוגע במשקוף ועף למעלה, מעל כל השחקנים'}


def board_cam(st, fz, bt):
    """Where the board camera looks: the whole half by default, closer in on a frozen beat."""
    b = st['b'] if st else None
    wide = (0.3 * b['X'], 0.5 * 20.0 + 0.5 * min(max(b['Y'], 8.0), 36.0), 44.0, 44.0) if b else (0.0, 20.0, 44.0, 44.0)
    if fz is None or not st or not bt:
        return wide
    if bt['focus'] == 'box':
        c = (0.0, 9.0)
    else:
        b = st['b']; c = (b['X'], b['Y']) if b else (0.0, 15.0)
    close = (0.55 * c[0], max(6.0, min(c[1], 26.0)), 40.0, 30.0)
    k = ease(fz / 0.25) * (1 - ease((fz - 0.82) / 0.18))
    return db.lerp_cam(wide, close, k)


def board_frame(t, beats, bi, fz, ctx, B):
    tr, ball, ev = ctx['tr'], ctx['ball'], ctx['ev']
    st = state(tr, ball, ev, t)
    bt = beats[bi] if bi is not None else None
    fu, fd, dist, hgt = board_cam(st, fz, bt)
    cam = db.Camera(BW, BH, (fu, fd), dist, hgt, 44.0, BX0, BY0)
    img = base()
    global _BGLOW
    if _BGLOW is None:
        yy_, xx_ = np.mgrid[0:CH, 0:CW]
        g_ = np.exp(-(((xx_ - BX0 - BW / 2) / (BW * 0.6)) ** 2 + ((yy_ - BY0 - BH * 0.45) / (BH * 0.6)) ** 2))
        _BGLOW = np.clip(img + g_[..., None] * np.array([26, 22, 16]), 0, 255).astype(np.uint8)
    img[:] = _BGLOW
    P = B.P; layer = B.tex.copy()
    zones = dm.make_zones_B()
    if st and st.get('ball_zone'):
        ov = layer.copy()
        P.zones(ov, zones, active=st.get('inside', ()), fill=True)
        blend(layer, ov, 0.5)
    P.lines(layer, th=3)
    # the ball's path so far
    rows = [r for r in ball.rows if r['t'] <= t]
    if len(rows) > 1:
        pts = np.int32([P.px(r['X'], r['Y']) for r in rows])
        cv2.polylines(layer, [pts], False, bgr(BALL), 5, cv2.LINE_AA)
    pulse = 0.5 + 0.5 * math.sin(t * 7)
    bl, ndef = blind(st)
    if st:
        # shadows, then where everyone looks
        sh = layer.copy()
        for tid, tm, u, d, _ in st['players']:
            c = P.px(u - 0.5, d - 0.3)
            cv2.ellipse(sh, c, (int(1.0 * db.TEX_S), int(0.75 * db.TEX_S)), 0, 0, 360, (10, 18, 14), -1, cv2.LINE_AA)
        b = st['b']
        if b:
            r_ = 0.45 + 0.08 * b['h']
            cv2.ellipse(sh, P.px(b['X'], b['Y']), (int(r_ * db.TEX_S), int(r_ * db.TEX_S)), 0, 0, 360, (10, 18, 14), -1, cv2.LINE_AA)
        blend(layer, cv2.GaussianBlur(sh, (0, 0), 6), 0.5)
        gzd = st.get('gaze', {}); la = st.get('looks_at', {})
        for on_ball, al in ((False, 0.22), (True, 0.55)):
            ov = layer.copy(); any_ = False
            for tid, tm, u, d, _ in st['players']:
                v = gzd.get(tid)
                if v is None or tm == 'other' or (la.get(tid) == 'ball') != on_ball:
                    continue
                L = gaze_len(u, d, v, st['players'], 7.5, CONE_DEG + 8)
                cv2.fillPoly(ov, [np.int32([P.px(a, b_) for a, b_ in cone_pts(u, d, v, L)])], bgr(TEAM[tm]), cv2.LINE_AA)
                any_ = True
            if any_:
                blend(layer, ov, al)
        for tid, tm, u, d, _ in st['players']:
            if tid in bl:
                cv2.circle(layer, P.px(u, d), int((1.5 + 0.3 * pulse) * db.TEX_S), bgr(RED), 4, cv2.LINE_AA)
    B.ground(cam, layer, img)
    ui_marks = []; role_marks = []
    if st:
        items = []
        for tid, tm, u, d, _ in st['players']:
            x0, y0, h, z = B.pawn_h(cam, u, d, db.PAWN_H)
            items.append((z, 'p', tid, tm, x0, y0, h))
        b = st['b']
        if b:
            (bx, by), z = cam.project(b['X'], b['Y'], b['h'] + db.BALL_R)
            (gx, gy), _ = cam.project(b['X'], b['Y'], 0)
            (_, ty), _ = cam.project(b['X'], b['Y'], b['h'] + 2 * db.BALL_R)
            (_, ly), _ = cam.project(b['X'], b['Y'], b['h'])
            items.append((z - 0.01, 'b', bx, by, ly - ty, gx, gy, b['h']))
        for it in sorted(items, key=lambda q: -q[0]):
            if it[1] == 'p':
                _, _, tid, tm, x0, y0, h = it
                rl = role(tm, *next((q[2], q[3]) for q in st['players'] if q[0] == tid))
                spr = (B.sprites_hi if tid == st['holder'] else B.sprites)[tm] if rl in ('red', 'green', 'line') else B.sprites[rl]
                if rl in ROLE_TXT:
                    role_marks.append((x0, y0 - h * 1.1, ROLE_TXT[rl], rl))
                db.paste(img, spr, x0, y0 + h * (45 / 320) / (275 / 320), h / (275 / 320))
                if tid in bl:
                    ui_marks.append((x0, y0 - h * 1.05 / (275 / 320) * (275 / 320) - 10))
            else:
                _, _, bx, by, hs, gx, gy, hh = it
                if hh > 0.8:
                    dashed(img, (int(gx), int(gy)), (int(bx), int(by + hs / 2)), BALL, 3, 8, 7)
                db.paste(img, B.ball, bx, by + hs / 2, hs)
                tn = (st['b'] or {}).get('turn')
                if tn is not None:
                    r_ = hs * 0.42
                    for dd in (0.0, math.pi / 2):
                        cv2.ellipse(img, (int(bx), int(by)), (int(r_), max(1, int(r_ * abs(math.cos(tn + dd))))),
                                    math.degrees(tn * 0.3), 0, 360, bgr(INK), max(1, int(hs / 28)), cv2.LINE_AA)
    ui = UI(img)
    if SHOT and st and st['b'] and SHOT['bar_t'] <= t <= SHOT['land_t'] + 0.5:
        b = st['b']; bc = cam.px(b['X'], b['Y'], b['h'] + db.BALL_R)
        txt = (f'אחרי המשקוף: עולה עד {SHOT["apex"] - sp.R:.1f} מ׳' if t < SHOT['land_t'] - 0.05 else 'נוחת על הדשא ומסתובב')
        pill(ui, (bc[0] + 26, bc[1]), txt, 22, INK, BALL, 'lm', (12, 6))
    if True and st and fz is not None and st['b']:
        # frozen: who is watching the ball, drawn as sight lines from the defenders' heads
        b = st['b']; bc = cam.px(b['X'], b['Y'], b['h'] + db.BALL_R)
        k = ease(fz / 0.3)
        for tid, tm, u, d, _ in st['players']:
            if tm == 'green' and st.get('looks_at', {}).get(tid) == 'ball':
                hc = cam.px(u, d, db.PAWN_H * 0.9)
                ui.d.line((hc, (int(hc[0] + (bc[0] - hc[0]) * k), int(hc[1] + (bc[1] - hc[1]) * k))),
                          fill=(*BALL, 170), width=3)
    for x, y, txt, rl in role_marks:
        pill(ui, (int(x), int(y)), txt, 18, WHITE, db.GK_COL if rl == 'gk' else (60, 66, 78), 'mb', (10, 5), alpha=220)
    for x, y in ui_marks:
        pill(ui, (int(x), int(y)), 'אף מגן לא רואה אותו', 20, WHITE, RED, 'mb', (12, 6), alpha=int(200 + 55 * pulse))
    for e in ev:
        if e['t'] <= t and e['kind'] == 'touch':
            x, y = cam.px(e['X'], e['Y'])
            col = TEAM.get(e['team'], WHITE)
            ui.d.ellipse((x - 15, y - 15, x + 15, y + 15), fill=(*col, 235), outline=(*INK, 255), width=2)
            ui.text(str(e['n']), (x, y), 16, INK, True, 'mm')
    bimg = ui.done()
    img = base(); put_at(img, bimg[BY0:BY0 + BH, BX0:BX0 + BW].copy(), BX0, BY0, BW, BH, r=28)
    ui = UI(img)
    title(ui, 5, 'המהלך על לוח המשחק', 'כל שחקן הוא כלי משחק, והמשולש על הדשא מראה לאן הוא מסתכל', 255)
    # the side column: the beats, what we saw, what the eyes tell
    xr, xl = CW - 60, BX0 + BW + 40
    y = 200
    for i, b_ in enumerate(beats):
        on = i == bi; done = bi is not None and i < bi
        ui.card((xl, y, xr, y + 54), fill=(*b_['col'], 255) if on else ((40, 46, 58, 255) if done else (26, 31, 42, 255)), r=27)
        ui.text(f'{i + 1}  {b_["step"]}', (xr - 26, y + 27), 24, INK if on else (WHITE if done else MUTED), True, 'rm')
        y += 64
    y += 20
    ui.card((xl, y, xr, CH - 110), fill=(22, 27, 36, 245), r=24)
    if bt:
        al = 255 if fz is None or fz > 0.12 else int(255 * fz / 0.12)
        ui.text(bt['head'], (xr - 30, y + 50), 36, WHITE, True, 'rm', al)
        ui.text(bt['sub'], (xr - 30, y + 98), 24, (200, 206, 214), False, 'rm', al)
        ui.text('מה ראינו', (xr - 30, y + 160), 22, MUTED, True, 'rm', al)
        words = LESSON.get(bt['step'], '').split(' '); lines, cur = [], ''
        for wd in words:
            t_ = (cur + ' ' + wd).strip()
            if font(28).getlength(t_) > (xr - xl - 60) and cur:
                lines.append(cur); cur = wd
            else:
                cur = t_
        lines.append(cur)
        for j, l_ in enumerate(lines[:3]):
            ui.text(l_, (xr - 30, y + 204 + j * 40), 28, WHITE, False, 'rm', al)
    else:
        ui.text('המהלך מתחיל', (xr - 30, y + 50), 36, MUTED, True, 'rm')
    yy = y + 350
    ui.d.line((xl + 30, yy - 24, xr - 30, yy - 24), fill=(52, 58, 70, 255), width=2)
    ui.text('העיניים, עכשיו', (xr - 30, yy + 10), 22, MUTED, True, 'rm')
    n, of, nbl = hold('board_eyes', t, lambda: (*(st['watch']['green'] if st else (0, 0)), len(bl)))
    ui.text(f'{n} מתוך {of}', (xr - 30, yy + 64), 44, GREEN, True, 'rm')
    ui.text('מגנים מסתכלים על הכדור', (xr - 30, yy + 108), 24, (200, 206, 214), False, 'rm')
    for k_ in range(of):
        cx = xr - 40 - k_ * 34
        ui.d.ellipse((cx - 12, yy + 140 - 12, cx + 12, yy + 140 + 12), fill=(*GREEN, 255) if k_ < n else (46, 52, 64, 255))
    ui.text(f'{nbl}', (xr - 30, yy + 210), 44, RED, True, 'rm')
    ui.text('תוקפים קרובים לשער שאף מגן לא מסתכל לכיוונם', (xr - 30, yy + 254), 22, (200, 206, 214), False, 'rm')
    pill(ui, (BX0, CH - 52), EST + '  ·  כיוון המבט: מתנוחת הגוף', 20, EST_C, EST_BG, 'lm', (14, 7), outline=(*EST_C, 200))
    x = CW - 60
    for lab, col in (('תוקף', RED), ('מגן', GREEN), ('הכדור', BALL)):
        ui.d.ellipse((x - 22, CH - 64, x - 2, CH - 44), fill=(*col, 255))
        ui.text(lab, (x - 32, CH - 54), 22, (206, 212, 220), False, 'rm')
        x -= 32 + 22 * len(lab) // 2 + 50
    return ui.done()



def page_vision(last, VS, beats, f):
    """What the eyes teach: over the move, how many defenders watched the ball and how many attackers no one watched."""
    img = page_bg(last); ui = UI(img); a = int(255 * ease(f / 0.1))
    title(ui, 4, 'מה המבט מלמד אותנו', 'לאורך כל המהלך: כמה מגנים הסתכלו על הכדור, וכמה תוקפים נשארו מחוץ לשדה הראייה', a)
    VS = [v for v in VS if v[0] <= beats[-1]['t'] + 0.2]
    t0, t1 = VS[0][0], VS[-1][0]
    x0, x1, y0, y1 = 200, CW - 200, 330, 820
    X = lambda t: x1 - (t - t0) / (t1 - t0) * (x1 - x0)          # time runs right to left
    ui.card((60, 210, CW - 60, 960), fill=(18, 22, 30, 235), r=26)
    ui.text('אחוז המגנים שמסתכלים על הכדור', (CW - 90, 250), 26, GREEN, True, 'rm', a)
    ui.text('עמודות: תוקפים קרובים לשער שאף מגן לא מסתכל לכיוונם', (110, 250), 24, RED, True, 'lm', a)
    for pc in (0, 50, 100):
        y = y1 - (y1 - y0) * pc / 100
        ui.d.line((x0, y, x1, y), fill=(52, 58, 72, a), width=1 if pc else 2)
        ui.text(f'{pc}%', (x1 + 70, y), 22, MUTED, False, 'rm', a)
    mb = max(3, max(v[3] for v in VS))
    for k in range(1, mb + 1):
        y = y1 - (y1 - y0) * k / mb
        ui.text(str(k), (x0 - 40, y), 22, (200, 110, 120), False, 'mm', a)
    g = ease((f - 0.08) / 0.5); tcut = t0 + (t1 - t0) * g
    # green line: share of defenders watching the ball, smoothed
    sm = []
    for i in range(len(VS)):
        w_ = [VS[j] for j in range(max(0, i - 3), min(len(VS), i + 4)) if VS[j][2]]
        sm.append((VS[i][0], 100 * sum(v[1] for v in w_) / max(sum(v[2] for v in w_), 1)))
    pts = [(X(t), y1 - (y1 - y0) * p / 100) for t, p in sm if t <= tcut]
    if len(pts) > 1:
        ui.d.polygon(pts + [(pts[-1][0], y1), (pts[0][0], y1)], fill=(*GREEN, int(a * 0.16)))
    # red bars: attackers in the blind side
    bw = (x1 - x0) / len(VS) * 0.8
    for t, n, of, nb in VS:
        if t > tcut or nb == 0:
            continue
        x = X(t); h = (y1 - y0) * nb / mb
        ui.d.rectangle((x - bw / 2, y1 - h, x + bw / 2, y1), fill=(*RED, int(a * 0.8)))
    if len(pts) > 1:
        ui.d.line(pts, fill=(*GREEN, a), width=6, joint='curve')
    # the beats
    lastx, row = None, 0
    for i, b in enumerate(beats):
        x = X(b['t'])
        row = 1 - row if lastx is not None and abs(lastx - x) < 190 else 0; lastx = x
        if b['t'] > tcut:
            continue
        for yy in range(y0 - 10, y1 + 18 + 44 * row, 18):
            ui.d.line((x, yy, x, yy + 9), fill=(*b['col'], 150), width=2)
        pill(ui, (x, y1 + 40 + 44 * row), f'{i + 1} {b["step"]}', 21, INK, b['col'], 'mm', (12, 6), alpha=a)
    # the moment with the most attackers unseen
    pk = max(VS, key=lambda v: (v[3], -abs(v[0] - beats[-2]['t'])))
    if pk[3] and pk[0] <= tcut:
        x = min(max(X(pk[0]), x0 + 330), x1 - 330); y = max(y1 - (y1 - y0) * pk[3] / mb - 40, y0 + 10)
        pill(ui, (x, y), f'כאן {pk[3]} תוקפים לא היו בשדה הראייה של אף מגן', 22, WHITE, RED, 'mm', (14, 7), alpha=a)
    ui.text('תחילת המהלך', (x1, y1 + 120), 20, MUTED, False, 'rm', a); ui.text('קו השער', (x0, y1 + 120), 20, MUTED, False, 'lm', a)
    # what it teaches, in three cards
    w_all = 100 * sum(v[1] for v in VS) / max(sum(v[2] for v in VS), 1)
    share_bl = 100 * np.mean([v[3] > 0 for v in VS])
    hi_ = [v[3] for v in VS if v[2] and v[1] / v[2] >= 0.6]; lo_ = [v[3] for v in VS if v[2] and v[1] / v[2] < 0.4]
    seg = []
    for k in range(len(beats) - 1):
        w_ = [v[3] > 0 for v in VS if beats[k]['t'] <= v[0] < beats[k + 1]['t']]
        seg.append((np.mean(w_) if w_ else 0, k))
    sv, sk = max(seg)
    seg_txt = f'בעיקר בין "{beats[sk]["step"]}" ל"{beats[sk + 1]["step"]}" ({100 * sv:.0f}% מהזמן שם)' if sv else ''
    lob = next((b for b in beats if b['step'] == 'הרמה'), None)
    ln, lo = lob['st']['watch']['green'] if lob else (0, 0)
    shot = next((b for b in beats if b['step'] == 'בעיטה'), None)
    sn, so = shot['st']['watch']['green'] if shot else (0, 0)
    sb = len(blind(shot['st'])[0]) if shot else 0
    cards = [('עין על הכדור', GREEN, f'{w_all:.0f}% מהזמן',
              ['בממוצע, מגן הסתכל על הכדור פחות ממחצית הזמן' if w_all < 50 else 'בממוצע, רוב המגנים הסתכלו על הכדור',
               f'בהרמה: {ln} מתוך {lo}. כדור גבוה מושך את כל העיניים' if lo else '']),
             ('הצד העיוור', RED, f'{share_bl:.0f}% מהזמן',
              ['היה תוקף, במרחק של עד 30 מטר מהשער, שאף מגן לא הסתכל לכיוונו', seg_txt]),
             ('רגע הבעיטה', BALL, f'{sn} מתוך {so} מגנים',
              ['הסתכלו על הכדור כשהבעיטה יצאה', f'ו-{sb} תוקפים היו מחוץ לשדה הראייה' if sb else 'וכל התוקפים הקרובים היו בשדה הראייה של מגן'])]
    cw = (CW - 120 - 2 * 40) // 3; yc = 1000; hc = 300
    for k, (head, col, big, lines) in enumerate(cards):
        ak = int(255 * ease((f - 0.45 - 0.07 * k) / 0.2)); dy = int((1 - back_out((f - 0.45 - 0.07 * k) / 0.25)) * 40)
        xr = CW - 60 - k * (cw + 40); xl = xr - cw
        ui.card((xl, yc + dy, xr, yc + hc + dy), fill=(22, 27, 36, ak), r=24)
        ui.d.rounded_rectangle((xr - 12, yc + dy, xr, yc + hc + dy), 6, fill=(*col, ak))
        ui.text(head, (xr - 36, yc + 46 + dy), 28, col, True, 'rm', ak)
        ui.text(big, (xr - 36, yc + 116 + dy), 56, WHITE, True, 'rm', ak)
        for j, l_ in enumerate(lines):
            ui.text(l_, (xr - 36, yc + 190 + j * 42 + dy), 26, (200, 206, 214), False, 'rm', ak)
    ag = int(255 * ease((f - 0.5) / 0.2))
    pill(ui, (60, CH - 52), 'שדה ראייה: 40° לכל צד ועד 35 מטר  ·  כיוון המבט מתנוחת הגוף  ·  ' + EST, 20, EST_C, EST_BG,
         'lm', (14, 7), alpha=ag, outline=(*EST_C, ag))
    return ui.done()



# ------------------------------------------------------------------ the movement, from above
MOVE_FREEZE, TAIL_S, STATIC_KMH, FAST_KMH = 3.4, 1.4, 7.0, 18.0
MX0, MY0 = 60, 196                                    # the top-down pitch of the movement chapter
MS = (CH - 110 - MY0) / (D1 - D0)


class Moves:
    """Every tracked player as a smooth path in metres, with a speed at any time."""

    def __init__(self, PER, t_start, fps, t_end):
        raw = {}
        for k, per in enumerate(PER):
            t = t_start + k / fps
            for tid, tm, u, d, *_ in per:
                raw.setdefault(tid, []).append((t, u, d, tm))
        self.tr = {}
        for tid, rows in raw.items():
            if len(rows) < 8:
                continue
            T = np.array([r[0] for r in rows]); U = np.array([r[1] for r in rows]); Dd = np.array([r[2] for r in rows])
            tms = [r[3] for r in rows]; tm = max(set(tms), key=tms.count)
            # a running median removes single-frame jumps (a box on the wrong player, a bad foot point)
            Um = np.array([np.median(U[max(0, i - 4):i + 5]) for i in range(len(U))])
            Dm = np.array([np.median(Dd[max(0, i - 4):i + 5]) for i in range(len(Dd))])
            U, Dd = Um, Dm
            # then gaussian smoothing in time (handles gaps), sigma 0.4 s
            W = np.exp(-0.5 * ((T[:, None] - T[None, :]) / 0.4) ** 2)
            Us, Ds = (W @ U) / W.sum(1), (W @ Dd) / W.sum(1)
            self.tr[tid] = dict(T=T, U=Us, D=Ds, tm=tm)
        self.t0, self.t1 = t_start, t_end

    def at(self, tid, t):
        r = self.tr[tid]
        if t < r['T'][0] - 0.05 or t > r['T'][-1] + 0.05:
            return None
        return float(np.interp(t, r['T'], r['U'])), float(np.interp(t, r['T'], r['D']))

    def speed(self, tid, t, h=0.4):
        a, b = self.at(tid, t - h), self.at(tid, t + h)
        if a is None or b is None:
            return None
        return min(3.6 * math.dist(a, b) / (2 * h), 34.0)

    def team(self, t, tm):
        out = []
        for tid, r in self.tr.items():
            if r['tm'] == tm:
                p = self.at(tid, t)
                if p:
                    out.append((tid, p))
        return out

    def centroid(self, t, tm, ids=None):
        ps = [p for tid, p in self.team(t, tm) if ids is None or tid in ids]
        return (float(np.mean([p[0] for p in ps])), float(np.mean([p[1] for p in ps]))) if ps else None

    def shift(self, ta, tb, tm):
        """How the team's centre moved from ta to tb, over the players seen at both times."""
        ids = {i for i, _ in self.team(ta, tm)} & {i for i, _ in self.team(tb, tm)}
        if len(ids) < 3:
            return None, None
        return self.centroid(ta, tm, ids), self.centroid(tb, tm, ids)


def key_run(MV, t_a, t_b):
    """The fastest sustained attacking run between t_a and t_b: (tid, time of peak, km/h)."""
    best = None
    for tid, r in MV.tr.items():
        if r['tm'] != 'red':
            continue
        for t in np.arange(max(t_a, r['T'][0] + 0.3), min(t_b, r['T'][-1] - 0.3), 0.1):
            v = [MV.speed(tid, t + dt) for dt in (-0.3, 0, 0.3)]
            if None in v:
                continue
            s = min(v)                                    # sustained: the slowest of the three
            if best is None or s > best[2]:
                best = (tid, float(t), s)
    return best


def dir_word(du, dd):
    if abs(dd) >= abs(du):
        return 'לכיוון השער' if dd < 0 else 'הרחק מהשער'
    return 'שמאלה' if du > 0 else 'ימינה'


def move_info(MV, KR, ev):
    """What the key run did to both teams, measured over the same two seconds."""
    tid, tp, v = KR
    ta, tb = tp - 1.0, tp + 1.0
    out = dict(tid=tid, tp=tp, v=v, ta=ta, tb=tb)
    for tm in ('green', 'red'):
        c0, c1 = MV.shift(ta, tb, tm)
        out[tm] = (c0, c1, math.dist(c0, c1) if c0 and c1 else 0.0)
    ga, gb = [p[1] for _, p in MV.team(ta, 'green')], [p[1] for _, p in MV.team(tb, 'green')]
    out['line'] = (min(ga) if ga else None, min(gb) if gb else None)
    sp = [MV.speed(t_, tp) for t_ in MV.tr]
    sp = [s for s in sp if s is not None]
    out['static'] = sum(s < STATIC_KMH for s in sp); out['n'] = len(sp)
    return out


def hull(pts):
    if len(pts) < 3:
        return None
    return cv2.convexHull(np.array(pts, np.float32)).reshape(-1, 2)


_MSUM = {}


def move_summary(MV, ball):
    """What the side panels show: fixed for the whole move, so the eye can stay on the pitch."""
    if _MSUM:
        return _MSUM
    t_end = SHOT['tk'] if SHOT else MV.t1
    best = {}
    for tid, r in MV.tr.items():
        if r['tm'] not in ('red', 'green'):
            continue
        for k in range(int((t_end - MV.t0) / 0.2)):
            tt = MV.t0 + 0.6 + 0.2 * k
            a_, b_ = MV.at(tid, tt - 0.6), MV.at(tid, tt + 0.6)      # over 1.2 s: a jump in the tracking is not a run
            v = 3.6 * math.dist(a_, b_) / 1.2 if a_ and b_ else None
            if v and v > 30:
                continue
            if v and v > best.get(tid, (0, 0, 0))[0]:
                best[tid] = (v, r['tm'], tt)
    runs = sorted(best.items(), key=lambda q: -q[1][0])
    _MSUM['runs'] = [(tid, tm, v, tt) for tid, (v, tm, tt) in runs[:4]]

    def shape(t, tm):
        ps = [p for _, p in MV.team(t, tm)]
        return (max(p[0] for p in ps) - min(p[0] for p in ps), max(p[1] for p in ps) - min(p[1] for p in ps)) if len(ps) > 2 else (0, 0)
    _MSUM['shape'] = {tm: (shape(MV.t0 + 0.5, tm), shape(t_end - 0.3, tm)) for tm in ('red', 'green')}
    return _MSUM


def move_frame(t, MV, ball, ev, KI, fz):
    img = base()
    P = dm.Pitch(MX0, MY0, MS)
    cv2.rectangle(img, (P.ox - 10, P.oy - 10), (P.ox + P.pw + 10, P.oy + P.ph + 10), bgr((24, 30, 40)), -1)
    P.grass(img); P.lines(img)
    pulse = 0.5 + 0.5 * math.sin(t * 7)
    # team shapes: the area each team covers, its centre and where the centre is heading
    ov = img.copy()
    shapes = {}
    for tm in ('green', 'red'):
        pts = [P.px(*p) for _, p in MV.team(t, tm)]
        h = hull(pts); shapes[tm] = h
        if h is not None:
            cv2.fillPoly(ov, [h.astype(np.int32)], bgr(TEAM[tm]), cv2.LINE_AA)
    blend(img, ov, 0.14)
    for tm, h in shapes.items():
        if h is not None:
            cv2.polylines(img, [h.astype(np.int32)], True, bgr(TEAM[tm]), 2, cv2.LINE_AA)
    g = [p for _, p in MV.team(t, 'green')]
    if g:
        ln = min(p[1] for p in g)
        dashed(img, P.px(U1 - 1, ln), P.px(U0 + 1, ln), GREEN, 2, 14, 10)
    # the ball's trail
    rows = [r for r in ball.rows if t - 2.0 <= r['t'] <= t]
    for a_, b_ in zip(rows, rows[1:]):
        cv2.line(img, P.px(a_['X'], a_['Y']), P.px(b_['X'], b_['Y']), bgr(BALL), 3, cv2.LINE_AA)
    # tails: the last TAIL_S seconds of each player; a long tail is a fast run
    items = []
    for tid, r in MV.tr.items():
        p = MV.at(tid, t)
        if p is None:
            continue
        sp = MV.speed(tid, t) or 0.0
        tail = [MV.at(tid, t - TAIL_S * k / 12) for k in range(13)]
        tail = [P.px(*q) for q in tail if q]
        col = TEAM.get(r['tm'], GREY)
        for k in range(len(tail) - 1):
            w = max(1, int(9 * (1 - k / 12)))
            ov = img.copy(); cv2.line(ov, tail[k], tail[k + 1], bgr(col), w, cv2.LINE_AA); blend(img, ov, 0.75 * (1 - k / 12))
        items.append((tid, r['tm'], p, sp))
    ui_l = []
    for tid, tm, p, sp in items:
        c = P.px(*p); col = TEAM.get(tm, GREY)
        rr = 13 if sp >= STATIC_KMH else 10
        if sp >= FAST_KMH and tm != 'other':
            cv2.circle(img, c, int(22 + 4 * pulse), bgr(heat(min(sp / 30, 1))), 3, cv2.LINE_AA)
        cv2.circle(img, c, rr + 2, bgr(INK), -1, cv2.LINE_AA)
        cv2.circle(img, c, rr, bgr(col) if sp >= STATIC_KMH else tuple(int(v * 0.6) for v in bgr(col)), -1, cv2.LINE_AA)
        ui_l.append((tid, tm, c))
    b = ball.at(t)
    if b:
        c = P.px(b['X'], b['Y']); cv2.circle(img, c, 11, bgr(INK), -1, cv2.LINE_AA); cv2.circle(img, c, 9, bgr(BALL), -1, cv2.LINE_AA)
    # team centres, with where they head over the next second
    for tm in ('green', 'red'):
        c0, c1 = MV.shift(t, min(t + 1.0, MV.t1), tm)
        if c0 and c1:
            p0 = P.px(*c0); p1 = P.px(c0[0] + 2.5 * (c1[0] - c0[0]), c0[1] + 2.5 * (c1[1] - c0[1]))
            cv2.arrowedLine(img, p0, p1, bgr(WHITE), 6, cv2.LINE_AA, tipLength=0.3)
            cv2.arrowedLine(img, p0, p1, bgr(TEAM[tm]), 3, cv2.LINE_AA, tipLength=0.3)
            cv2.drawMarker(img, p0, bgr(WHITE), cv2.MARKER_DIAMOND, 26, 3, cv2.LINE_AA)
    # frozen on the key run: its path, and what both teams did meanwhile
    k = None
    if fz is not None and KI:
        k = ease(fz / 0.25)
        path = [MV.at(KI['tid'], KI['ta'] + (KI['tb'] - KI['ta']) * j / 20) for j in range(21)]
        path = [P.px(*q) for q in path if q]
        for a_, b_ in zip(path, path[1:]):
            cv2.line(img, a_, b_, bgr(BALL), 5, cv2.LINE_AA)
        if len(path) > 2:
            (x0_, y0_), (x1_, y1_) = path[-3], path[-1]; ang = math.atan2(y1_ - y0_, x1_ - x0_)
            tri = [(x1_ + 22 * math.cos(ang), y1_ + 22 * math.sin(ang)),
                   (x1_ + 14 * math.cos(ang + 2.4), y1_ + 14 * math.sin(ang + 2.4)),
                   (x1_ + 14 * math.cos(ang - 2.4), y1_ + 14 * math.sin(ang - 2.4))]
            cv2.fillPoly(img, [np.int32(tri)], bgr(BALL), cv2.LINE_AA)
        for tm in ('green', 'red'):
            c0, c1, _ = KI[tm]
            if c0 and c1:
                dashed(img, P.px(*c0), P.px(*c1), TEAM[tm], 4, 10, 6)
    ui = UI(img)
    if fz is not None and KI:
        q = MV.at(KI['tid'], t)
        if q:
            c = P.px(*q)
            pill(ui, (c[0], c[1] - 34), f'ריצת התוקף: {KI["v"]:.0f} קמ״ש', 22, INK, BALL, 'mb', (12, 6))
    else:
        fast = hold('move_fast', t, step=2.0, fn=lambda: {tid: round(sp_) for tid, tm_, _, sp_ in sorted(items, key=lambda q: -q[3])[:3]
                                             if sp_ >= FAST_KMH and tm_ != 'other'})
        placed = []                                       # labels must not sit on each other: push up until free
        for tid, tm, c in sorted(ui_l, key=lambda q: -q[2][1]):
            if tid in fast:
                x, y = c[0], c[1] - 34
                while any(abs(x - px_) < 150 and abs(y - py_) < 46 for px_, py_ in placed):
                    y -= 48
                if y < c[1] - 40:
                    ui.d.line((c[0], c[1] - 14, x, y), fill=(*WHITE, 160), width=2)
                placed.append((x, y))
                pill(ui, (x, y), f'{fast[tid]} קמ״ש', 20, INK, heat(min(fast[tid] / 30, 1)), 'mb', (10, 5), alpha=235)
    title(ui, 6, 'התנועה מלמעלה', 'כולם נעים בזמן אמת. זנב ארוך = ריצה מהירה, נקודה כהה = כמעט עומד, הצורה = השטח שהקבוצה תופסת', 255)
    # the side panel
    xl, xr = P.ox + P.pw + 50, CW - 60
    y = 200
    S_ = move_summary(MV, ball)
    ui.card((xl, y, xr, y + 330), fill=(22, 27, 36, 245), r=24)
    ui.text('הריצות המהירות במהלך', (xr - 30, y + 42), 26, WHITE, True, 'rm')
    ui.text('קמ״ש', (xl + 40, y + 42), 20, MUTED, False, 'lm')
    for j, (tid, tm, v_, tv) in enumerate(S_['runs']):
        yy = y + 100 + j * 56; col = TEAM.get(tm, GREY)
        on = abs(t - tv) < 0.8                             # light the row while that run happens; the numbers never change
        ui.text(f'{v_:.0f}', (xr - 30, yy), 30, col, True, 'rm')
        ui.text(('תוקף' if tm == 'red' else 'מגן') + f', שנייה {int(tv - MV.t0)}', (xr - 90, yy), 20,
                WHITE if on else MUTED, on, 'rm')
        bx1 = xr - 260; bx0 = xl + 40
        ui.d.rounded_rectangle((bx0, yy - 10, bx1, yy + 10), 10, fill=(40, 46, 58, 255))
        w_ = (bx1 - bx0) * min(v_ / 34, 1)
        ui.d.rounded_rectangle((bx1 - w_, yy - 10, bx1, yy + 10), 10, fill=(*col, 255 if on else 150))
    y += 350
    ui.card((xl, y, xr, y + 400), fill=(22, 27, 36, 245), r=24)
    ui.text('איך הקבוצות השתנו עד הבעיטה', (xr - 30, y + 42), 26, WHITE, True, 'rm')
    for j, (tm, name) in enumerate((('red', 'ההתקפה'), ('green', 'ההגנה'))):
        (w0, d0), (w1, d1) = S_['shape'][tm]
        yc = y + 150 + j * 130; col = TEAM[tm]
        # a picture, not numbers: dashed = the shape at the start, filled = at the kick (same scale for both teams)
        sc_ = 2.2; cx_ = xl + 100
        ui.d.rounded_rectangle((cx_ - w0 * sc_ / 2, yc - d0 * sc_ / 2, cx_ + w0 * sc_ / 2, yc + d0 * sc_ / 2), 6,
                               outline=(*col, 170), width=3)
        ui.d.rounded_rectangle((cx_ - w1 * sc_ / 2, yc - d1 * sc_ / 2, cx_ + w1 * sc_ / 2, yc + d1 * sc_ / 2), 6,
                               fill=(*col, 210))
        a0, a1 = w0 * d0, w1 * d1
        if w1 < 0.75 * w0:
            head = f'{name} התכנסה פנימה'
            sub = 'התוקפים נכנסו למרכז, מול השער' if tm == 'red' else 'המגנים נסגרו למרכז'
        elif a1 < 0.75 * a0:
            head = f'{name} נדחסה'
            sub = 'המגנים סגרו את המרווחים ביניהם' if tm == 'green' else 'התוקפים התקרבו זה לזה'
        elif a1 > 1.3 * a0:
            head, sub = f'{name} נפתחה', 'השחקנים התרחקו זה מזה'
        else:
            head, sub = f'{name} שמרה על צורתה', 'כמעט בלי שינוי'
        ui.text(head, (xr - 30, yc - 18), 30, col, True, 'rm')
        ui.text(sub, (xr - 30, yc + 22), 22, (206, 212, 220), False, 'rm')
    ui.text('מקווקו: בתחילת המהלך  ·  מלא: ברגע הבעיטה', (xr - 30, y + 370), 18, MUTED, False, 'rm')
    y += 420
    ui.card((xl, y, xr, CH - 110), fill=(22, 27, 36, 245), r=24)
    if fz is not None and KI:
        al = int(255 * ease(fz / 0.2))
        ui.text('ריצת התוקף המרכזית', (xr - 30, y + 44), 26, BALL, True, 'rm', al)
        ui.text(f'תוקף רץ ב-{KI["v"]:.0f} קמ״ש', (xr - 30, y + 102), 44, WHITE, True, 'rm', al)
        c0, c1, dg = KI['green']; _, _, dr = KI['red']
        lines = [f'באותן שתי שניות מרכז ההגנה זז {dg:.1f} מ׳ {dir_word(c1[0] - c0[0], c1[1] - c0[1]) if c0 and c1 else ""}',
                 f'ומרכז ההתקפה זז {dr:.1f} מ׳']
        l0, l1 = KI['line']
        if l0 is not None and l1 is not None:
            lines.append(f'קו ההגנה: מ-{l0:.0f} ל-{l1:.0f} מ׳ מהשער')
        lines.append(f'{KI["static"]} מתוך {KI["n"]} שחקנים כמעט לא זזו')
        for j, l_ in enumerate(lines):
            ui.text(l_, (xr - 30, y + 160 + j * 44), 24, (206, 212, 220), False, 'rm', al)
    else:
        ui.text('איך לקרוא', (xr - 30, y + 44), 26, MUTED, True, 'rm')
        for j, l_ in enumerate(['הזנב מראה היכן השחקן היה בשנייה וחצי האחרונה',
                                'טבעת ומהירות ליד שחקן: ריצה מעל 18 קמ״ש',
                                'החץ הלבן ממרכז הקבוצה: לאן כל הקבוצה זזה',
                                'הקו הירוק המקווקו: קו ההגנה']):
            ui.text(l_, (xr - 30, y + 100 + j * 44), 23, (206, 212, 220), False, 'rm')
    ui.text(f'שנייה {int(t - MV.t0)}', (P.ox + 24, P.oy + 30), 26, WHITE, True, 'lm')
    pill(ui, (60, CH - 52), EST + '  ·  המהירויות מוחלקות על פני חצי שנייה', 20, EST_C, EST_BG, 'lm', (14, 7),
         outline=(*EST_C, 200))
    return ui.done()


def features_page(last, tiles, f):
    """What the analysis adds: each tool, a real piece of the video, before and after."""
    img = page_bg(last)
    cols, rows_ = 3, 2; gx, gy = 36, 30
    tw = (CW - 120 - (cols - 1) * gx) / cols; th = (CH - 230 - 90 - (rows_ - 1) * gy) / rows_
    ih = int(th - 200)
    boxes = []
    for i, tl in enumerate(tiles):
        c, r = i % cols, i // cols
        x2 = int(CW - 60 - c * (tw + gx)); x1 = int(x2 - tw); y1 = int(230 + r * (th + gy))
        fk = (f - 0.05 - 0.07 * i) / 0.2; g = ease(fk)
        if g > 0:
            cv2.rectangle(img, (x1, y1), (x2, int(y1 + th)), bgr((22, 27, 36)), -1)
            crop = tl['img']; iw = int(tw - 32)
            sc_ = min(iw / crop.shape[1], ih / crop.shape[0])           # fit, never stretch
            fw, fh = int(crop.shape[1] * sc_), int(crop.shape[0] * sc_)
            cimg = np.full((ih, iw, 3), bgr((14, 17, 24)), np.uint8)
            cimg[(ih - fh) // 2:(ih - fh) // 2 + fh, (iw - fw) // 2:(iw - fw) // 2 + fw] = cv2.resize(crop, (fw, fh), interpolation=cv2.INTER_AREA)
            roi = img[y1 + 16:y1 + 16 + ih, x1 + 16:x1 + 16 + iw]
            img[y1 + 16:y1 + 16 + ih, x1 + 16:x1 + 16 + iw] = (roi * (1 - g) + cimg * g).astype(np.uint8)
        boxes.append((x1, x2, y1, g))
    ui = UI(img); a = int(255 * ease(f / 0.1))
    title(ui, 10, 'מה הניתוח מוסיף', 'כל כלי, על הסרטון עצמו: מה רואים בלעדיו, ומה יודעים איתו', a)
    for (x1, x2, y1, g), tl in zip(boxes, tiles):
        ak = int(255 * g)
        if ak <= 0:
            continue
        yt = y1 + 16 + ih
        ui.d.rounded_rectangle((x1, y1 + th - 8, x2, y1 + th), 4, fill=(*tl['col'], ak))
        ui.text(tl['name'], (x2 - 22, yt + 40), 34, tl['col'], True, 'rm', ak)
        ui.text('בלי: ' + tl['without'], (x2 - 22, yt + 92), 24, MUTED, False, 'rm', ak)
        ui.text('עם: ' + tl['with'], (x2 - 22, yt + 136), 26, WHITE, True, 'rm', ak)
    pill(ui, (60, CH - 52), EST, 22, EST_C, EST_BG, 'lm', (16, 8), alpha=a, outline=(*EST_C, a))
    return ui.done()


# ------------------------------------------------------------------ transitions
def whip(a, b, p):
    """Whip pan: the old picture flies out to the left, the new one in from the right, blurred by speed."""
    e = 0.5 - 0.5 * math.cos(math.pi * p)
    sh = int(e * CW)
    out = np.empty_like(a)
    out[:, :CW - sh] = a[:, sh:]
    out[:, CW - sh:] = b[:, :sh]
    k = int(2 + 90 * math.sin(math.pi * p))
    if k > 2:
        out = cv2.blur(out, (k, 1))
    return out


def zoom_in(a, b, p):
    """The new picture grows from 106% while the old one fades: for the cut from the title into the move."""
    e = ease(p); s = 1.06 - 0.06 * e
    M_ = cv2.getRotationMatrix2D((CW / 2, CH / 2), 0, s)
    bz = cv2.warpAffine(b, M_, (CW, CH), borderMode=cv2.BORDER_REFLECT)
    return cv2.addWeighted(a, 1 - e, bz, e, 0)


# ------------------------------------------------------------------ main

# ------------------------------------------------------------------ the kick and the ball's physics
import kick_bio as kb
import shot_physics as sp
KICK_S, PHYS_S, CLOSE_S = 13.0, 16.0, 13.0
SKEL = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]


def kick_tile(frame, pose, ids, ball_xy, size):
    """The shooter, cut from the sharpened frame, with the skeleton: kicking leg yellow, standing leg white."""
    x1, y1, x2, y2 = pose['crop']
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2; h = (y2 - y1) * 0.42
    X1, Y1 = int(max(cx - h, 0)), int(max(cy - h, 0)); X2, Y2 = int(min(cx + h, 1920)), int(min(cy + h, 1080))
    sc = size / max(X2 - X1, Y2 - Y1)
    t = cv2.resize(light(frame)[Y1:Y2, X1:X2], (int((X2 - X1) * sc), int((Y2 - Y1) * sc)), interpolation=cv2.INTER_CUBIC)
    kp = pose['kp'].copy(); kp[:, 0] = (kp[:, 0] - X1) * sc; kp[:, 1] = (kp[:, 1] - Y1) * sc
    H_, K_, A_, pH, pK, pA = ids
    for a_, b_ in SKEL:
        col = BALL if {a_, b_} <= {H_, K_, A_} else (WHITE if {a_, b_} <= {pH, pK, pA} else (170, 180, 196))
        th = 5 if col != (170, 180, 196) else 3
        cv2.line(t, tuple(int(v) for v in kp[a_, :2]), tuple(int(v) for v in kp[b_, :2]), bgr(INK), th + 3, cv2.LINE_AA)
        cv2.line(t, tuple(int(v) for v in kp[a_, :2]), tuple(int(v) for v in kp[b_, :2]), bgr(col), th, cv2.LINE_AA)
    for j in (H_, K_, A_, pH, pK, pA):
        cv2.circle(t, tuple(int(v) for v in kp[j, :2]), 6, bgr(INK), -1, cv2.LINE_AA)
        cv2.circle(t, tuple(int(v) for v in kp[j, :2]), 4, bgr(BALL if j in (H_, K_, A_) else WHITE), -1, cv2.LINE_AA)
    if ball_xy is not None:
        bx, by = (ball_xy[0] - X1) * sc, (ball_xy[1] - Y1) * sc
        if 0 <= bx < t.shape[1] and 0 <= by < t.shape[0]:
            cv2.circle(t, (int(bx), int(by)), int(7 * sc), bgr(BALL), 3, cv2.LINE_AA)
    out = np.full((size, size, 3), 18, np.uint8)
    oy, ox = (size - t.shape[0]) // 2, (size - t.shape[1]) // 2
    out[oy:oy + t.shape[0], ox:ox + t.shape[1]] = t
    return out, (kp[K_, :2] + [ox, oy])


def close_k(KD, f):
    """Close-up page progress -> (frame, frozen-at-contact). Slow motion, a pause on the contact."""
    CU = KD['cu']; kc = KD['kc']; ka, kb_ = max(CU['K0'], 214), min(CU['K1'], kc + 12)
    A, B, C = 0.06, 0.62, 0.76
    if f < A:
        return ka, False
    if f < B:
        return ka + (kc - ka) * (f - A) / (B - A), False
    if f < C:
        return kc, True
    return kc + (kb_ - kc) * min(1.0, (f - C) / (0.96 - C)), False


def page_closeup(last, KD, f):
    img = page_bg(last); CU = KD['cu']
    kf, frz = close_k(KD, f); k = int(round(kf)); k = min(max(k, CU['K0']), CU['K1'])
    m = CU['meta'][k]; v = light(CU['frames'][k - CU['K0']])
    side = CH - 230 - 90; sc2 = side / v.shape[0]
    v = cv2.resize(v, (side, side), interpolation=cv2.INTER_CUBIC)
    x2 = CW - 60; x1 = x2 - side; y1 = 230
    a = int(255 * ease(f / 0.06))
    img[y1:y1 + side, x1:x1 + side] = (img[y1:y1 + side, x1:x1 + side] * (1 - a / 255) + v * (a / 255)).astype(np.uint8)
    ui = UI(img)
    title(ui, 7, 'הבעיטה מקרוב', 'הבועט בהילוך איטי, מריצת ההכנה ועד שהכדור עוזב את הרגל', a)
    ui.d.rounded_rectangle((x1, y1, x2, y1 + side), 20, outline=(*(BALL if frz else (60, 68, 82)), a), width=4 if frz else 2)
    to = lambda p: (x1 + (p[0] - m['x0']) * m['sc'] * sc2, y1 + (p[1] - m['y0']) * m['sc'] * sc2)
    # the skeleton, faint, so the player stays visible under it
    near = [kk for kk in KD['good'] if abs(kk - k) <= 2 and kk <= KD['kc'] + 8]
    pose = KD['good'][min(near, key=lambda kk: abs(kk - k))] if near else None
    ask = int(200 * ease((f - 0.1) / 0.1))
    if pose is not None and ask > 0:
        kp = pose['kp']; H_, K_, A_, pH, pK, pA = KD['ids']
        for a_, b_ in SKEL:
            col = BALL if {a_, b_} <= {H_, K_, A_} else (WHITE if {a_, b_} <= {pH, pK, pA} else (170, 180, 196))
            ui.d.line((to(kp[a_]), to(kp[b_])), fill=(*col, ask if col != (170, 180, 196) else ask // 2), width=6 if col != (170, 180, 196) else 3)
        for j in (H_, K_, A_, pH, pK, pA):
            q = to(kp[j]); r = 8
            ui.d.ellipse((q[0] - r, q[1] - r, q[0] + r, q[1] + r), fill=(*(BALL if j in (H_, K_, A_) else WHITE), ask))
    if frz:
        pill(ui, (x2 - 24, y1 + 34), 'מגע בכדור', 30, INK, BALL, 'rm', (16, 8))
    pill(ui, (x1 + 24, y1 + 34), 'הילוך איטי פי 4', 22, WHITE, (30, 36, 48), 'lm', (12, 6), alpha=a)
    ui.text('מוגדל פי 4 מצילום המקור, בעזרת מודל שמחדד תמונה. הפרטים הקטנים מוגבלים באיכות המצלמה',
            (x2 - 10, y1 + side + 40), 19, MUTED, False, 'rm', a)
    # left: where on the pitch, and the phase we are in (changes only at the phase boundaries)
    lx0, lx1 = 60, x1 - 50; lw = lx1 - lx0; lh = 520; ww_ = int(lh * 16 / 9); wx0 = lx0 + (lw - ww_) // 2
    wide = light(KD['frames_at'](k)); wide = cv2.resize(wide, (ww_, lh), interpolation=cv2.INTER_AREA)
    img2 = ui.done(); img2[y1:y1 + lh, wx0:wx0 + ww_] = (img2[y1:y1 + lh, wx0:wx0 + ww_] * (1 - a / 255) + wide * (a / 255)).astype(np.uint8)
    ui = UI(img2); s_ = ww_ / 1920
    ui.d.rounded_rectangle((wx0, y1, wx0 + ww_, y1 + lh), 16, outline=(60, 68, 82, a), width=2)
    wx, wy, ww = m['x0'] * s_, m['y0'] * s_, 720 / m['sc'] * s_
    ui.d.rectangle((wx0 + wx, y1 + wy, wx0 + wx + ww, y1 + wy + ww), outline=(*BALL, a), width=3)
    pill(ui, (wx0 + ww_ - 14, y1 + 26), 'כאן נמצא הבועט', 20, INK, BALL, 'rm', (10, 5), alpha=a)
    cur = 0
    for i, (name, kk) in enumerate(KD['phases']):
        if k >= kk:
            cur = i
    yy = y1 + lh + 40
    for i, (name, kk) in enumerate(KD['phases']):
        on = i == cur; rh = 96
        ui.card((lx0, yy, lx1, yy + rh - 12), fill=(44, 52, 66) if on else CARD, r=18)
        if on:
            ui.d.rounded_rectangle((lx1 - 10, yy, lx1, yy + rh - 12), 5, fill=(*BALL, a))
        ui.d.ellipse((lx1 - 74, yy + 20, lx1 - 30, yy + 64), fill=(*(BALL if on else (60, 68, 82)), a))
        ui.text(str(i + 1), (lx1 - 52, yy + 42), 22, INK if on else WHITE, True, 'mm', a)
        ui.text(name, (lx1 - 96, yy + 30), 26, WHITE if on else (150, 158, 172), True, 'rm', a)
        ui.text(KD['subs'][name], (lx1 - 96, yy + 62), 20, (206, 212, 220) if on else MUTED, False, 'rm', a)
        yy += rh
    return ui.done()


def page_kick(last, KD, f):
    img = page_bg(last)
    n = len(KD['tiles']); gap = 26; size = int((CW - 120 - (n - 1) * gap) / n)
    pos = []
    for i in range(n):
        x2 = CW - 60 - i * (size + gap); x1 = x2 - size; y1 = 230
        g = ease((f - 0.05 - 0.09 * i) / 0.2)
        if g > 0:
            ti = KD['tiles'][i]['img']
            img[y1:y1 + size, x1:x1 + size] = (img[y1:y1 + size, x1:x1 + size] * (1 - g) + ti * g).astype(np.uint8)
        pos.append((x1, y1, x2))
    ui = UI(img); a = int(255 * ease(f / 0.1))
    title(ui, 7, 'הבעיטה, מהגוף אל הכדור',
          'השלד של הבועט בכל פריים, מריצת ההכנה ועד המשך התנועה: הרגל הבועטת בצהוב, רגל התמיכה בלבן', a)
    for i, (x1, y1, x2) in enumerate(pos):
        ak = int(255 * ease((f - 0.1 - 0.09 * i) / 0.2)); tl = KD['tiles'][i]
        if ak <= 0:
            continue
        ui.d.rounded_rectangle((x1, y1, x2, y1 + size), 18, outline=(*(BALL if tl['name'] == 'מגע בכדור' else (60, 68, 82)), ak),
                               width=4 if tl['name'] == 'מגע בכדור' else 2)
        pill(ui, (x2 - 14, y1 + 26), f'{i + 1}  {tl["name"]}', 22, INK, BALL if tl['name'] == 'מגע בכדור' else WHITE, 'rm',
             (12, 6), alpha=ak)
        kx, ky = tl['knee']
        pill(ui, (int(x1 + kx), int(y1 + ky - 34)), f'ברך {tl["knee_deg"]:.0f}°', 20, INK, BALL, 'mb', (10, 5), alpha=ak)
        ui.text(tl['sub'], (x2 - 6, y1 + size + 36), 23, (206, 212, 220), False, 'rm', ak)
    # the knee through the kick
    y0 = 230 + size + 80; x0c, x1c = 60, 1180
    ag = int(255 * ease((f - 0.5) / 0.2))
    ui.card((x0c, y0, x1c, CH - 110), fill=CARD, r=24)
    ui.text('זווית הברך של הרגל הבועטת', (x1c - 30, y0 + 40), 26, WHITE, True, 'rm', ag)
    ui.text('180° = רגל ישרה', (x0c + 30, y0 + 40), 20, MUTED, False, 'lm', ag)
    ser = KD['series']; k0, k1 = ser[0]['k'], ser[-1]['k']
    gx0, gx1, gy0, gy1 = x0c + 90, x1c - 40, y0 + 80, CH - 170
    Xk = lambda k: gx1 - (k - k0) / max(k1 - k0, 1) * (gx1 - gx0)
    Yd = lambda d: gy1 - (d - 90) / 90 * (gy1 - gy0)
    for d in (90, 135, 180):
        ui.d.line((gx0, Yd(d), gx1, Yd(d)), fill=(52, 58, 72, ag), width=1)
        ui.text(f'{d}°', (gx0 - 14, Yd(d)), 18, MUTED, False, 'rm', ag)
    gk = ease((f - 0.5) / 0.35)
    pts = [(Xk(r['k']), Yd(max(90, r['knee']))) for r in ser if r['k'] <= k0 + (k1 - k0) * gk]
    if len(pts) > 1:
        ui.d.line(pts, fill=(*BALL, ag), width=5, joint='curve')
    for i, (name, k) in enumerate(KD['phases']):
        x = Xk(k); on = name == 'מגע בכדור'
        ui.d.line((x, gy0, x, gy1), fill=(*(BALL if on else (90, 98, 116)), ag), width=2 if on else 1)
        ui.d.ellipse((x - 15, gy1 + 12, x + 15, gy1 + 42), fill=(*(BALL if on else (60, 68, 82)), ag))
        ui.text(str(i + 1), (x, gy1 + 27), 18, INK if on else WHITE, True, 'mm', ag)
    ui.text('המספרים מתאימים לשלבים שלמעלה  ·  הקו מוחלק על פני כמה פריימים', (x0c + 30, CH - 140), 17, MUTED, False, 'lm', ag)
    # what the kick was
    cards = KD['cards']
    cw = (CW - 60 - (x1c + 30) - 20) / 2; ch = (CH - 110 - y0 - 20) / 2
    for i, (head, big, sub, col) in enumerate(cards[:4]):
        r_, c_ = i // 2, i % 2
        xr = CW - 60 - c_ * (cw + 20); xl = xr - cw; yt = y0 + r_ * (ch + 20)
        ak = int(255 * ease((f - 0.6 - 0.05 * i) / 0.2))
        ui.card((xl, yt, xr, yt + ch), fill=CARD, r=22)
        ui.d.rounded_rectangle((xr - 10, yt, xr, yt + ch), 5, fill=(*col, ak))
        ui.text(head, (xr - 28, yt + 34), 21, MUTED, False, 'rm', ak)
        ui.text(big, (xr - 28, yt + 86), 40, col, True, 'rm', ak)
        ui.text(sub, (xr - 28, yt + 134), 19, (200, 206, 214), False, 'rm', ak)
    ag2 = int(255 * ease((f - 0.7) / 0.2))
    pill(ui, (60, CH - 52), 'הזוויות נמדדו בתמונה (מצלמה אחת, מהצד)  ·  הכוח ומהירות הרגל חושבו ממהירות הכדור, לפי מחקרים על בעיטות  ·  ' + EST, 19,
         EST_C, EST_BG, 'lm', (14, 7), alpha=ag2, outline=(*EST_C, ag2))
    return ui.done()


def arrow(ui, p, q, col, w=5, a=255, head=16):
    ui.d.line((p, q), fill=(*col, a), width=w)
    ang = math.atan2(q[1] - p[1], q[0] - p[0])
    ui.d.polygon([q, (q[0] - head * math.cos(ang - 0.45), q[1] - head * math.sin(ang - 0.45)),
                  (q[0] - head * math.cos(ang + 0.45), q[1] - head * math.sin(ang + 0.45))], fill=(*col, a))


def phys_time(PH, f):
    """Page progress -> (simulation time, frozen-at-bar progress or None)."""
    tk, tb, te = PH['tk'], PH['bar_t'], PH['sim']['T'][-1]
    A, B, C = 0.12, 0.42, 0.56          # intro, flight to the bar, the freeze, then the rest
    if f < A:
        return tk, None
    if f < B:
        return tk + (tb - tk) * (f - A) / (B - A), None
    if f < C:
        return tb, (f - B) / (C - B)
    return tb + (te - tb) * min(1.0, (f - C) / (0.97 - C)), None


def page_physics(last, PH, f):
    img = page_bg(last); ui = UI(img); a = int(255 * ease(f / 0.08))
    title(ui, 7, 'הפיזיקה של הכדור',
          'מסלול אחד שמציית לחוקי הפיזיקה ותואם את מה שהמצלמה ראתה: מהבעיטה אל המשקוף, למעלה, ובחזרה לדשא', a)
    s = PH['sim']; T, P, V, W = s['T'], s['P'], s['V'], s['W']
    t, fz = phys_time(PH, f)
    k = min(max(int(round((t - T[0]) / sp.DT)), 0), len(T) - 1)
    # the flight unrolled: distance the ball travelled (along its path, on the ground) against height
    x0, x1, y0, y1 = 60, 1640, 230, CH - 100
    ui.card((x0, y0, x1, y1), fill=(16, 22, 28, 245), r=26)
    SS = s['S']; smax = float(SS[-1]) + 1.0; zmax = 8.6
    gx0, gx1, gz0, gz1 = x0 + 90, x1 - 50, y1 - 90, y0 + 90
    sx = (gx1 - gx0) / smax; sz = (gz0 - gz1) / zmax
    X = lambda d: gx0 + d * sx
    Z = lambda z: gz0 - z * sz
    ui.d.rectangle((gx0 - 30, Z(0), gx1 + 30, Z(0) + 10), fill=(40, 96, 70, a))
    for z_ in (2, 4, 6):
        ui.d.line((gx0, Z(z_), gx1, Z(z_)), fill=(40, 46, 58, a), width=1)
        ui.text(f'{z_} מ׳', (gx0 - 14, Z(z_)), 18, MUTED, False, 'rm', a)
    for d_ in range(0, int(smax), 5):
        ui.text(f'{d_}', (X(d_), Z(0) + 30), 18, MUTED, False, 'mm', a)
    ui.text('מטרים שהכדור עבר מהבעיטה', ((gx0 + gx1) / 2, Z(0) + 62), 19, MUTED, False, 'mm', a)
    # the goal, where the ball met the crossbar
    kb_ = int(round((PH['bar_t'] - T[0]) / sp.DT)); sb = float(SS[kb_])
    rb = max(7, int(sp.BAR_R * sz * 1.3)); bx_, bz_ = X(sb) + rb * 0.7, Z(sp.BAR_Z)
    ui.d.line((bx_, Z(0), bx_, bz_), fill=(*WHITE, a), width=7)
    ui.d.ellipse((bx_ - rb, bz_ - rb, bx_ + rb, bz_ + rb), fill=(*WHITE, a))
    ui.text('משקוף', (bx_ + 18, bz_ + 4), 20, WHITE, True, 'lm', a)
    ui.d.line((X(0), Z(0) - 4, X(0), Z(0) + 14), fill=(*BALL, a), width=3)
    ui.text('הבעיטה', (X(0), Z(0) - 22), 19, BALL, True, 'mm', a)
    # where the camera saw it: the fitted path is drawn through these
    for o_t in PH['obs_t']:
        j = int(round((o_t - T[0]) / sp.DT))
        if 0 <= j < len(T) and o_t <= t + 1e-6:
            ui.d.ellipse((X(SS[j]) - 5, Z(P[j, 2]) - 5, X(SS[j]) + 5, Z(P[j, 2]) + 5), outline=(*WHITE, int(a * 0.8)), width=2)
    pts = [(X(SS[j]), Z(P[j, 2])) for j in range(0, k + 1, 6)]
    if len(pts) > 1:
        ui.d.line(pts, fill=(*BALL, int(a * 0.8)), width=5, joint='curve')
    for e in s['ev']:
        if e['t'] <= t:
            j = int(round((e['t'] - T[0]) / sp.DT)); ex, ez = X(SS[j]), Z(P[j, 2])
            ui.d.ellipse((ex - 11, ez - 11, ex + 11, ez + 11), outline=(*RED, a), width=3)
            if e['kind'] == 'ground':
                ui.text('ניתור בדשא', (ex, ez - 30), 19, WHITE, True, 'mm', a)
    if t >= PH['apex_t']:
        j = int(round((PH['apex_t'] - T[0]) / sp.DT))
        pill(ui, (X(SS[j]), Z(P[j, 2]) - 34), f'נקודת השיא: {PH["apex"] - sp.R:.1f} מ׳', 20, INK, BALL, 'mb', (10, 5), alpha=a)
    # the ball, its spin, and the forces on it
    p, v, w = P[k], V[k], W[k]
    cx, cz = X(SS[k]), Z(p[2]); r_ = 15
    ui.d.ellipse((cx - r_, cz - r_, cx + r_, cz + r_), fill=(*BALL, 255), outline=(*INK, 255), width=3)
    spin_ang = float(s['spin'][k])
    for dd in (0, math.pi / 2):
        ang = spin_ang + dd
        ui.d.line((cx - r_ * math.cos(ang), cz - r_ * math.sin(ang), cx + r_ * math.cos(ang), cz + r_ * math.sin(ang)),
                  fill=(*INK, 220), width=2)
    in_air = p[2] > sp.R + 0.02
    if in_air and fz is None:
        Fs = 34.0                                                   # pixels per newton
        vh = np.array([v[0], v[1], 0.0]); uh = vh / (np.linalg.norm(vh) + 1e-9)
        g = np.array([0, 0, -sp.M * sp.G])
        sv = np.linalg.norm(v); drag = -0.5 * sp.RHO * sp.CD * sp.A * sv * v
        mag = sp.accel(v, w, np.zeros(3)) * sp.M - g - drag
        labs = []
        for F, col, lab in ((g, WHITE, 'כוח המשיכה'), (drag, RED, 'גרר אוויר'), (mag, ZONE, 'אפקט מגנוס (מהסיבוב)')):
            Fp = np.array([F @ uh, -F[2]])
            if np.linalg.norm(Fp) * Fs >= 10:
                arrow(ui, (cx, cz), (cx + Fp[0] * Fs, cz + Fp[1] * Fs), col, 5)
            labs.append((col, lab, np.linalg.norm(F)))
        vals = hold('ph_forces', f * PHYS_S, lambda: [q[2] for q in labs])
        for i, (col, lab, _) in enumerate(labs):
            ui.text(f'{lab}: {vals[i]:.1f} ניוטון', (x0 + 40, y0 + 150 + 36 * i), 21, col, True, 'lm')
        ui.text('החצים: הכוחות על הכדור ברגע זה', (x0 + 40, y0 + 112), 18, MUTED, False, 'lm')
    hv = hold('ph_head', f * PHYS_S, lambda: (3.6 * np.linalg.norm(v), p[2] - sp.R, np.linalg.norm(w) * 60 / (2 * math.pi)))
    ui.text(f'מהירות {hv[0]:.0f} קמ״ש  ·  גובה {max(hv[1], 0):.1f} מ׳  ·  סיבוב {hv[2]:.0f} סל״ד',
            (x1 - 30, y0 + 40), 26, WHITE, True, 'rm', a)
    ui.text('עיגול לבן: היכן שהמצלמה ראתה את הכדור', (x1 - 30, y0 + 78), 18, MUTED, False, 'rm', a)
    # the crossbar, frozen and magnified
    if fz is not None:
        b = PH['bar']; kk = ease(fz / 0.2)
        ix0, iy0, iw = x0 + 40, y0 + 60, 520
        ui.card((ix0, iy0, ix0 + iw, iy0 + iw), fill=(10, 14, 20, int(250 * kk)), r=22, outline=(*BALL, int(255 * kk)), width=3)
        cxx, cyy = ix0 + iw / 2 + 40, iy0 + iw / 2 + 40; S_ = 700
        ui.d.ellipse((cxx - sp.BAR_R * S_, cyy - sp.BAR_R * S_, cxx + sp.BAR_R * S_, cyy + sp.BAR_R * S_), fill=(*WHITE, int(255 * kk)))
        n = b['n']; bc = (cxx - n[1] * (sp.R + sp.BAR_R) * S_, cyy - n[2] * (sp.R + sp.BAR_R) * S_)
        ui.d.ellipse((bc[0] - sp.R * S_, bc[1] - sp.R * S_, bc[0] + sp.R * S_, bc[1] + sp.R * S_), outline=(*BALL, int(255 * kk)), width=5)
        vi, vo = b['v_in'], b['v_out']
        arrow(ui, (bc[0] + vi[1] * 11, bc[1] + vi[2] * 11), bc, RED, 7, int(255 * kk), 22)
        arrow(ui, bc, (bc[0] - vo[1] * 11, bc[1] - vo[2] * 11), GREEN, 7, int(255 * kk), 22)
        ui.text('פגיעה במשקוף', (ix0 + iw - 24, iy0 + 34), 26, BALL, True, 'rm', int(255 * kk))
        ui.text(f'פגע ב-{PH["bar_in"] * 3.6:.0f} קמ״ש, ניתז ב-{PH["bar_out"] * 3.6:.0f} קמ״ש', (ix0 + iw - 24, iy0 + iw - 76), 22,
                WHITE, True, 'rm', int(255 * kk))
        ui.text(f'{100 * PH["bar_loss"]:.0f}% מהאנרגיה אבדו  ·  סיבוב אחרי הפגיעה: {PH["rpm_after"]:.0f} סל״ד', (ix0 + iw - 24, iy0 + iw - 40),
                19, (206, 212, 220), False, 'rm', int(255 * kk))
        ui.text('אדום: לפני הפגיעה  ·  ירוק: אחריה', (ix0 + 24, iy0 + 34), 18, MUTED, False, 'lm', int(255 * kk))
    # the laws and the numbers
    xl, xr = x1 + 30, CW - 60
    ui.card((xl, y0, xr, y0 + 470), fill=CARD, r=24)
    ui.text('מה נכלל בחישוב', (xr - 28, y0 + 40), 26, WHITE, True, 'rm', a)
    laws = [('כוח המשיכה', '9.81 מ׳/ש׳² כלפי מטה'), ('גרר אוויר', f'צפיפות אוויר 1.2, מקדם גרר {sp.CD:.2f}'),
            ('אפקט מגנוס', 'סיבוב הכדור מסיט אותו'), ('רוח', f'לא נמדדה. רוח צד של 5 מ׳/ש׳ הייתה מסיטה ב-{PH["wind_shift"]:.1f} מ׳'),
            ('משקוף', f'מקדם ניתור {PH["e_bar"]:.2f}, חיכוך {PH["mu_bar"]:.2f}'), ('דשא', f'מקדם ניתור {PH["e_g"]:.2f}, חיכוך {PH["mu_g"]:.2f}'),
            ('הכדור', '430 גרם, קוטר 22 ס״מ')]
    for i, (h_, v_) in enumerate(laws):
        yy = y0 + 96 + i * 52
        ui.text(h_, (xr - 28, yy), 22, BALL, True, 'rm', a)
        ui.text(v_, (xr - 180, yy), 20, (206, 212, 220), False, 'rm', a)
    ui.card((xl, y0 + 490, xr, y1), fill=CARD, r=24)
    ui.text('התוצאות', (xr - 28, y0 + 530), 26, WHITE, True, 'rm', a)
    res = [('יציאה מהרגל', f'{PH["kmh"]:.0f} קמ״ש, {PH["launch"]:.0f}° מעל הדשא'),
           ('עד המשקוף', f'הגיע אליו אחרי {PH["flight_t"]:.2f} שנ׳ ואיבד בדרך {100 * PH["drag_loss"]:.0f}% ממהירותו'),
           ('אחרי המשקוף', f'עלה לגובה {PH["apex"] - sp.R:.1f} מ׳ ונחת כעבור {PH["land_t"] - PH["bar_t"]:.1f} שנ׳'),
           ('בפגיעה במשקוף', f'כוח של כ-{PH["bar_force"]:.0f} ניוטון, {100 * PH["bar_loss"]:.0f}% מהאנרגיה אבדו'),
           ('התאמה למצלמה', f'סטייה של {PH["rms_px"]:.0f} פיקסלים בממוצע, על פני {PH["n_obs"]} פריימים')]
    for i, (h_, v_) in enumerate(res):
        yy = y0 + 590 + i * 92
        ui.text(h_, (xr - 28, yy), 22, BALL, True, 'rm', a)
        ui.text(v_, (xr - 28, yy + 38), 21, (206, 212, 220), False, 'rm', a)
    pill(ui, (60, CH - 52), 'סל״ד = סיבובים לדקה  ·  ' + EST, 20, EST_C, EST_BG, 'lm', (14, 7), outline=(*EST_C, 200))
    return ui.done()


SHOT = None                                           # the fitted physical shot (shot_physics.summary_c)


def load_shot(path):
    """The crossbar shot as one physical path: fit_shot.py fitted it to the camera, here it is run again."""
    global SHOT
    if not os.path.exists(path):
        return None
    d = pickle.load(open(path, 'rb'))
    obs = [dict(t=t, q=np.array(q), P=np.array(P)) for t, q, P in zip(d['obs_t'], d['obs_q'], d['obs_P'])]
    sh = sp.ShotC(obs, d['p_kick'], d['t_end']); sh.x = np.array(d['x'])
    SHOT = sp.summary_c(sh)
    s = SHOT['sim']
    s['S'] = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(s['P'][:, :2], axis=0), axis=1))])
    SHOT['obs_t'] = d['obs_t']
    s['spin'] = np.concatenate([[0], np.cumsum(np.linalg.norm(s['W'][:-1], axis=1) * sp.DT)])
    SHOT['land_t'] = SHOT['ground'][0]['t'] if SHOT['ground'] else s['T'][-1]
    return SHOT


def shot_at(t):
    """The simulated ball at time t: centre, velocity, spin vector and how far it has turned (radians)."""
    s = SHOT['sim']; k = min(max(int(round((t - s['T'][0]) / sp.DT)), 0), len(s['T']) - 1)
    return s['P'][k], s['V'][k], s['W'][k], s['spin'][k]


def build_kick(frames_at, tr, ball, ev):
    """The shooter's pose through the kick, the five phase tiles and the cards."""
    POSE = pickle.load(open(os.path.join(dm.ROOT, 'demo', 'clip_kick_pose.pkl'), 'rb'))
    kc = int(round((SHOT['tk'] - dm.T_START) * FPS))
    bpx = {}

    def ball_px(k):
        if k not in bpx:
            st = dm.state(tr, ball, ev, dm.T_START + k / FPS); b = st and st['b']
            bpx[k] = np.array([b['x'], b['y']]) if b else np.array([0.0, 0.0])
        return bpx[k]
    R_ = kb.analyse(POSE, ball_px, kc, FPS, v_ball=SHOT['speed'])
    w = SHOT['w0']; v = SHOT['v0']; vh = v / np.linalg.norm(v)
    side = abs(w[2]) * 60 / (2 * math.pi)                    # spin about the vertical: it curls the ball sideways
    top = abs(w @ np.cross(vh, [0, 0, 1])) * 60 / (2 * math.pi)
    part, why = kb.foot_part(SHOT['kmh'], SHOT['launch'], SHOT['rpm'], side)
    ks_ = [r['k'] for r in R_['series']]; kn_ = np.array([r['knee'] for r in R_['series']])
    ser = []
    for i, r in enumerate(R_['series']):                      # a running median: one bad skeleton should not spike it
        if kc - 18 <= r['k'] <= kc + 9:
            ser.append(dict(r, knee=float(np.median(kn_[max(i - 2, 0):i + 3]))))
    S = {r['k']: r for r in R_['series']}
    subs = {'ריצת הכנה': 'ריצה אל הכדור, הגוף זקוף',
            'הצעד האחרון': 'צעד ארוך: רגל התמיכה בדרך אל הכדור',
            'הנפה לאחור': 'הברך מכופפת: הרגל נדרכת כמו קפיץ',
            'מגע בכדור': f'רגל התמיכה ליד הכדור, ברך {R_["plant_knee"]:.0f}°',
            'המשך התנועה': 'הרגל ממשיכה קדימה ולמעלה'}
    tiles = []; size = int((CW - 120 - 4 * 26) / 5)
    for name, k in R_['phases']:
        im, kn = kick_tile(frames_at(k), R_['good'][k], R_['ids'], ball_px(k) if k <= kc + 1 else None, size)
        tiles.append(dict(img=im, name=name, knee=kn, knee_deg=S[k]['knee'], sub=subs[name]))
    leg = 'שמאל' if R_['kick'] == 'L' else 'ימין'
    cards = [('הרגל הבועטת', leg, 'לפי השלד. רגל התמיכה ננעצת ממש ליד הכדור', WHITE),
             ('החלק בכף הרגל (הוסק מהכדור)', part, why + '. בסרטון הרגל מטושטשת מכדי לראות זאת', BALL),
             ('כוח ממוצע במגע', f'{R_["force"]:.0f} ניוטון', f'כמו משקל של {R_["force"] / 9.81:.0f} ק״ג, במשך כ-10 אלפיות השנייה', RED),
             ('מהירות כף הרגל', f'{3.6 * R_["foot_speed"]:.0f} קמ״ש',
              f'הכדור יצא מהר יותר: {SHOT["kmh"]:.0f} קמ״ש, בזווית {SHOT["launch"]:.0f}°', GREEN)]
    print('kick', R_['kick'], 'phases', R_['phases'], 'back', round(R_['back_knee']), 'contact', round(R_['contact_knee']),
          'force', round(R_['force']), 'side rpm', round(side), 'top rpm', round(top), part)
    CU = None
    cp = os.path.join(dm.ROOT, 'demo', 'clip_closeup.mp4')
    if os.path.exists(cp):
        cap = cv2.VideoCapture(cp); fr = []
        while True:
            ok, im = cap.read()
            if not ok:
                break
            fr.append(im)
        CU = dict(pickle.load(open(os.path.join(dm.ROOT, 'demo', 'clip_closeup.pkl'), 'rb')), frames=fr)
    return dict(tiles=tiles, series=ser, phases=R_['phases'], cards=cards, good=R_['good'], ids=R_['ids'], kc=kc,
                subs=subs, cu=CU, ball_px=ball_px, frames_at=frames_at)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True)
    ap.add_argument('--slow', type=float, default=1.0)
    ap.add_argument('--height', type=int, default=1440)
    ap.add_argument('--still', type=float, default=None, help='video time (s), or -2 rotate, -1 intro, 1e4 numbers, 2e4 where, 3e4 analyst, 4e4 gaze, 5e4 vision, 6e4 questions, 7e4+i story beat i, 8e4 value, 9e4+i board beat i (+0.6: not frozen), 1e5 movement at the key run, 1e5+s movement at second s')
    a = ap.parse_args()

    ball = dm.Ball()
    for r in ball.rows:
        PEAK[r['piece']] = max(PEAK.get(r['piece'], 0.0), r['h'])
    load_shot(os.path.join(dm.ROOT, 'demo', 'clip_shot.pkl'))
    print('shot', SHOT and {k: round(float(SHOT[k]), 2) for k in ('kmh', 'launch', 'rpm', 'bar_t', 'apex', 'land_t', 'rms_px')})
    d = ae.load(dm.DET); d = dict(d, frames=[f for f in d['frames'] if 920 < f['t'] < 945])
    tr = dac.Track(d)
    ev = dm.find_touches(ball, tr)
    t_start, t_end = ball.ts[0], ball.ts[-1]
    dm.T_START = t_start
    if os.path.exists(dm.PLAYERS):
        dm.PER = pickle.load(open(dm.PLAYERS, 'rb'))
    elif os.path.exists(dm.YOLO_DETS):
        dm.PER, _ = ptk.build(dm.RAW, pickle.load(open(dm.YOLO_DETS, 'rb')), t_start, FPS, lambda tt: dac.state_at(tr, tt))
        pickle.dump(dm.PER, open(dm.PLAYERS, 'wb'))

    class Frames:
        fr = []
    for k in range(0, len(dm.PER or []), 3):
        tt = t_start + k / FPS; s0 = dac.state_at(tr, tt)
        if s0:
            Frames.fr.append(dict(t=tt, W2I=s0['W2I'], players=ptk.place(dm.PER[k], s0['W2I'])))
    global GAZE
    if os.path.exists(GAZE_PKL):
        GAZE = pickle.load(open(GAZE_PKL, 'rb'))
    elif os.path.exists(POSE_PKL) and dm.PER:
        GAZE = gz.build(pickle.load(open(POSE_PKL, 'rb')), dm.PER, lambda tt: dac.state_at(tr, tt), t_start, FPS, ptk.place)
        pickle.dump(GAZE, open(GAZE_PKL, 'wb'))
    A = dm.analyse(Frames if Frames.fr else tr, ball, ev, t_start, t_end)
    A['nframes'] = len(Frames.fr) or len(tr.fr)
    panel = Panel(ball, ev)
    ctx = dict(tr=tr, ball=ball, ev=ev, panel=panel)

    # who looked at the ball, over the move
    wsum = {'red': [0, 0], 'green': [0, 0]}; zone_t = None
    G = {'red': {}, 'green': {}}                              # what each team looked at, over the move
    for k in range(0, len(dm.PER or []), 2):
        tt = t_start + k / FPS; st = state(tr, ball, ev, tt)
        if st is None:
            continue
        team_of = {p[0]: p[1] for p in st['players']}
        for tid, tg in st['looks_at'].items():
            if team_of.get(tid) in G:
                G[team_of[tid]][tg] = G[team_of[tid]].get(tg, 0) + 1
        for tm in wsum:
            wsum[tm][0] += st['watch'][tm][0]; wsum[tm][1] += st['watch'][tm][1]
        if zone_t is None and st.get('ball_zone'):
            zone_t = tt
    share = {tm: (n / of if of else None) for tm, (n, of) in wsum.items()}
    A['watch'] = share
    VS = []                                                   # the eyes over the move: (t, watching, of, blind attackers)
    for k in range(0, len(dm.PER or []), 2):
        tt = t_start + k / FPS; st = state(tr, ball, ev, tt)
        if st:
            n_, of_ = st['watch']['green']; bl_, _ = blind(st)
            VS.append((tt, n_, of_, len(bl_)))
    hi_ = [b for _, n, o, b in VS if o and n / o >= 0.6]; lo_ = [b for _, n, o, b in VS if o and n / o < 0.4]
    print('blind: mean', np.mean([v[3] for v in VS]), 'share>0', np.mean([v[3] > 0 for v in VS]),
          'when watching', np.mean(hi_) if hi_ else None, len(hi_), 'when not', np.mean(lo_) if lo_ else None, len(lo_))

    def word(p):
        return '-' if p is None else ('רוב הזמן' if p > 0.6 else 'בערך חצי מהזמן' if p > 0.4 else 'פחות מחצי מהזמן')

    def moment_map(t):
        img = base(); P = panel.P; st = state(tr, ball, ev, t)
        panel.map(img, st, t)
        ui = UI(img)
        for e in ev:
            if e['t'] <= t:
                x, y = P.px(e['X'], e['Y']); col = TEAM.get(e['team'], WHITE) if e['kind'] == 'touch' else BALL
                ui.d.ellipse((x - 11, y - 11, x + 11, y + 11), fill=(*col, 240), outline=(*INK, 255), width=2)
                ui.text(str(e['n']), (x, y), 13, INK, True, 'mm')
        img = ui.done()
        return img[P.oy - 8:P.oy + P.ph + 8, P.ox - 8:P.ox + P.pw + 8].copy(), st

    spots = [(ev[0]['t'] + 0.05 if ev else t_start + 0.5, 'הבנייה', GOLD)]
    if zone_t:
        spots.append((zone_t + 0.1, 'כניסה לאזור ה-Assist', ZONE))
    if A['shot']:
        spots.append((A['shot']['t'], 'רגע הבעיטה', BALL))
    moments = []
    for n, (tt, head, col) in enumerate(spots, 1):
        mp, st = moment_map(tt)
        moments.append(dict(n=n, t=tt, head=head, col=col, map=mp, lines=moment_lines(st, ev, tt)))
        if A['shot'] and tt == A['shot']['t']:
            A['watch_shot'] = st['watch']

    sh = A.get('at_shot') or {}; rb, gb = sh.get('red_box', 0), sh.get('green_box', 0)
    ln = [r['line'] for r in A['series'] if r['line'] is not None]
    notes = [(f'{rb} מול {gb} ברחבה בבעיטה', 'יתרון מספרי להגנה' if gb > rb else 'התוקפים לא בנחיתות', RED),
             (f'לחץ על הבועט: {sh.get("press") or 0:.1f} מטר', 'המרחק של המגן הקרוב אליו', GREEN)]
    if ln:
        notes.append((f'קו ההגנה נסוג {ln[0] - ln[-1]:.0f} מטר', f'מ-{ln[0]:.0f} ל-{ln[-1]:.0f} מטר מהשער', GREEN))
    notes.append((f'הגנה: {word(share["green"])}', 'הירוקים מסתכלים על הכדור', GREEN))
    notes.append((f'התקפה: {word(share["red"])}', 'האדומים מסתכלים על הכדור', RED))
    A['notes'] = notes
    print('watch share', share, 'zone_t', zone_t)

    def read(t):
        src, (w_, h_) = (SR_CLIP, (1920, 1080)) if SR_CLIP and os.path.exists(SR_CLIP) else (dm.RAW, (1280, 720))
        k_ = int(round(max(t - t_start, 0) * FPS))
        r = subprocess.run(['ffmpeg', '-loglevel', 'error', '-i', src, '-vf', f'select=eq(n\\,{k_})', '-frames:v', '1',
                            '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'], capture_output=True)
        return np.frombuffer(r.stdout, np.uint8).reshape(h_, w_, 3).copy()

    size = (int(round(CW * a.height / CH / 2)) * 2, a.height)
    pages = [(OUTRO_S, lambda last, f: page_numbers(last, f, ev, ball)),
             (HEAT_S, lambda last, f: page_where(last, A, ev, f)),
             (ANALYST_S, lambda last, f: page_analyst(last, A, moments, f)),
             (QA_S, lambda last, f: page_qa(last, A, ev, ball, f))]
    P2 = dm.Pitch(SX + STORY_W + 48, SYV + 40, (CW - 60 - (SX + STORY_W + 48) - 16) / (U1 - U0))
    beats = make_beats(ctx, A, zone_t)

    def vcrop(img, x, y, w, aspect):
        """A piece of the video slot of a rendered frame, given in 1920x1080 video pixels."""
        sc = VWD / 1920; h = w / aspect
        x0 = min(max(x - w / 2, 0), 1920 - w); y0 = min(max(y - h / 2, 0), 1080 - h)
        return img[int(VY + y0 * sc):int(VY + (y0 + h) * sc), int(VX + x0 * sc):int(VX + (x0 + w) * sc)].copy()

    def feature_tiles(read_frame):
        asp = 2.29; out = []
        def at(t):
            return frame_of(read_frame(t), t, ctx), state(tr, ball, ev, t)
        im, st = at(932.0)
        fx = [((p[4][0] + p[4][2]) / 2, p[4][3]) for p in st['players']]
        mx, my = np.median([p[0] for p in fx]), np.median([p[1] for p in fx])
        out.append(dict(img=vcrop(im, mx, my - 40, 1150, asp), name='זיהוי שחקנים', col=WHITE,
                        without='שחקנים קטנים במצלמה רחבה', **{'with': 'כל שחקן מסומן וממוקם, בכל פריים'}))
        b = beats[1]; im, st = at(b['t'])
        out.append(dict(img=vcrop(im, st['b']['x'], st['b']['y'], 760, asp), name='הכדור בתלת-ממד', col=BALL,
                        without='כדור קטן שנבלע ברקע', **{'with': 'מסלול, גובה ומהירות בכל רגע'}))
        tz = (zone_t or b['t']) + 0.3; im, st = at(tz)
        out.append(dict(img=vcrop(im, st['b']['x'], st['b']['y'], 1200, asp), name='אזורי Assist', col=ZONE,
                        without='לא ברור מתי ההתקפה מסוכנת', **{'with': 'האזור מסומן ונדלק כשהכדור נכנס'}))
        tb = beats[3]['t']; im, st = at(tb)
        c = dm.to_img(st['W2I'], 0, 12)
        out.append(dict(img=vcrop(im, c[0], c[1], 900, asp), name='כיוון מבט', col=RED,
                        without='לא רואים לאן כל שחקן מסתכל', **{'with': 'חץ מבט לכל שחקן: מי עוקב אחרי הכדור'}))
        P = panel.P
        mp = im[P.oy - 8:P.oy + P.ph + 8, P.ox - 8:P.ox + P.pw + 8]
        hh = int(mp.shape[1] / asp); mp = mp[max(0, mp.shape[0] // 2 - hh // 2 - 40):][:hh]
        out.append(dict(img=mp.copy(), name='מבט מלמעלה', col=GREEN,
                        without='זווית אחת, העומק מעוות', **{'with': 'מפה טקטית: מרווחים, קו הגנה, מסלול'}))
        stp = im[SY0 + 136:SY1, VX + int(VWD * 0.38):VX + VWD]
        out.append(dict(img=stp.copy(), name='ציר המהלך', col=GOLD,
                        without='רק תחושה של מהלך מהיר', **{'with': 'שלבים, נגיעות וקרבה לשער על ציר אחד'}))
        return out

    pc = {tm: {tg: 100 * n / max(sum(G[tm].values()), 1) for tg, n in G[tm].items()} for tm in G}
    print('gaze targets %', {tm: {k: round(v) for k, v in pc[tm].items()} for tm in pc})
    gb, gr = pc['green'].get('ball', 0), pc['green'].get('rival', 0)
    rb, rf = pc['red'].get('ball', 0), pc['red'].get('goal', 0) + pc['red'].get('away', 0)
    G['words'] = {'green': [f'על הכדור {gb:.0f}%, על תוקף {gr:.0f}%',
                            'עקבו בעיקר אחרי הכדור, פחות אחרי התוקפים סביבם' if gb > gr + 10 else
                            ('שמרו עין גם על התוקפים, לא רק על הכדור' if gr >= gb - 10 else '')],
                  'red': [f'על הכדור {rb:.0f}%, על השער או שטח פנוי {rf:.0f}%',
                          'הסתכלו גם קדימה: אל השער ואל שטח פנוי לקבלת הכדור' if rf >= 20 else 'עקבו בעיקר אחרי הכדור']}
    G['beats'] = [(b['step'], tuple(b['st']['watch']['green'])) for b in beats]
    low = min((b for b in G['beats'] if b[1][1] and b[0] != 'בנייה'), key=lambda b: b[1][0] / b[1][1], default=None)
    G['finding'] = ([f'ברגע ה{low[0]} רק {low[1][0]} מתוך {low[1][1]} מגנים הסתכלו על הכדור',
                     'מגן שלא רואה את הכדור עלול להגיב מאוחר, וזה בדיוק מה שאנליסט יבדוק בווידאו']
                    if low else ['אין מספיק כיווני מבט לממצא'])
    sh_t = A['shot']['t'] if A['shot'] else t_end - 1
    gimg = base(); P_old = panel.P
    panel.P = dm.Pitch(80, 300, (1180 - 40) / (U1 - U0))
    panel.map(gimg, state(tr, ball, ev, sh_t), sh_t, by_target=True)
    Pg = panel.P; gmap = gimg[Pg.oy - 8:Pg.oy + Pg.ph + 8, Pg.ox - 8:Pg.ox + Pg.pw + 8].copy(); panel.P = P_old
    pages.insert(3, (GAZE_S, lambda last, f: page_gaze(last, G, gmap, f)))
    pages.insert(4, (VISION_S, lambda last, f: page_vision(last, VS, beats, f)))

    MV = Moves(dm.PER, t_start, FPS, t_end)
    shot_t = A['shot']['t'] if A['shot'] else beats[-1]['t']
    KR = key_run(MV, t_start + 0.5, shot_t)
    KI = move_info(MV, KR, ev) if KR else None
    print('key run', KR, KI and {k: KI[k] for k in ('green', 'red', 'line', 'static', 'n')})
    PH = SHOT
    if a.still is not None:
        if 11e4 <= a.still < 14e4:
            last = frame_of(read(t_end - 0.05), t_end - 0.05, ctx)
            if a.still >= 13e4:
                out = page_closeup(last, build_kick(lambda k: read(t_start + k / FPS), tr, ball, ev), a.still - 13e4)
            elif a.still < 12e4:
                out = page_kick(last, build_kick(lambda k: read(t_start + k / FPS), tr, ball, ev), 0.97)
            else:
                out = page_physics(last, PH, (a.still - 12e4) or 0.97)
            cv2.imwrite(a.out, cv2.resize(out, size, interpolation=cv2.INTER_AREA)); return
        if 10e4 <= a.still < 11e4:
            tt = KI['tp'] if a.still - 10e4 < 0.5 and KI else t_start + (a.still - 10e4)
            out = move_frame(tt, MV, ball, ev, KI, 0.6 if a.still == 10e4 else None)
            cv2.imwrite(a.out, cv2.resize(out, size, interpolation=cv2.INTER_AREA)); return
        if 9e4 <= a.still < 10e4:
            i = int(a.still - 9e4); bt = beats[min(i, len(beats) - 1)]
            if i >= len(beats):                               # 9e4 + 10 + s: the board at second s after the kick
                tt = SHOT['tk'] + (a.still - 9e4 - 10)
                out = board_frame(tt, beats, len(beats) - 1, None, ctx, db.Board(BW, BH, BX0, BY0))
                cv2.imwrite(a.out, cv2.resize(out, size, interpolation=cv2.INTER_AREA)); return
            out = board_frame(bt['t'], beats, i, None if a.still - 9e4 - i > 0.5 else 0.5, ctx, db.Board(BW, BH, BX0, BY0))
            cv2.imwrite(a.out, cv2.resize(out, size, interpolation=cv2.INTER_AREA)); return
        if 7e4 <= a.still < 8e4:
            i = int(a.still - 7e4); bt = beats[i]
            out = story_frame(read(bt['t']), bt['t'], beats, i, 0.6, ctx, P2)
            cv2.imwrite(a.out, cv2.resize(out, size, interpolation=cv2.INTER_AREA)); return
        if 8e4 <= a.still < 9e4:
            last = frame_of(read(t_end - 0.05), t_end - 0.05, ctx)
            out = features_page(last, feature_tiles(read), 0.97)
            cv2.imwrite(a.out, cv2.resize(out, size, interpolation=cv2.INTER_AREA)); return
        if a.still <= -2:
            out = rotate_page(frame_of(read(t_start), t_start, ctx), 0.9)
        elif a.still < 0:
            out = intro_page(frame_of(read(t_start), t_start, ctx), 0.9)
        elif a.still >= 1e4:
            last = frame_of(read(t_end - 0.05), t_end - 0.05, ctx)
            out = pages[int(a.still // 1e4) - 1][1](last, 0.97)
        else:
            out = frame_calm(read(a.still), a.still, ctx)
        cv2.imwrite(a.out, cv2.resize(out, size, interpolation=cv2.INTER_AREA)); return

    wr = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
                           '-s', f'{size[0]}x{size[1]}', '-r', f'{FPS:.5f}', '-i', '-', '-c:v', 'libx264',
                           '-preset', 'slow', '-crf', '17', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', a.out],
                          stdin=subprocess.PIPE)
    put = lambda img: wr.stdin.write(cv2.resize(img, size, interpolation=cv2.INTER_AREA).tobytes())
    src, (fw, fh) = (SR_CLIP, (1920, 1080)) if SR_CLIP and os.path.exists(SR_CLIP) else (dm.RAW, (1280, 720))
    rd = subprocess.Popen(['ffmpeg', '-loglevel', 'error', '-i', src, '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'],
                          stdout=subprocess.PIPE)
    frames = []
    while True:
        buf = rd.stdout.read(fw * fh * 3)
        if len(buf) < fw * fh * 3:
            break
        frames.append(np.frombuffer(buf, np.uint8).reshape(fh, fw, 3).copy())
    rd.wait()
    nT = int(TRANS_S * FPS)
    first = frame_calm(frames[0], t_start, ctx)
    n_rot = int(1.8 * FPS)
    rot_last = None
    for i in range(n_rot):
        rot_last = rotate_page(first, i / n_rot); put(rot_last)
    n_in = int(2.4 * FPS)
    for i in range(nT):
        put(whip(rot_last, intro_page(first, 0), (i + 1) / nT))
    title_last = None
    for i in range(n_in):
        title_last = intro_page(first, i / n_in); put(title_last)
    for i in range(nT):
        put(zoom_in(title_last, first, (i + 1) / nT))
    rep = max(1, int(round(a.slow)))
    last = None
    for k, img in enumerate(frames):
        last = frame_calm(img, t_start + k / FPS, ctx)
        for _ in range(rep):
            put(last)
    prev = last

    def run_pages(pp, prev):
        for secs, page in pp:
            n = int(secs * FPS)
            for i in range(nT):
                put(whip(prev, page(last, 0.6 * i / nT / max(secs, 1)), (i + 1) / nT))
            for i in range(n):
                prev = page(last, i / n); put(prev)
        return prev
    prev = run_pages(pages[:5], prev)
    # the move on the game board: real time, frozen on each beat
    B = db.Board(BW, BH, BX0, BY0)
    bseq = []; bi = None; nfb = int(BOARD_FREEZE * FPS); k = 0
    t_stop = beats[-1]['t'] + 0.6
    t_bstop = min(SHOT['land_t'] + 0.5, t_end) if SHOT else t_stop     # on the board: to the bar, up, and down
    while t_start + k / FPS <= t_bstop:
        t = t_start + k / FPS
        for j, b in enumerate(beats):
            if (bi is None or j > bi) and b['t'] <= t:
                bi = j
                for i in range(nfb):
                    bseq.append((b['t'], j, i / nfb))
        bseq.append((t, bi, None)); k += BOARD_SPEED
    first_b = board_frame(bseq[0][0], beats, bseq[0][1], bseq[0][2], ctx, B)
    for i in range(nT):
        put(whip(prev, first_b, (i + 1) / nT))
    for t, j, fz in bseq:
        prev = board_frame(t, beats, j, fz, ctx, B); put(prev)
    for _ in range(int(0.8 * FPS)):
        put(prev)
    # the movement from above: real time, frozen on the key run
    mseq = []; done_ = False; k = 0
    while t_start + k / FPS <= t_stop:
        t = t_start + k / FPS
        if KI and not done_ and t >= KI['tp']:
            done_ = True
            mseq += [(KI['tp'], i / int(MOVE_FREEZE * FPS)) for i in range(int(MOVE_FREEZE * FPS))]
        mseq.append((t, None)); k += 1
    first_m = move_frame(mseq[0][0], MV, ball, ev, KI, mseq[0][1])
    for i in range(nT):
        put(whip(prev, first_m, (i + 1) / nT))
    for t, fz in mseq:
        prev = move_frame(t, MV, ball, ev, KI, fz); put(prev)
    for _ in range(int(0.8 * FPS)):
        put(prev)
    if SHOT:
        KD = build_kick(lambda k: frames[min(k, len(frames) - 1)], tr, ball, ev)
        prev = run_pages(([(CLOSE_S, lambda last, f: page_closeup(last, KD, f))] if KD['cu'] else []) +
                         [(KICK_S, lambda last, f: page_kick(last, KD, f)),
                          (PHYS_S, lambda last, f: page_physics(last, PH, f))], prev)
    prev = run_pages(pages[5:], prev)
    # the move explained: replay at double speed, frozen on each beat
    def frame_at(t):
        return frames[min(max(int(round((t - t_start) * FPS)), 0), len(frames) - 1)]
    seq = []                                                  # (t, beat index, freeze progress)
    bi = None; nf = int(FREEZE_S * FPS); k = 0
    while k < len(frames):
        t = t_start + k / FPS
        for j, b in enumerate(beats):
            if (bi is None or j > bi) and b['t'] <= t:
                bi = j
                for i in range(nf):
                    seq.append((b['t'], j, i / nf))
        seq.append((t, bi, None)); k += STORY_SPEED
    first_story = story_frame(frame_at(seq[0][0]), seq[0][0], beats, seq[0][1], seq[0][2], ctx, P2)
    for i in range(nT):
        put(whip(prev, first_story, (i + 1) / nT))
    for t, j, fz in seq:
        prev = story_frame(frame_at(t), t, beats, j, fz, ctx, P2); put(prev)
    for _ in range(int(0.6 * FPS)):
        put(prev)
    tiles = feature_tiles(frame_at)
    n = int(FEAT_S * FPS)
    for i in range(nT):
        put(whip(prev, features_page(last, tiles, 0.6 * i / nT / FEAT_S), (i + 1) / nT))
    for i in range(n):
        put(features_page(last, tiles, i / n))
    wr.stdin.close(); wr.wait()
    print(a.out, len(frames), 'video frames')


if __name__ == '__main__':
    main()
