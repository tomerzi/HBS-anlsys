#!/usr/bin/env python3
"""Demo clip, broadcast style: the red attack at 0:15:27-0:15:40.

Video side: assist zones, every player (team colour), the ball with a glow and a fading trail, its shadow and
height when it is in the air, a pop-up for every touch (what kind, how fast, how far from goal), a live ball HUD
(speed, height, distance to goal) and a timeline of the touches.  Panel: top-down mini-map with the path of the
move, numbered touches, the last defender's line, live numbers of the move, player counts and the ball-height
graph.  An opening title card and a closing summary card.

The ball is NOT the automatic tracker's: its pixel is the hand label (round 5, segment 2, every 3rd frame) and
its place on the pitch and height come from the physics fit of those labels (claude_runpod/physics/out/seg2_fit.csv).
Touches are where the fit starts a new piece; their names come from the physics only (rolling / flying, speed,
height at the start).  A team is named only when one player of one team is within 1.5 m of the ball.
Players, teams and the camera: results/full_match/detections_ballA_fixed.pkl.gz (dropped players re-detected).

  python demo_minimap.py --out demo/attack.mp4 [--slow 2] [--still 936.5 --out pic.jpg]
"""
import argparse, bisect, csv, math, os, pickle, subprocess, sys

import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import analyze_events as ae
import draw_assist_clips as dac
import players_track as ptk
from assist_zone_events import project, zone_of, zone_outline

RAW = os.path.join(ROOT, 'claude_runpod/ball_physics_videos/physics2_attack_high_shot_0h15m25s_raw.mp4')
LABELS = os.path.join(ROOT, 'claude_runpod/ball_physics_videos/physics2_attack_high_shot_0h15m25s_labels.csv')
FIT = os.path.join(ROOT, 'claude_runpod/physics/out/seg2_fit.csv')
DET = os.path.join(ROOT, 'results/full_match/detections_ballA_fixed.pkl.gz')
YOLO_DETS = os.path.join(ROOT, 'demo', 'clip_person_dets.pkl')        # YOLO persons, every frame of RAW
PLAYERS = os.path.join(ROOT, 'demo', 'clip_players_every_frame.pkl')  # cache of players_track.build
PER, T_START = None, None
FPS = 30000 / 1001
VW, VH, PW = 1920, 1080, 900
R_BALL, AIR_M, BAR = 0.11, 0.5, 2.44
INTRO_S, OUTRO_S = 2.0, 4.0
FONT_DIR = os.path.join(ROOT, 'demo', 'fonts')         # Rubik (SIL Open Font License), Hebrew + Latin
FONT_W = {False: 'Rubik-500.ttf', True: 'Rubik-700.ttf', 'x': 'Rubik-800.ttf'}
FONT_SCALE = 1.14

# RGB for PIL, BGR for OpenCV: bgr(c).  One colour = one meaning, everywhere (video, map, pages):
#   red / green = the two teams, amber = the ball, cyan = the assist zones, white = the player on the ball.
RED, GREEN, GREY = (255, 77, 109), (0, 224, 150), (168, 178, 194)
BALL = (255, 228, 60)                       # the ball and everything about it (trail, path, height)
ZONE = (92, 156, 255)                       # assist zones
GOLD, WHITE, INK = (178, 148, 255), (246, 248, 252), (12, 16, 26)
EST_C, EST_BG = (196, 181, 253), (34, 28, 58)        # the 'estimate' notes
ORANGE = BALL
MUTED = (150, 158, 170)
CARD, CARD2 = (16, 20, 28, 220), (26, 31, 41, 255)
BG = (11, 14, 20)
TEAM = {'red': RED, 'green': GREEN, 'other': GREY}
PITCH_A, PITCH_B, LINE = (24, 70, 58), (20, 62, 52), (220, 232, 236)
EST = 'הערכה: המצלמה דו-ממדית והעולם תלת-ממדי'


def bgr(c):
    return tuple(int(v) for v in c[:3][::-1])


_fonts = {}


def font(size, bold=False):
    k = (size, bold)
    if k not in _fonts:
        w = 'x' if (bold and size >= 40) else bool(bold)
        _fonts[k] = ImageFont.truetype(os.path.join(FONT_DIR, FONT_W[w]), int(round(size * FONT_SCALE)),
                                       layout_engine=ImageFont.Layout.RAQM)
    return _fonts[k]


class UI:
    """Draw translucent cards and (Hebrew, right-to-left) text with PIL on top of an OpenCV picture."""

    def __init__(self, img):
        self.img = img
        self.layer = Image.new('RGBA', (img.shape[1], img.shape[0]), (0, 0, 0, 0))
        self.d = ImageDraw.Draw(self.layer)

    def card(self, box, fill=CARD, r=18, outline=None, width=0):
        self.d.rounded_rectangle(box, r, fill=fill, outline=outline, width=width)

    def text(self, txt, xy, size, col=WHITE, bold=False, anchor='rm', alpha=255):
        heb = any('֐' <= ch <= '׿' for ch in txt)
        self.d.text(xy, txt, font=font(size, bold), fill=(*col[:3], alpha), anchor=anchor, direction='rtl' if heb else None)

    def done(self):
        base = Image.fromarray(self.img[:, :, ::-1]).convert('RGBA')
        out = Image.alpha_composite(base, self.layer).convert('RGB')
        self.img[:] = np.asarray(out)[:, :, ::-1]
        return self.img


def ease(x):
    x = min(max(x, 0.0), 1.0)
    return 1 - (1 - x) ** 3


def fmt(t):
    return f"{int(t // 3600)}:{int(t // 60 % 60):02d}:{t % 60:04.1f}"


# ------------------------------------------------------------------ the ball and the touches
class Ball:
    def __init__(self):
        lab = {round(float(r['t']), 3): r for r in csv.DictReader(open(LABELS))}
        self.rows = []
        for r in csv.DictReader(open(FIT)):
            t = round(float(r['t']), 3); l = lab.get(t)
            if l is None:
                continue
            self.rows.append(dict(t=t, x=float(l['x']), y=float(l['y']), X=float(r['X']), Y=float(r['Y']),
                                  h=max(float(r['Z']) - R_BALL, 0.0), Z=float(r['Z']), piece=r['piece'], model=r['model']))
        self.ts = [r['t'] for r in self.rows]
        # speed (km/h) from neighbours inside the same piece (the fit is smooth inside a piece)
        for i, r in enumerate(self.rows):
            nb = [j for j in (i - 1, i + 1) if 0 <= j < len(self.rows) and self.rows[j]['piece'] == r['piece']]
            v = [math.dist((r['X'], r['Y'], r['Z']), (self.rows[j]['X'], self.rows[j]['Y'], self.rows[j]['Z'])) /
                 abs(self.rows[j]['t'] - r['t']) for j in nb]
            r['v'] = 3.6 * float(np.mean(v)) if v else 0.0

    def at(self, t):
        i = bisect.bisect_left(self.ts, t)
        if i == 0 or i >= len(self.rows):
            r = self.rows[min(i, len(self.rows) - 1)]
            return dict(r) if abs(r['t'] - t) < 0.06 else None
        a, b = self.rows[i - 1], self.rows[i]
        w = (t - a['t']) / (b['t'] - a['t'])
        out = {k: a[k] + (b[k] - a[k]) * w for k in ('t', 'x', 'y', 'X', 'Y', 'h', 'Z', 'v')}
        out['piece'] = a['piece']
        return out

    def trail(self, t, back):
        r = [x for x in self.rows if t - back <= x['t'] <= t]
        b = self.at(t)
        return r + ([b] if b else [])


def find_touches(ball, tr):
    """A new piece of the physics fit = the ball was touched.  Name it from the physics; team only if clear."""
    ev, rows = [], ball.rows
    starts = [i for i, r in enumerate(rows) if i > 0 and r['piece'] != rows[i - 1]['piece']]
    for i in starts:
        r = rows[i]
        piece = [x for x in rows if x['piece'] == r['piece']]
        v = float(np.median([x['v'] for x in piece[:3]])); top = max(x['h'] for x in piece)
        if r['Y'] < -0.5:                                   # behind the goal line: the ball is out
            continue
        if r['model'] == 'flight':
            if r['h'] > 2.0:
                name = 'הכדור ניתז למעלה'
            elif r['h'] > AIR_M:
                name = 'נגיעה באוויר'
            else:
                name = 'בעיטה' if v >= 60 else 'הרמה'
        else:
            name = 'מסירה' if v >= 30 else ('כדרור' if v >= 10 else 'שליטה בכדור')
        st = dac.state_at(tr, r['t'])
        team = None
        if st and r['h'] < 1.5:
            near = sorted((math.hypot(u - r['X'], d - r['Y']), tm) for _, tm, u, d, _ in st['players'] if tm != 'other')
            close = [tm for dd, tm in near if dd <= 1.2]
            around = {tm for dd, tm in near if dd <= 2.5}
            if close and len(around) == 1:
                team = close[0]
        ev.append(dict(t=r['t'], name=name, v=v, top=top, h=r['h'], dist=math.hypot(r['X'], r['Y']), team=team,
                       X=r['X'], Y=r['Y'], kind='touch'))
    # the ball crossing the goal line
    for a, b in zip(rows, rows[1:]):
        if a['Y'] > 0 >= b['Y']:
            w = a['Y'] / (a['Y'] - b['Y'])
            h = a['h'] + (b['h'] - a['h']) * w; u = a['X'] + (b['X'] - a['X']) * w
            ev.append(dict(t=a['t'] + w * (b['t'] - a['t']), name='הכדור בקו השער', v=a['v'], h=h, top=h, dist=0.0,
                           team=None, X=u, Y=0.0, kind='goalline', inside=abs(u) < 3.66))
    ev.sort(key=lambda e: e['t'])
    for n, e in enumerate(ev, 1):
        e['n'] = n
    return ev


# ------------------------------------------------------------------ state per video frame
def state(tr, ball, ev, t):
    st = dac.state_at(tr, t)
    if st is None:
        return None
    if PER is not None:                                     # players on every frame (players_track.py)
        k = int(round((t - T_START) * FPS))
        if 0 <= k < len(PER):
            st['players'] = ptk.place(PER[k], st['W2I'])
            st['filled'] = {p[0] for p in PER[k] if not p[6]}
    b = ball.at(t); st['b'] = b
    holder = None
    if b and b['h'] < 1.2:
        near = [(math.hypot(u - b['X'], d - b['Y']), tid) for tid, tm, u, d, _ in st['players'] if tm != 'other']
        if near and min(near)[0] <= ae.POSSESS_M:
            holder = min(near)[1]
    st['holder'] = holder
    st['inside'] = {z for z in (zone_of(u, d, st['zones']) for _, tm, u, d, _ in st['players'] if tm != 'other') if z}
    bz = zone_of(b['X'], b['Y'], st['zones']) if b else None      # ball in a zone: show that zone only
    st['ball_zone'] = bz
    st['zones_show'] = {bz: st['zones'][bz]} if bz else st['zones']
    if bz:
        st['inside'] = {bz}
    st['trail'] = ball.trail(t, 1.2)
    greens = [d for _, tm, u, d, _ in st['players'] if tm == 'green' and abs(u) < 34]
    st['last_def'] = min(greens) if greens else None
    past = [r for r in ball.rows if r['t'] <= t]
    st['so_far'] = dict(touches=sum(e['t'] <= t and e['kind'] == 'touch' for e in ev),
                        vmax=max((r['v'] for r in past if r['piece'] != ball.rows[0]['piece']), default=0),
                        hmax=max((r['h'] for r in past), default=0),
                        dist=sum(math.dist((p['X'], p['Y']), (q['X'], q['Y'])) for p, q in zip(past, past[1:])
                                 if p['piece'] == q['piece']))
    return st


def to_img(W2I, X, Y):
    p = W2I @ np.array([X, Y, 1.0])
    return p[:2] / p[2]

# ------------------------------------------------------------------ drawing helpers
def glow(img, c, r, col, strength=0.9):
    H, W = img.shape[:2]
    x0, y0 = max(c[0] - 3 * r, 0), max(c[1] - 3 * r, 0); x1, y1 = min(c[0] + 3 * r, W), min(c[1] + 3 * r, H)
    if x1 <= x0 or y1 <= y0:
        return
    roi = img[y0:y1, x0:x1].astype(np.float32)
    g = np.zeros_like(roi); cv2.circle(g, (c[0] - x0, c[1] - y0), r, bgr(col), -1, cv2.LINE_AA)
    g = cv2.GaussianBlur(g, (0, 0), r * 0.8)
    img[y0:y1, x0:x1] = np.clip(roi + g * strength, 0, 255).astype(np.uint8)


def dashed(img, p, q, col, th=2, dash=12, gap=9):
    L = math.dist(p, q)
    if L < 1:
        return
    k = 0.0
    while k < L:
        a = k / L; b = min(k + dash, L) / L
        cv2.line(img, (int(p[0] + (q[0] - p[0]) * a), int(p[1] + (q[1] - p[1]) * a)),
                 (int(p[0] + (q[0] - p[0]) * b), int(p[1] + (q[1] - p[1]) * b)), bgr(col), th, cv2.LINE_AA)
        k += dash + gap


def blend(img, ov, a):
    cv2.addWeighted(ov, a, img, 1 - a, 0, img)


def pill(ui, xy, txt, size, fg, bg, anchor='mm', pad=(16, 8), alpha=255, outline=None):
    """A rounded label; xy is its centre ('mm'), right-middle ('rm') or left-middle ('lm')."""
    w = font(size, True).getlength(txt) + 2 * pad[0]; h = size + 2 * pad[1]
    x, y = xy
    x0 = x - w / 2 if anchor == 'mm' else (x - w if anchor == 'rm' else x)
    ui.d.rounded_rectangle((x0, y - h / 2, x0 + w, y + h / 2), h / 2, fill=(*bg[:3], alpha if len(bg) == 3 else bg[3]),
                           outline=outline, width=2 if outline else 0)
    ui.text(txt, (x0 + w / 2, y), size, fg, True, 'mm', alpha)
    return w


# ------------------------------------------------------------------ video side
def zone_poly(W2I, z, zones):
    pts = project(W2I, zone_outline(z, zones))
    if not np.isfinite(pts).all() or np.abs(pts).max() > 20000:
        return None
    return pts.astype(np.int32)


def grade(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * 1.12, 0, 255)
    img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
    img = (img - 128) * 1.07 + 128
    img[..., 0] += 6; img[..., 2] -= 6                      # cool the late-afternoon orange a little
    return np.clip(img, 0, 255).astype(np.uint8)


def draw_video(img, st, t, ev, t0, t1):
    if st:
        # assist zones: cyan, brighter when a player stands in one
        ov = img.copy()
        polys = {z: zone_poly(st['W2I'], z, st['zones']) for z in st['zones_show']}
        for z, p in polys.items():
            if p is not None:
                cv2.fillPoly(ov, [p], bgr(ZONE))
        blend(img, ov, 0.26 if st.get('ball_zone') else 0.12)
        for z, p in polys.items():
            if p is not None:
                on = z in st['inside']
                cv2.polylines(img, [p], True, bgr(ZONE), 5 if on else 2, cv2.LINE_AA)
        # players: a ring on the grass under the feet, in the team colour
        pulse = 0.5 + 0.5 * math.sin(t * 9)
        pl = sorted(st['players'], key=lambda p: p[4][3])
        sh = img.copy()
        for tid, tm, u, d, box in pl:
            x1, y1, x2, y2 = map(int, box); w = max(18, int((x2 - x1) * 0.75))
            if tid not in st.get('filled', ()):
                cv2.ellipse(sh, ((x1 + x2) // 2, y2), (w, max(7, int(w * 0.32))), 0, 0, 360, bgr(TEAM[tm]), -1, cv2.LINE_AA)
        blend(img, sh, 0.30)
        for tid, tm, u, d, box in pl:
            x1, y1, x2, y2 = map(int, box)
            cx, w = (x1 + x2) // 2, max(18, int((x2 - x1) * 0.75))
            ax = (w, max(7, int(w * 0.32)))
            if tid in st.get('filled', ()):
                for a0 in range(0, 360, 30):
                    cv2.ellipse(img, (cx, y2), ax, 0, a0, a0 + 18, bgr(TEAM[tm]), 3, cv2.LINE_AA)
            else:
                cv2.ellipse(img, (cx, y2), ax, 0, 0, 360, bgr(TEAM[tm]), 4, cv2.LINE_AA)
            if tid == st['holder']:
                m = int(8 + 6 * pulse)
                cv2.ellipse(img, (cx, y2), (ax[0] + m, ax[1] + m // 2), 0, 0, 360, bgr(WHITE), 3, cv2.LINE_AA)
            cv2.circle(img, (cx, y1 - 12), 6, bgr(TEAM[tm]), -1, cv2.LINE_AA)
            cv2.circle(img, (cx, y1 - 12), 6, bgr(INK), 2, cv2.LINE_AA)
        b = st['b']
        if b:
            pts = [(int(r['x']), int(r['y'])) for r in st['trail']]
            n = len(pts)
            c = (int(b['x']), int(b['y'])); air = b['h'] > AIR_M
            ov = img.copy()                                         # thin tapering tail, stopping short of the ball
            for k, (p, q) in enumerate(zip(pts, pts[1:])):
                f = (k + 1) / max(n - 1, 1)
                if math.dist(q, c) < 22:
                    if math.dist(p, c) < 22:
                        continue
                    v = np.subtract(q, p); L = max(np.hypot(*v), 1e-6)
                    q = tuple(int(x) for x in np.add(p, v * max(0.0, (math.dist(p, c) - 22) / L)))
                cv2.line(ov, p, q, bgr(BALL), max(1, int(1 + 4 * f)), cv2.LINE_AA)
            blend(img, ov, 0.75)
            if air:
                g = tuple(int(v) for v in to_img(st['W2I'], b['X'], b['Y']))
                dashed(img, g, c, WHITE, 2, 10, 8)
                sh = img.copy(); cv2.ellipse(sh, g, (22, 8), 0, 0, 360, (0, 0, 0), -1, cv2.LINE_AA); blend(img, sh, 0.65)
                cv2.ellipse(img, g, (22, 8), 0, 0, 360, bgr(BALL), 2, cv2.LINE_AA)
            # a light target: four arcs around the ball, open so the ball itself stays visible
            pulse = 0.5 + 0.5 * math.sin(t * 6)
            r = int(19 + 2 * pulse)
            for a0 in (20, 110, 200, 290):
                cv2.ellipse(img, c, (r, r), 0, a0, a0 + 50, (10, 12, 16), 6, cv2.LINE_AA)
                cv2.ellipse(img, c, (r, r), 0, a0, a0 + 50, bgr(BALL), 3, cv2.LINE_AA)
            ov = img.copy(); cv2.circle(ov, c, r + 9, bgr(BALL), 1, cv2.LINE_AA); blend(img, ov, 0.45)
    ui = UI(img)
    # top bar
    ui.card((0, 0, VW, 78), fill=(10, 12, 16, 238), r=0)
    ui.d.rectangle((0, 76, VW, 78), fill=(*BALL, 255))
    pill(ui, (VW - 24, 39), 'אדום תוקף', 26, WHITE, RED, 'rm')
    ui.text('התקפה בדקה 15  ·  אזור ה-Assist של שער B', (VW - 210, 39), 32, WHITE, True, 'rm')
    ui.text(fmt(t), (28, 39), 34, WHITE, True, 'lm')
    ui.text('זמן במשחק', (250, 39), 20, MUTED, False, 'lm')
    pill(ui, (410, 39), EST, 19, EST_C, EST_BG, 'lm', (14, 7), outline=(*EST_C, 200))
    if st and st.get('ball_zone'):
        pill(ui, (28, 122), 'הכדור באזור ה-Assist', 26, INK, ZONE, 'lm', (18, 9))
    if st and st['b']:
        b = st['b']; c = (int(b['x']), int(b['y']))
        lab = 1 - ease((t - T_START - 2.5) / 0.5) if T_START is not None else 1     # name it for the first seconds
        if lab > 0:
            al = int(255 * lab)
            ui.d.line((c[0], c[1] - 30, c[0], c[1] - 52), fill=(*BALL, al), width=2)
            pill(ui, (c[0], c[1] - 68), 'הכדור', 18, INK, BALL, pad=(12, 5), alpha=al)
        if b['h'] > AIR_M:
            pill(ui, (c[0] + 36, c[1]), f'כ-{b["h"]:.1f} מטר באוויר', 20, INK, BALL, 'lm', (12, 5))
        # live HUD, bottom left
        x0, y0 = 28, VH - 290
        ui.card((x0, y0, x0 + 620, y0 + 182), fill=(12, 15, 21, 228))
        ui.d.rounded_rectangle((x0, y0, x0 + 8, y0 + 182), 4, fill=(*BALL, 255))
        ui.text('הכדור עכשיו', (x0 + 596, y0 + 26), 20, BALL, True, 'rm')
        for k, (lab, val, unit, col) in enumerate([('מהירות', f'{b["v"]:.0f}', 'קמ״ש', WHITE),
                                                     ('גובה', f'{b["h"]:.1f}', 'מטר', BALL if b['h'] > AIR_M else WHITE),
                                                     ('מהשער', f'{math.hypot(b["X"], b["Y"]):.0f}', 'מטר', WHITE)]):
            cx = x0 + 510 - k * 200
            ui.text(lab, (cx, y0 + 60), 20, MUTED, False, 'mm')
            ui.text(val, (cx, y0 + 106), 54, col, True, 'mm')
            ui.text(unit, (cx, y0 + 142), 18, MUTED, False, 'mm')
        f = min(b['v'] / 90.0, 1.0)
        ui.d.rounded_rectangle((x0 + 28, y0 + 162, x0 + 596, y0 + 167), 2, fill=(54, 60, 70, 255))
        ui.d.rounded_rectangle((x0 + 596 - int(568 * f), y0 + 162, x0 + 596, y0 + 167), 2, fill=(*BALL, 255))
        ui.text('ערכים משוערים', (x0 + 28, y0 + 26), 17, MUTED, False, 'lm')
    # touch pop-up (slides in from the right, holds, fades)
    cur = [e for e in ev if e['t'] <= t < e['t'] + 2.4]
    if cur:
        e = cur[-1]; age = t - e['t']
        dx = int((1 - ease(age / 0.3)) * 640); alpha = int(255 * min(1.0, (2.4 - age) / 0.4))
        x1, y1 = VW - 28 + dx, 100; x0 = x1 - 800
        accent = TEAM.get(e['team'], WHITE) if e['kind'] == 'touch' else BALL
        ui.card((x0, y1, x1, y1 + 150), fill=(12, 15, 21, int(230 * alpha / 255)))
        ui.d.rounded_rectangle((x1 - 14, y1, x1, y1 + 150), 6, fill=(*accent, alpha))
        ui.d.ellipse((x1 - 96, y1 + 22, x1 - 36, y1 + 82), fill=(*accent, alpha))
        ui.text(str(e['n']), (x1 - 66, y1 + 52), 32, INK, True, 'mm', alpha)
        who = {'red': 'אדום', 'green': 'ירוק'}.get(e['team'])
        ui.text(e['name'] + (f'  ·  {who}' if who else ''), (x1 - 114, y1 + 52), 42, WHITE, True, 'rm', alpha)
        if e['kind'] == 'goalline':
            sub = 'בגובה המשקוף, כ-2.4 מטר, בין הקורות'
        elif e['top'] > AIR_M and e['name'] != 'נגיעה באוויר':
            sub = f'{e["v"]:.0f} קמ״ש  ·  עד {e["top"]:.1f} מטר באוויר  ·  {e["dist"]:.0f} מטר מהשער'
        else:
            sub = f'{e["v"]:.0f} קמ״ש  ·  {e["dist"]:.0f} מטר מהשער'
        ui.text(sub, (x1 - 40, y1 + 112), 26, (200, 204, 210), False, 'rm', alpha)
    # timeline at the bottom
    y = VH - 52; xa, xb = 60, VW - 60
    ui.card((0, VH - 92, VW, VH), fill=(10, 12, 16, 230), r=0)
    X = lambda tt: int(xa + (xb - xa) * (tt - t0) / (t1 - t0))     # time runs left to right, like the video
    ui.d.rounded_rectangle((xa, y - 4, xb, y + 4), 4, fill=(54, 60, 70, 255))
    ui.d.rounded_rectangle((xa, y - 4, X(min(t, t1)), y + 4), 4, fill=(*BALL, 255))
    for e in ev:
        col = TEAM.get(e['team'], WHITE) if e['kind'] == 'touch' else BALL
        on = e['t'] <= t; r = 15 if on else 11
        ui.d.ellipse((X(e['t']) - r, y - r, X(e['t']) + r, y + r), fill=(*col, 255) if on else (34, 38, 46, 255),
                     outline=(*col, 255), width=3)
        ui.text(str(e['n']), (X(e['t']), y), 16 if on else 14, INK if on else col, True, 'mm')
    ui.d.ellipse((X(min(t, t1)) - 8, y - 22, X(min(t, t1)) + 8, y - 6), fill=(*WHITE, 255))
    ui.text('ציר הנגיעות', (xb, VH - 80), 18, MUTED, False, 'rm')
    return ui.done()


# ------------------------------------------------------------------ the pitch from above: goal at the top
U0, U1, D0, D1 = -36.0, 36.0, -3.0, 44.0
BOX, SIX, GOAL = (20.16, 16.5), (9.16, 5.5), 3.66


class Pitch:
    """Half a pitch seen from above, the goal at the top, the attack going up.  s px per metre."""

    def __init__(self, ox, oy, s):
        self.ox, self.oy, self.s = ox, oy, s
        self.pw, self.ph = int((U1 - U0) * s), int((D1 - D0) * s)

    def px(self, u, d):
        return int(round(self.ox + (U1 - u) * self.s)), int(round(self.oy + (d - D0) * self.s))

    def grid(self, step=4):
        ys, xs = np.mgrid[self.oy:self.oy + self.ph:step, self.ox:self.ox + self.pw:step]
        return U1 - (xs - self.ox) / self.s, D0 + (ys - self.oy) / self.s

    def grass(self, img):
        cv2.rectangle(img, (self.ox, self.oy), (self.ox + self.pw, self.oy + self.ph), bgr(PITCH_B), -1)
        for k in range(int(D0), int(D1), 6):
            if (k // 6) % 2 == 0:
                a, b = self.px(U1, k), self.px(U0, min(k + 6, D1))
                cv2.rectangle(img, a, b, bgr(PITCH_A), -1)
        # the penalty box a touch lighter: it is where the move ends
        a, b = self.px(BOX[0], 0), self.px(-BOX[0], BOX[1])
        ov = img.copy(); cv2.rectangle(ov, a, b, (255, 255, 255), -1); blend(img, ov, 0.04)

    def lines(self, img, th=2):
        def ln(a, b, t=th):
            cv2.line(img, self.px(*a), self.px(*b), bgr(LINE), t, cv2.LINE_AA)
        ln((-34, 0), (34, 0)); ln((-34, 0), (-34, D1)); ln((34, 0), (34, D1))
        for hw, dep in (BOX, SIX):
            ln((-hw, 0), (-hw, dep)); ln((-hw, dep), (hw, dep)); ln((hw, dep), (hw, 0))
        cv2.circle(img, self.px(0, 11), max(2, th + 1), bgr(LINE), -1, cv2.LINE_AA)
        arc = [(9.15 * np.sin(a), 11 + 9.15 * np.cos(a)) for a in np.linspace(-0.93, 0.93, 40)]
        for a, b in zip(arc, arc[1:]):
            ln(a, b)
        g = [self.px(-GOAL, 0), self.px(-GOAL, -2.0), self.px(GOAL, -2.0), self.px(GOAL, 0)]
        ov = img.copy(); cv2.fillPoly(ov, [np.array(g)], (255, 255, 255)); blend(img, ov, 0.18)
        cv2.polylines(img, [np.array(g)], False, bgr(WHITE), th + 2, cv2.LINE_AA)

    def zones(self, img, zones, active=(), fill=True):
        if fill:
            ov = img.copy()
            for name, (u0, u1, d0, d1) in zones.items():
                cv2.rectangle(ov, self.px(u1, d0), self.px(u0, d1), bgr(ZONE), -1)
            blend(img, ov, 0.13)
            ov = img.copy()
            for name, (u0, u1, d0, d1) in zones.items():
                if name in active:
                    cv2.rectangle(ov, self.px(u1, d0), self.px(u0, d1), bgr(ZONE), -1)
            blend(img, ov, 0.30)

    def zone_edges(self, img, zones, active=()):
        for name, (u0, u1, d0, d1) in zones.items():
            c = [self.px(u1, d0), self.px(u0, d0), self.px(u0, d1), self.px(u1, d1)]
            for p, q in zip(c, c[1:] + c[:1]):
                if name in active:
                    cv2.line(img, p, q, bgr(ZONE), 4, cv2.LINE_AA)
                else:
                    dashed(img, p, q, ZONE, 2, 10, 7)

    def unseen(self, img, m):
        """m: bool mask over the pitch rectangle (ph x pw): ground the camera does not see."""
        roi = img[self.oy:self.oy + self.ph, self.ox:self.ox + self.pw].astype(np.float32)
        hatch = ((np.add.outer(np.arange(self.ph), np.arange(self.pw)) // 7) % 3 == 0)
        roi[m] = roi[m] * 0.32 + np.array(bgr(BG), np.float32) * 0.3
        roi[m & hatch] = roi[m & hatch] * 0.6 + 30
        img[self.oy:self.oy + self.ph, self.ox:self.ox + self.pw] = roi.astype(np.uint8)

    def unseen_mask(self, W2I, step=4):
        u, d = self.grid(step)
        p = np.tensordot(W2I, np.stack([u, d, np.ones_like(u)]), 1)
        ok = p[2] > 1e-6
        ix, iy = p[0] / np.where(ok, p[2], 1), p[1] / np.where(ok, p[2], 1)
        un = ~(ok & (ix >= 0) & (ix < VW) & (iy >= 0) & (iy < VH))
        return np.kron(un, np.ones((step, step), bool))[:self.ph, :self.pw]

    def mask_from_grid(self, G, cell=0.5):
        """A [u, d] grid (cell metres, from U0 / D0) to the picture's [y, x] orientation and size."""
        m = G.T[:, ::-1].astype(np.float32)
        return cv2.resize(m, (self.pw, self.ph), interpolation=cv2.INTER_LINEAR)

    def heat(self, img, pts, col, unseen=None, sigma=2.2, cell=0.5):
        """Density of (u, d) points as a glow of one colour; never-seen ground dark and hatched."""
        nu, nd = int((U1 - U0) / cell), int((D1 - D0) / cell)
        H = np.zeros((nu, nd), np.float32)
        for u, d in pts:
            i, j = int((u - U0) / cell), int((d - D0) / cell)
            if 0 <= i < nu and 0 <= j < nd:
                H[i, j] += 1
        H = cv2.GaussianBlur(H, (0, 0), sigma / cell)
        if H.max() > 0:
            H = (H / H.max()) ** 0.6
        Hp = self.mask_from_grid(H)
        roi = img[self.oy:self.oy + self.ph, self.ox:self.ox + self.pw].astype(np.float32)
        a = (np.clip(Hp, 0, 1) * 0.9)[..., None]
        c = np.array(bgr(col), np.float32)
        hot = np.clip(c + (255 - c) * np.clip(Hp - 0.75, 0, 1)[..., None] * 2.5, 0, 255)   # white-hot centre
        img[self.oy:self.oy + self.ph, self.ox:self.ox + self.pw] = (roi * (1 - a) + hot * a).astype(np.uint8)
        if unseen is not None:
            self.unseen(img, self.mask_from_grid(unseen) > 0.5)


def ball_icon(ui, c, r, alpha=255):
    ui.d.ellipse((c[0] - r, c[1] - r, c[0] + r, c[1] + r), fill=(*BALL, alpha), outline=(*INK, alpha), width=max(2, r // 5))
    ui.d.ellipse((c[0] - r * 0.45, c[1] - r * 0.55, c[0] - r * 0.05, c[1] - r * 0.15), fill=(255, 240, 200, alpha))


class MiniMap:
    """The right-hand panel: the pitch from above, live numbers, the ball's height and a legend."""

    def __init__(self, goal, ball, ev):
        self.goal, self.ball, self.ev = goal, ball, ev
        self.P = Pitch(32, 122, 11.6)
        P = self.P
        self.base = np.zeros((VH, PW, 3), np.uint8); self.base[:] = bgr(BG)
        cv2.rectangle(self.base, (P.ox - 8, P.oy - 8), (P.ox + P.pw + 8, P.oy + P.ph + 8), bgr((24, 30, 40)), -1, cv2.LINE_AA)
        P.grass(self.base)

    def draw(self, st, t):
        P = self.P; img = self.base.copy()
        if st is None:
            return img
        P.zones(img, st['zones_show'], st['inside'])
        un = P.unseen_mask(st['W2I']); P.unseen(img, un)
        P.lines(img); P.zone_edges(img, st['zones_show'], st['inside'])
        # last defender line (deepest green outfield player)
        if st['last_def'] is not None:
            dashed(img, P.px(U1 - 1, st['last_def']), P.px(U0 + 1, st['last_def']), GREEN, 2, 14, 10)
        b = st['b']
        # distance to goal: a faint line from the ball to the middle of the goal
        if b:
            dashed(img, P.px(b['X'], b['Y']), P.px(0, 0), (120, 110, 80), 1, 6, 6)
        # path of the move so far, then the last 1.2 s as a thick comet
        path = [r for r in self.ball.rows if r['t'] <= t]
        ov = img.copy()
        for p, q in zip(path, path[1:]):
            if p['piece'] == q['piece']:
                cv2.line(ov, P.px(p['X'], p['Y']), P.px(q['X'], q['Y']), bgr(BALL), 3, cv2.LINE_AA)
        blend(img, ov, 0.55)
        tr = st['trail']; n = len(tr)
        for k, (p, q) in enumerate(zip(tr, tr[1:])):
            f = (k + 1) / max(n - 1, 1)
            ov = img.copy(); cv2.line(ov, P.px(p['X'], p['Y']), P.px(q['X'], q['Y']), bgr(BALL), int(3 + 7 * f), cv2.LINE_AA)
            blend(img, ov, 0.3 + 0.7 * f)
        pulse = 0.5 + 0.5 * math.sin(t * 9)
        for tid, tm, u, d, _ in sorted(st['players'], key=lambda p: p[1] == 'red'):
            if not (U0 <= u <= U1 and D0 <= d <= D1):
                continue
            c = P.px(u, d)
            cv2.circle(img, (c[0] + 2, c[1] + 3), 14, (6, 8, 10), -1, cv2.LINE_AA)
            cv2.circle(img, c, 14, bgr(TEAM[tm]), -1, cv2.LINE_AA); cv2.circle(img, c, 14, bgr(WHITE), 2, cv2.LINE_AA)
            if tid == st['holder']:
                cv2.circle(img, c, int(21 + 5 * pulse), bgr(WHITE), 3, cv2.LINE_AA)
        if b:
            g = P.px(b['X'], b['Y']); c = g
            if b['h'] > AIR_M:
                sh = img.copy(); cv2.ellipse(sh, g, (14, 6), 0, 0, 360, (0, 0, 0), -1, cv2.LINE_AA); blend(img, sh, 0.7)
                c = (g[0], max(g[1] - int(min(b['h'], 8) * 7) - 6, P.oy + 14))
                dashed(img, g, c, BALL, 2, 5, 4)
            glow(img, c, 16, BALL, 1.0)
        ui = UI(img)
        for e in self.ev:                                      # numbered touches on the map
            if e['t'] <= t:
                x, y = P.px(e['X'], e['Y'])
                col = TEAM.get(e['team'], WHITE) if e['kind'] == 'touch' else BALL
                last = e is [x_ for x_ in self.ev if x_['t'] <= t][-1]
                r = 15 if last else 12
                ui.d.ellipse((x - r, y - r, x + r, y + r), fill=(*col, 240), outline=(*INK, 255), width=2)
                ui.text(str(e['n']), (x, y), 16 if last else 14, INK, True, 'mm')
        if b:
            ball_icon(ui, c, 13)
            if b['h'] > AIR_M:
                pill(ui, (c[0] + 22, c[1]), f'כ-{b["h"]:.1f} מטר', 17, INK, BALL, 'lm', (10, 5))
        if st['last_def'] is not None:
            a = P.px(U1 - 1, st['last_def'])
            pill(ui, (a[0] + 4, a[1]), 'קו ההגנה', 15, INK, GREEN, 'lm', (9, 4))
        ui.text('שער B', P.px(0, -2.6), 15, WHITE, True, 'mm')
        # header
        ui.text('מבט מלמעלה', (PW - 32, 44), 40, WHITE, True, 'rm')
        ui.text('השער למעלה, ההתקפה עולה אליו  ·  מקווקו: לא נראה במצלמה', (PW - 32, 90), 20, MUTED, False, 'rm')
        pill(ui, (32, 60), 'מיקומים משוערים', 18, EST_C, EST_BG, 'lm', (12, 6), outline=(*EST_C, 200))
        self.bottom(ui, st, t)
        return ui.done()

    def bottom(self, ui, st, t):
        P = self.P; x1, x2 = P.ox - 8, P.ox + P.pw + 8
        s = st['so_far']; b = st['b']
        c = dac.tactics.counts({**st, 'ball': (b['X'], b['Y']) if b else None})
        y0, y1 = P.oy + P.ph + 22, P.oy + P.ph + 126
        tw = (x2 - x1 - 3 * 12) / 4
        tiles = [('נגיעות', f'{s["touches"]}', WHITE), ('מהירות שיא, קמ״ש', f'{s["vmax"]:.0f}', WHITE),
                 ('גובה שיא, מטר', f'{s["hmax"]:.1f}', BALL), ('ברחבה', None, WHITE)]
        for k, (lab, val, col) in enumerate(tiles):
            r = x2 - k * (tw + 12); l = r - tw; cx = (l + r) / 2
            ui.card((l, y0, r, y1), fill=CARD2, r=14)
            ui.text(lab, (cx, y0 + 24), 17, MUTED, False, 'mm')
            if val is None:
                ui.text(str(c['red_in_box']), (cx + 34, y0 + 66), 40, RED, True, 'mm')
                ui.text('מול', (cx, y0 + 68), 17, MUTED, False, 'mm')
                ui.text(str(c['green_in_box']), (cx - 34, y0 + 66), 40, GREEN, True, 'mm')
            else:
                ui.text(val, (cx, y0 + 66), 40, col, True, 'mm')
        # ball height over the whole move
        gy0, gy1c = y1 + 14, VH - 66
        ui.card((x1, gy0, x2, gy1c), fill=CARD2, r=14)
        ui.text('גובה הכדור לאורך המהלך, במטרים', (x2 - 18, gy0 + 24), 18, WHITE, True, 'rm')
        ui.text('משוער מהפיזיקה', (x1 + 18, gy0 + 24), 15, MUTED, False, 'lm')
        rows = self.ball.rows; t0, t1 = rows[0]['t'], rows[-1]['t']
        gx0, gx1, ga, gb = x1 + 44, x2 - 18, gy0 + 48, gy1c - 14
        gx = lambda tt: gx0 + (tt - t0) / (t1 - t0) * (gx1 - gx0)
        gy = lambda hh: gb - min(hh, 8) / 8 * (gb - ga)
        for v in (0, 4, 8):
            ui.d.line((gx0, gy(v), gx1, gy(v)), fill=(52, 58, 68, 255), width=1)
            ui.text(str(v), (gx0 - 10, gy(v)), 14, MUTED, False, 'rm')
        for k in range(int(gx0), int(gx1), 14):
            ui.d.line((k, gy(BAR), k + 7, gy(BAR)), fill=(*WHITE, 170), width=2)
        ui.text('משקוף', (gx1, gy(BAR) - 11), 14, WHITE, False, 'rm')
        pts = [(gx(r['t']), gy(r['h'])) for r in rows]
        ui.d.line(pts, fill=(70, 76, 86, 255), width=2)
        done = [p for p, r in zip(pts, rows) if r['t'] <= t]
        if len(done) > 1:
            ui.d.polygon(done + [(done[-1][0], gb), (done[0][0], gb)], fill=(*BALL, 60))
            ui.d.line(done, fill=(*BALL, 255), width=4)
            ui.d.ellipse((done[-1][0] - 6, done[-1][1] - 6, done[-1][0] + 6, done[-1][1] + 6), fill=(*BALL, 255),
                         outline=(*INK, 255), width=2)
        for e in self.ev:
            col = TEAM.get(e['team'], WHITE) if e['kind'] == 'touch' else BALL
            ui.d.ellipse((gx(e['t']) - 4, gb - 4, gx(e['t']) + 4, gb + 4), fill=(*col, 255))
        # legend, one row
        items = [('dot', RED, 'אדום'), ('dot', GREEN, 'ירוק'), ('dot', GREY, 'שוער/שופט'), ('ball', BALL, 'הכדור'),
                 ('ring', WHITE, 'על הכדור'), ('num', WHITE, 'נגיעה'), ('zone', ZONE, 'אזור Assist'), ('dash', GREEN, 'קו ההגנה')]
        x = x2 - 4; y = VH - 34
        for kind, col, lab in items:
            cx = x - 10
            if kind == 'dot':
                ui.d.ellipse((cx - 9, y - 9, cx + 9, y + 9), fill=(*col, 255), outline=(*WHITE, 255), width=2)
            elif kind == 'ball':
                ball_icon(ui, (cx, y), 9)
            elif kind == 'ring':
                ui.d.ellipse((cx - 10, y - 10, cx + 10, y + 10), outline=(*col, 255), width=3)
            elif kind == 'num':
                ui.d.ellipse((cx - 10, y - 10, cx + 10, y + 10), fill=(*col, 255)); ui.text('1', (cx, y), 13, INK, True, 'mm')
            elif kind == 'zone':
                ui.d.rectangle((cx - 11, y - 8, cx + 11, y + 8), fill=(*col, 80), outline=(*col, 255), width=2)
            else:
                ui.d.line((cx - 11, y, cx - 3, y), fill=(*col, 255), width=3); ui.d.line((cx + 3, y, cx + 11, y), fill=(*col, 255), width=3)
            ui.text(lab, (cx - 18, y), 16, (210, 214, 220), False, 'rm')
            x = cx - 18 - font(16).getlength(lab) - 22


# ------------------------------------------------------------------ opening and closing cards
def dim(img, k=0.35, blur=9):
    return cv2.GaussianBlur((img * k).astype(np.uint8), (0, 0), blur)


def intro(img, f):
    img = dim(img, 0.4 + 0.6 * ease(max(0, f - 0.75) / 0.25), 9 * (1 - ease(max(0, f - 0.75) / 0.25)) + 0.1)
    ui = UI(img); a = int(255 * min(1, f / 0.15) * min(1, (1 - f) / 0.2)); W = img.shape[1]
    pill(ui, (W // 2, 320), 'אדום תוקף', 28, WHITE, RED, alpha=a)
    ui.text('התקפה בדקה 15', (W // 2, 430), 96, WHITE, True, 'mm', a)
    ui.text('רגע אחד מהמשחק, כפי שהמערכת רואה אותו', (W // 2, 530), 40, (210, 214, 220), False, 'mm', a)
    for k, (lab, col) in enumerate([('שחקנים וקבוצות', WHITE), ('הכדור', BALL), ('אזורי Assist', ZONE), ('מבט מלמעלה', WHITE)]):
        x = W // 2 + 450 - k * 300
        ui.card((x - 130, 620, x + 130, 672), fill=(30, 36, 46, int(a * 0.9)), r=26, outline=(*col, a), width=2)
        ui.text(lab, (x, 646), 24, col, True, 'mm', a)
    ui.text('כל המיקומים, הגבהים והמהירויות הם ' + EST, (W // 2, 740), 26, EST_C, False, 'mm', a)
    return ui.done()


def outro(img, f, ev, ball):
    img = dim(img, 0.3, 10)
    ui = UI(img); a = int(255 * min(1, f / 0.12)); W = img.shape[1]
    ui.text('המהלך במספרים', (W // 2, 210), 80, WHITE, True, 'mm', a)
    rows = ball.rows
    touches = sum(e['kind'] == 'touch' for e in ev)
    vmax = max(r['v'] for r in rows if r['piece'] != rows[0]['piece'])
    hmax = max(r['h'] for r in rows)
    dist = sum(math.dist((p['X'], p['Y']), (q['X'], q['Y'])) for p, q in zip(rows, rows[1:]) if p['piece'] == q['piece'])
    gl = [e for e in ev if e['kind'] == 'goalline']
    tiles = [(f'{touches}', 'נגיעות בכדור'), (f'{vmax:.0f}', 'קמ״ש, הבעיטה החזקה'), (f'{hmax:.1f}', 'מטר, הגובה המרבי'),
             (f'{dist:.0f}', 'מטר שהכדור עבר')]
    for k, (val, lab) in enumerate(tiles):
        g = ease((f - 0.08 * k) / 0.25)
        x = W // 2 + 3 * 300 // 2 - k * 300 + 0; y = 420 + int((1 - g) * 40)
        ui.card((x - 135, y - 110, x + 135, y + 110), fill=(24, 29, 38, int(235 * g)), r=22)
        ui.d.rounded_rectangle((x - 135, y - 110, x + 135, y - 102), 4, fill=(*BALL, int(255 * g)))
        ui.text(val, (x, y - 20), 88, BALL if k else WHITE, True, 'mm', int(255 * g))
        ui.text(lab, (x, y + 70), 24, WHITE, False, 'mm', int(255 * g))
    if gl:
        g = ease((f - 0.35) / 0.25)
        ui.card((W // 2 - 620, 600, W // 2 + 620, 690), fill=(*BALL, int(235 * g)), r=45)
        ui.text('והסיום: הכדור חוצה את קו השער בגובה המשקוף, כ-2.4 מטר', (W // 2, 645), 34, INK, True,
                'mm', int(255 * g))
    g = ease((f - 0.5) / 0.25)
    ui.text('כל המספרים הם ' + EST, (W // 2, 770), 28, EST_C, False, 'mm', int(255 * g))
    ui.text('הכדור: תיוג ידני ופיזיקה  ·  השחקנים: זיהוי אוטומטי  ·  HBS-anlsys', (W // 2, 825), 24, (190, 194, 200), False,
            'mm', int(255 * g))
    return ui.done()


# ------------------------------------------------------------------ analyst pages: heatmaps and the numbers
HEAT_S, ANALYST_S = 6.0, 7.0


def analyse(tr, ball, ev, t0, t1):
    """Everything the analyst pages show, from the 10-per-second analysed frames of the clip."""
    fr = [f for f in tr.fr if t0 - 0.01 <= f['t'] <= t1 + 0.01]
    A = dict(red=[], green=[], ball=[], series=[], seen=None)
    cell = 0.5; nu, nd = int((U1 - U0) / cell), int((D1 - D0) / cell)
    uu, dd = np.meshgrid(U0 + cell * (np.arange(nu) + .5), D0 + cell * (np.arange(nd) + .5), indexing='ij')
    seen = np.zeros((nu, nd), bool)
    poss = dict(red=0, green=0, none=0)
    for f in fr:
        W2I = np.linalg.inv(np.linalg.inv(f['W2I']))
        p = np.tensordot(W2I, np.stack([uu, dd, np.ones_like(uu)]), 1)
        ok = p[2] > 1e-6
        ix, iy = p[0] / np.where(ok, p[2], 1), p[1] / np.where(ok, p[2], 1)
        seen |= ok & (ix >= 0) & (ix < VW) & (iy >= 0) & (iy < VH)
        pl = [x for x in f['players'] if x[1] != 'other']
        for _, tm, u, d, _ in pl:
            A[tm].append((u, d))
        b = ball.at(f['t'])
        if b:
            A['ball'].append((b['X'], b['Y']))
        greens = [(u, d) for _, tm, u, d, _ in pl if tm == 'green']
        reds = [(u, d) for _, tm, u, d, _ in pl if tm == 'red']
        in_box = lambda ps: sum(abs(u) <= BOX[0] and 0 <= d <= BOX[1] for u, d in ps)
        holder = None; press = None
        if b and b['h'] < 1.2:
            near = sorted((math.hypot(u - b['X'], d - b['Y']), tm) for _, tm, u, d, _ in pl)
            if near and near[0][0] <= ae.POSSESS_M:
                holder = near[0][1]
            if greens:
                press = min(math.hypot(u - b['X'], d - b['Y']) for u, d in greens)
        poss[holder or 'none'] += 1
        A['series'].append(dict(t=f['t'], red_box=in_box(reds), green_box=in_box(greens),
                                line=min((d for _, d in greens), default=None), ball_d=b['Y'] if b else None,
                                press=press, holder=holder,
                                g_width=(max(u for u, _ in greens) - min(u for u, _ in greens)) if len(greens) > 2 else None,
                                g_depth=(max(d for _, d in greens) - min(d for _, d in greens)) if len(greens) > 2 else None))
    A['unseen'] = ~seen
    n = max(sum(poss.values()), 1)
    A['poss'] = {k: v / n for k, v in poss.items()}
    shot = next((e for e in ev if e['name'] == 'בעיטה'), None)
    A['shot'] = shot
    if shot:
        s = min(A['series'], key=lambda r: abs(r['t'] - shot['t']))
        A['at_shot'] = s
    rows = ball.rows
    air = sum(r['h'] > AIR_M for r in rows) / len(rows)
    A['air'] = air
    zones = make_zones_B()
    A['ball_in_zone'] = sum(bool(zone_of(r['X'], r['Y'], zones)) for r in rows) / len(rows)
    A['ball_in_box'] = sum(abs(r['X']) <= BOX[0] and 0 <= r['Y'] <= BOX[1] for r in rows) / len(rows)
    A['types'] = {}
    for e in ev:
        if e['kind'] == 'touch':
            A['types'][e['name']] = A['types'].get(e['name'], 0) + 1
    gw = [r['g_width'] for r in A['series'] if r['g_width']]; gd = [r['g_depth'] for r in A['series'] if r['g_depth']]
    A['g_width'], A['g_depth'] = (float(np.median(gw)) if gw else None), (float(np.median(gd)) if gd else None)
    lines_ = [r['line'] for r in A['series'] if r['line'] is not None]
    A['line_avg'] = float(np.mean(lines_)) if lines_ else None
    return A


def make_zones_B():
    from assist_zone_events import make_zones
    return make_zones('B')


ROWS = [(-3.0, 5.5, 'צמוד לשער'), (5.5, 16.5, 'ברחבה'), (16.5, 28.0, 'מול הרחבה'), (28.0, 44.0, 'רחוק מהשער')]
COLS = [(20.16, 36.0, 'באגף השמאלי'), (9.16, 20.16, 'בצד שמאל'), (-9.16, 9.16, 'במרכז'),
        (-20.16, -9.16, 'בצד ימין'), (-36.0, -20.16, 'באגף הימני')]       # left to right as the map shows them


def cell_shares(pts):
    """Share of the points in each of the 4 x 5 squares (rows from the goal out, columns left to right)."""
    S = np.zeros((len(ROWS), len(COLS)))
    for u, d in pts:
        for i, (d0, d1, _) in enumerate(ROWS):
            if d0 <= d < d1:
                for j, (u0, u1, _) in enumerate(COLS):
                    if u0 <= u < u1:
                        S[i, j] += 1
    return S / max(S.sum(), 1)


def cell_unseen(unseen, cell=0.5):
    """Share of each square the camera never saw."""
    S = np.zeros((len(ROWS), len(COLS)))
    for i, (d0, d1, _) in enumerate(ROWS):
        for j, (u0, u1, _) in enumerate(COLS):
            a, b = int((u0 - U0) / cell), int((u1 - U0) / cell); c, e = int((d0 - D0) / cell), int((d1 - D0) / cell)
            S[i, j] = unseen[max(a, 0):b, max(c, 0):e].mean()
    return S


def where_most(S):
    i, j = np.unravel_index(np.argmax(S), S.shape)
    return f'{ROWS[i][2]}, {COLS[j][2]}'


def heat_grid(img, ui, P, S, US, col, a, f):
    """Squares shaded by the share of time, the share written in each, the busiest one outlined."""
    mx = max(S.max(), 1e-6)
    ov = img.copy()
    for i, (d0, d1, _) in enumerate(ROWS):
        for j, (u0, u1, _) in enumerate(COLS):
            p, q = P.px(u1, max(d0, D0)), P.px(u0, d1)
            k = S[i, j] / mx * ease((f - 0.15) / 0.4)
            if S[i, j] < 0.005:
                continue
            k = 0.12 + 0.88 * k
            c = np.array(bgr(col), np.float32) * k + np.array(bgr(PITCH_B), np.float32) * (1 - k)
            cv2.rectangle(ov, (p[0] + 2, p[1] + 2), (q[0] - 2, q[1] - 2), tuple(int(v) for v in c), -1)
    blend(img, ov, 0.92)
    return mx


def heat_labels(ui, P, S, US, col, a, f):
    mx = max(S.max(), 1e-6); top = np.unravel_index(np.argmax(S), S.shape)
    for i, (d0, d1, _) in enumerate(ROWS):
        for j, (u0, u1, _) in enumerate(COLS):
            p, q = P.px(u1, max(d0, D0)), P.px(u0, d1); cx, cy = (p[0] + q[0]) // 2, (p[1] + q[1]) // 2
            if US[i, j] > 0.6 and S[i, j] < 0.01:
                ui.text('לא נראה', (cx, cy), 17, (140, 148, 160), False, 'mm', a)
                continue
            v = 100 * S[i, j]
            if v >= 1:
                strong = S[i, j] / mx > 0.45
                ui.text(f'{v:.0f}%', (cx, cy), 30 if strong else 22, INK if strong else WHITE, True, 'mm',
                        int(a * min(1, ease((f - 0.25) / 0.3))))
            if (i, j) == top:
                ui.d.rounded_rectangle((p[0] + 2, p[1] + 2, q[0] - 2, q[1] - 2), 8, outline=(*WHITE, a), width=4)


def page_heat(bg, A, f):
    img = dim(bg, 0.18, 14)
    W = img.shape[1]
    s = 11.4; pw = int((U1 - U0) * s); gap = 34
    xs = [(W - 3 * pw - 2 * gap) // 2 + k * (pw + gap) for k in range(3)][::-1]       # right to left: red, green, ball
    pitches = [Pitch(x, 200, s) for x in xs]
    US = cell_unseen(A['unseen'])
    data = [(A['red'], RED, 'אדום', 'איפה השחקנים האדומים בילו את הזמן'),
            (A['green'], GREEN, 'ירוק', 'איפה השחקנים הירוקים בילו את הזמן'),
            (A['ball'], BALL, 'הכדור', 'איפה הכדור היה')]
    shares = [cell_shares(p) for p, *_ in data]
    g = ease(f / 0.2)
    for k, (P, S, (pts, col, name, sub)) in enumerate(zip(pitches, shares, data)):
        cv2.rectangle(img, (P.ox - 8, P.oy - 8), (P.ox + P.pw + 8, P.oy + P.ph + 8), bgr((24, 30, 40)), -1)
        P.grass(img)
        heat_grid(img, None, P, S, US, col, 255, f - 0.08 * k)
        un = P.mask_from_grid(A['unseen']) > 0.5
        P.unseen(img, un)
        P.lines(img)
        for d0, _, _ in ROWS[1:]:                                  # the grid itself, faint
            cv2.line(img, P.px(U1, d0), P.px(U0, d0), (90, 104, 100), 1, cv2.LINE_AA)
        for u0, _, _ in COLS[:-1]:
            cv2.line(img, P.px(u0, D0), P.px(u0, D1), (90, 104, 100), 1, cv2.LINE_AA)
    ui = UI(img); a = int(255 * g)
    ui.text('איפה המהלך התרחש', (W - 60, 72), 60, WHITE, True, 'rm', a)
    ui.text('המגרש מחולק ל-20 משבצות. בכל משבצת: אחוז מהזמן שם. צבע חזק יותר = יותר זמן. השער למעלה',
            (W - 60, 140), 27, (200, 206, 214), False, 'rm', a)
    pill(ui, (60, 105), EST, 22, EST_C, EST_BG, 'lm', (16, 8), alpha=a, outline=(*EST_C, a))
    for k, (P, S, (pts, col, name, sub)) in enumerate(zip(pitches, shares, data)):
        ak = int(255 * ease((f - 0.08 * k) / 0.25))
        heat_labels(ui, P, S, US, col, ak, f - 0.08 * k)
        y0 = P.oy + P.ph + 24
        ui.card((P.ox - 8, y0, P.ox + P.pw + 8, y0 + 150), fill=(22, 27, 36, int(235 * g)), r=16)
        ui.d.rounded_rectangle((P.ox + P.pw - 2, y0, P.ox + P.pw + 8, y0 + 150), 4, fill=(*col, a))
        ui.text(name, (P.ox + P.pw - 22, y0 + 36), 36, col, True, 'rm', a)
        ui.text(sub, (P.ox + P.pw - 22, y0 + 80), 22, (190, 194, 200), False, 'rm', a)
        ui.text('רוב הזמן: ' + where_most(S), (P.ox + P.pw - 22, y0 + 122), 26, WHITE, True, 'rm', ak)
    ui.text('המשבצת עם המסגרת הלבנה היא המקום שבו היו הכי הרבה זמן. משבצות "לא נראה" ושטח מקווקו: המצלמה לא ראתה אותם',
            (W - 60, VH - 34), 21, MUTED, False, 'rm', a)
    return ui.done()


QA_S = 11.0


def qa_items(A, ev, ball):
    """The questions the video answers, each with an answer in words, from the numbers."""
    zones = make_zones_B(); rows = ball.rows
    seq = []
    for r in rows:
        z = zone_of(r['X'], r['Y'], zones)
        if z and (not seq or seq[-1] != z):
            seq.append(z)
    side = {'B-near': 'השמאלי', 'B-far': 'הימני'}            # as the map shows them, the goal at the top
    sh = A.get('at_shot') or {}; rb, gb = sh.get('red_box', 0), sh.get('green_box', 0)
    press = sh.get('press') or 99
    ln = [r['line'] for r in A['series'] if r['line'] is not None]
    gl = next((e for e in ev if e['kind'] == 'goalline'), None)
    redS, greenS, ballS = cell_shares(A['red']), cell_shares(A['green']), cell_shares(A['ball'])
    if len(seq) >= 2:
        zone_txt = f'כן. הכדור נכנס לאזור ה-Assist {side.get(seq[0], "")}, עבר לאזור {side.get(seq[1], "")}, ומשם הגיע לבעיטה'
    elif seq:
        zone_txt = f'כן. הכדור נכנס לאזור ה-Assist {side.get(seq[0], "")} לפני הבעיטה'
    else:
        zone_txt = 'לא. הכדור לא נכנס לאזורי ה-Assist'
    qa = [('מי תקף ואיך המהלך נבנה?',
           'האדומים. המהלך נבנה מהאגף ועלה לכיוון הרחבה דרך כמה מסירות ונגיעות קצרות'),
          ('איך הכדור התקדם?',
           'הרבה באוויר: כמעט חצי מהזמן הכדור היה מעל הדשא, עם הרמות ונגיעות באוויר' if A['air'] > 0.35
           else 'בעיקר על הדשא, במסירות קצרות'),
          ('האם ההתקפה הגיעה לאזורים המסוכנים?', zone_txt),
          ('מי שלט ברחבה ברגע הבעיטה?',
           'ההגנה הירוקה, עם יתרון מספרי ברור על התוקפים' if gb > rb + 1 else
           ('היה שוויון מספרי ברחבה' if abs(gb - rb) <= 1 else 'התוקפים האדומים')),
          ('האם היה לחץ על הבועט?',
           'כן. מגן ירוק היה צמוד לכדור כשנבעט' if press < 1.5 else
           ('לחץ חלקי: מגן היה קרוב אבל לא צמוד' if press < 4 else 'לא. הבועט היה חופשי')),
          ('איך ההגנה הגיבה?',
           f'נסוגה לאורך כל המהלך עד קרוב לקו השער, והתרכזה {where_most(greenS)}' if ln and ln[0] - ln[-1] > 8
           else f'החזיקה את הקו והתרכזה {where_most(greenS)}'),
          ('איך המהלך נגמר?',
           'בעיטה גבוהה שהגיעה לקו השער בגובה המשקוף. מהמצלמה אי אפשר לקבוע בוודאות אם נכנסה' if gl
           else 'הכדור לא הגיע לקו השער'),
          ('מה אפשר ללמוד מזה?',
           'ההגנה הצליחה להציף את הרחבה, אבל השאירה את אזור ה-Assist פתוח למסירה. לתוקפים חסרו שחקנים ברחבה'
           if gb > rb + 1 and seq else 'שווה לבדוק את המהלך מול מהלכים דומים באותו משחק')]
    return qa


def page_qa(bg, A, ev, ball, f):
    """The questions the video answers, answered in words."""
    img = dim(bg, 0.14, 16); W = img.shape[1]
    g = ease(f / 0.15); a = int(255 * g)
    qa = qa_items(A, ev, ball)
    ui = UI(img)
    ui.text('מה הסרטון מראה לנו', (W - 80, 80), 64, WHITE, True, 'rm', a)
    ui.text('השאלות שאנליסט שואל, והתשובות שעולות מהנתונים', (W - 80, 146), 28, (200, 206, 214), False, 'rm', a)
    pill(ui, (80, 112), EST, 22, EST_C, EST_BG, 'lm', (16, 8), alpha=a, outline=(*EST_C, a))
    cw, chh, gx, gy = (W - 160 - 30) // 2, 178, 30, 22
    accents = [RED, BALL, ZONE, GREEN, GREEN, GREEN, BALL, GOLD]
    for n, ((q, ans), col) in enumerate(zip(qa, accents)):
        c, r = n // 4, n % 4                          # right column first, top to bottom
        x2 = W - 80 - c * (cw + gx); x1 = x2 - cw; y1 = 200 + r * (chh + gy); y2 = y1 + chh
        gk = ease((f - 0.12 - 0.07 * n) / 0.18); ak = int(255 * gk); dx = int((1 - gk) * 60)
        ui.card((x1 + dx, y1, x2 + dx, y2), fill=(22, 27, 36, int(238 * gk)), r=20)
        ui.d.rounded_rectangle((x2 + dx - 10, y1, x2 + dx, y2), 5, fill=(*col, ak))
        ui.d.ellipse((x2 + dx - 82, y1 + 26, x2 + dx - 34, y1 + 74), fill=(*col, ak))
        ui.text(str(n + 1), (x2 + dx - 58, y1 + 50), 26, INK, True, 'mm', ak)
        ui.text(q, (x2 + dx - 100, y1 + 50), 34, col if col != WHITE else WHITE, True, 'rm', ak)
        words = ans.split(' '); lines, cur = [], ''
        for wd in words:                               # wrap the answer to the card
            t = (cur + ' ' + wd).strip()
            if font(28).getlength(t) > cw - 140 and cur:
                lines.append(cur); cur = wd
            else:
                cur = t
        lines.append(cur)
        for k, ln_ in enumerate(lines[:3]):
            ui.text(ln_, (x2 + dx - 100, y1 + 106 + k * 38), 28, WHITE, False, 'rm', ak)
    ui.text('כל התשובות נשענות על ' + EST, (W // 2, VH - 30), 22, EST_C, False, 'mm', a)
    return ui.done()


def chart(ui, box, series, t0, t1, ymax, title, ev=None, a=255, f=1.0, ylab=''):
    """Line chart on a card: series = [(points [(t, v)], colour, label)]."""
    x0, y0, x1, y1 = box
    ui.card(box, fill=(26, 30, 38, int(235 * a / 255)), r=18)
    ui.text(title, (x1 - 24, y0 + 36), 26, WHITE, True, 'rm', a)
    gx0, gx1, gy0, gy1 = x0 + 70, x1 - 30, y0 + 90, y1 - 40
    X = lambda t: gx0 + (gx1 - gx0) * (t - t0) / (t1 - t0)
    Y = lambda v: gy1 - (gy1 - gy0) * min(v, ymax) / ymax
    for k in range(0, int(ymax) + 1, max(1, int(ymax) // 4)):
        ui.d.line((gx0, Y(k), gx1, Y(k)), fill=(60, 66, 76, a), width=1)
        ui.text(str(k), (gx0 - 12, Y(k)), 18, (150, 154, 160), False, 'rm', a)
    if ylab:
        ui.text(ylab, (gx0 - 12, gy0 - 30), 18, (150, 154, 160), False, 'lm', a)
    for e in ev or []:
        ui.d.line((X(e['t']), gy0, X(e['t']), gy1), fill=(90, 96, 106, a), width=1)
        ui.text(str(e['n']), (X(e['t']), gy1 + 18), 16, (170, 174, 180), True, 'mm', a)
    tl = t0 + (t1 - t0) * ease(f)
    for k, (pts, col, lab) in enumerate(series):
        pts = [(X(t), Y(v)) for t, v in pts if v is not None and t <= tl]
        if len(pts) > 1:
            ui.d.line(pts, fill=(*col, a), width=4)
        ui.d.ellipse((x0 + 30 + k * 190, y0 + 28, x0 + 46 + k * 190, y0 + 44), fill=(*col, a))
        ui.text(lab, (x0 + 54 + k * 190, y0 + 36), 20, WHITE, False, 'lm', a)


def page_analyst(bg, A, ev, ball, mm_shot, f, P=None):
    img = dim(bg, 0.18, 14); W = img.shape[1]
    g = ease(f / 0.2); a = int(255 * g)
    xr, cwid = W - 60, 640
    # the moment of the shot: the mini-map pitch cut out of the panel picture
    ch = 0
    if mm_shot is not None:
        crop = mm_shot[P.oy - 8:P.oy + P.ph + 8, P.ox - 8:P.ox + P.pw + 8]
        crop = cv2.resize(crop, (cwid, int(crop.shape[0] * cwid / crop.shape[1])), interpolation=cv2.INTER_AREA)
        ch = crop.shape[0]; y0, x0 = 190, xr - cwid
        gk = ease((f - 0.1) / 0.3)
        img[y0:y0 + ch, x0:x0 + cwid] = (img[y0:y0 + ch, x0:x0 + cwid] * (1 - gk) + crop * gk).astype(np.uint8)
    ui = UI(img)
    ui.text('ניתוח המהלך', (W - 60, 70), 60, WHITE, True, 'rm', a)
    ui.text('מה שאנליסט בודק אחרי ההתקפה', (W - 60, 132), 28, (190, 194, 200), False, 'rm', a)
    sh = A.get('at_shot') or {}
    if mm_shot is not None:
        pill(ui, (xr, 170), f'רגע הבעיטה  ·  {fmt(A["shot"]["t"])}', 22, INK, BALL, 'rm', (14, 7), alpha=a)
    # conclusions
    yc = 190 + ch + 20
    ui.card((xr - cwid, yc, xr, 1020), fill=(22, 27, 36, int(235 * g)), r=18)
    ui.d.rounded_rectangle((xr - 8, yc, xr, 1020), 4, fill=(*GOLD, a))
    ui.text('השורה התחתונה', (xr - 28, yc + 36), 28, GOLD, True, 'rm', a)
    s = A['series']
    ln = [r['line'] for r in s if r['line'] is not None]
    rb, gb = sh.get('red_box', 0), sh.get('green_box', 0)
    notes = [(f'{rb} מול {gb} ברחבה ברגע הבעיטה', 'יתרון מספרי להגנה הירוקה' if gb > rb else 'התוקפים לא בנחיתות מספרית', RED),
             (f'לחץ צמוד: {sh.get("press") or 0:.1f} מטר', 'המרחק של הירוק הקרוב מהכדור, בבעיטה', GREEN),
             (f'{100 * A["air"]:.0f}% מהזמן הכדור באוויר', 'משחק ישיר, הרבה כדורים גבוהים' if A['air'] > 0.35 else 'משחק על הדשא', BALL)]
    if ln:
        notes.append((f'קו ההגנה נסוג {ln[0] - ln[-1]:.0f} מטר', f'{ln[0]:.0f} מטר מהשער בהתחלה, {ln[-1]:.0f} בסוף', GREEN))
    for k, (head, sub, col) in enumerate(notes):
        y = yc + 92 + k * 74; gk = int(255 * ease((f - 0.3 - 0.06 * k) / 0.3))
        if y + 40 > 1020:
            break
        ui.d.ellipse((xr - 40, y - 8, xr - 24, y + 8), fill=(*col, gk))
        ui.text(head, (xr - 52, y), 26, WHITE, True, 'rm', gk)
        ui.text(sub, (xr - 52, y + 32), 20, MUTED, False, 'rm', gk)
    t0, t1 = ball.rows[0]['t'], ball.rows[-1]['t']
    L, R = 60, xr - cwid - 40
    tiles = [(f'{100 * A["poss"]["red"]:.0f}%', 'החזקה של האדומים', RED),
             (f'{100 * A["poss"]["green"]:.0f}%', 'החזקה של הירוקים', GREEN),
             (f'{100 * A["air"]:.0f}%', 'מהזמן הכדור באוויר', BALL),
             (f'{sh.get("press") or 0:.1f} מטר', 'הירוק הקרוב לכדור, בבעיטה', GREEN),
             (f'{rb} מול {gb}', 'אדום מול ירוק ברחבה, בבעיטה', WHITE),
             (f'{A["line_avg"]:.0f} מטר' if A['line_avg'] else '-', 'גובה ממוצע של קו ההגנה', GREEN)]
    tw = (R - L - 5 * 20) // 6
    for k, (val, lab, col) in enumerate(tiles):
        gk = ease((f - 0.05 * k) / 0.25); x2 = R - k * (tw + 20); x1 = x2 - tw
        ui.card((x1, 190, x2, 350), fill=(22, 27, 36, int(235 * gk)), r=18)
        ui.d.rounded_rectangle((x1, 190, x2, 197), 3, fill=(*col, int(255 * gk)))
        ui.text(val, ((x1 + x2) // 2, 262), 48, col, True, 'mm', int(255 * gk))
        ui.text(lab, ((x1 + x2) // 2, 322), 19, (200, 204, 210), False, 'mm', int(255 * gk))
    cw = (R - L - 20) // 2
    chart(ui, (R - cw, 375, R, 680), [([(r['t'], r['red_box']) for r in s], RED, 'אדום'),
                                      ([(r['t'], r['green_box']) for r in s], GREEN, 'ירוק')],
          t0, t1, 8, 'שחקנים ברחבה לאורך המהלך', ev, a, (f - 0.15) / 0.5)
    chart(ui, (L, 375, L + cw, 680), [([(r['t'], r['line']) for r in s], GREEN, 'קו ההגנה'),
                                      ([(r['t'], r['ball_d']) for r in s], BALL, 'הכדור')],
          t0, t1, 40, 'מרחק מקו השער: קו ההגנה מול הכדור', ev, a, (f - 0.2) / 0.5, 'מטר')
    chart(ui, (R - cw, 700, R, 1020), [([(r['t'], r['press']) for r in s], GREEN, 'הירוק הקרוב')],
          t0, t1, 12, 'לחץ על הכדור: המרחק של הירוק הקרוב', ev, a, (f - 0.25) / 0.5, 'מטר')
    box = (L, 700, L + cw, 1020)
    ui.card(box, fill=(22, 27, 36, int(235 * g)), r=18)
    ui.text('סוגי הנגיעות', (box[2] - 24, box[1] + 36), 26, WHITE, True, 'rm', a)
    types = sorted(A['types'].items(), key=lambda kv: -kv[1]); mx = max(v for _, v in types)
    for k, (name, v) in enumerate(types):
        y = box[1] + 90 + k * 40; gk = ease((f - 0.3 - 0.05 * k) / 0.3)
        ui.text(name, (box[2] - 24, y), 22, WHITE, False, 'rm', a)
        w = int((box[2] - box[0] - 300) * v / mx * gk)
        ui.d.rounded_rectangle((box[2] - 200 - w, y - 12, box[2] - 200, y + 12), 8, fill=(*BALL, a))
        ui.text(str(v), (box[2] - 210 - w, y), 22, BALL, True, 'rm', a)
    if A['g_width']:
        ui.text(f'צורת ההגנה הירוקה, חציון: רוחב {A["g_width"]:.0f} מטר, עומק {A["g_depth"]:.0f} מטר  ·  '
                f'הכדור ברחבה {100 * A["ball_in_box"]:.0f}% מהזמן, באזורי Assist {100 * A["ball_in_zone"]:.0f}%',
                (R, 160), 22, (190, 194, 200), False, 'rm', a)
    ui.text('כל הערכים הם ' + EST + ': המיקומים, הגבהים והמהירויות משוחזרים ממנה', (L, VH - 30), 21, EST_C, False, 'lm', a)
    return ui.done()


# ------------------------------------------------------------------ render
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True)
    ap.add_argument('--slow', type=float, default=1.0, help='2 = half speed (the title and summary cards keep their length)')
    ap.add_argument('--height', type=int, default=1080)
    ap.add_argument('--still', type=float, default=None, help='one picture at this video time (s); <0 = intro, >1e4 = summary')
    a = ap.parse_args()

    ball = Ball()
    d = ae.load(DET); d = dict(d, frames=[f for f in d['frames'] if 920 < f['t'] < 945])
    tr = dac.Track(d)
    ev = find_touches(ball, tr)
    for e in ev:
        print(f"  {e['n']:2d} {fmt(e['t'])}  {e['name']:16s} {e['team'] or '-':5s} {e['v']:4.0f} km/h  h={e['h']:.2f}")
    t_start = ball.ts[0]; t_end = ball.ts[-1]
    global PER, T_START
    T_START = t_start
    if os.path.exists(YOLO_DETS):
        if os.path.exists(PLAYERS):
            PER = pickle.load(open(PLAYERS, 'rb'))
        else:
            per, tracks = ptk.build(RAW, pickle.load(open(YOLO_DETS, 'rb')), t_start, FPS, lambda tt: dac.state_at(tr, tt))
            PER = per; pickle.dump(per, open(PLAYERS, 'wb'))
            print('players: tracks', len(tracks), 'per frame', np.mean([len(p) for p in per]))

    class Frames:                                           # the analyst pages use the same players, 10 a second
        fr = []
    for k in range(0, len(PER or []), 3):
        tt = t_start + k / FPS; s0 = dac.state_at(tr, tt)
        if s0:
            Frames.fr.append(dict(t=tt, W2I=s0['W2I'], players=ptk.place(PER[k], s0['W2I'])))
    mm = MiniMap('B', ball, ev)
    size = (int(round((VW + PW) * a.height / VH / 2)) * 2, a.height)

    def compose(img720, t):
        img = cv2.resize(img720, (VW, VH), interpolation=cv2.INTER_CUBIC)
        img = grade(img)
        st = state(tr, ball, ev, t)
        return np.hstack([draw_video(img, st, t, ev, t_start, t_end), mm.draw(st, t)])

    def read(t):
        r = subprocess.run(['ffmpeg', '-loglevel', 'error', '-ss', f'{max(t - t_start, 0):.3f}', '-i', RAW, '-frames:v', '1',
                            '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'], capture_output=True)
        return np.frombuffer(r.stdout, np.uint8).reshape(720, 1280, 3).copy()

    A = analyse(Frames if Frames.fr else tr, ball, ev, t_start, t_end)
    shot = A['shot']
    mm_shot = mm.draw(state(tr, ball, ev, shot['t']), shot['t']) if shot else None
    print('possession', A['poss'], 'air', round(A['air'], 2), 'at shot', A.get('at_shot'))

    if a.still is not None:
        if 2e4 <= a.still < 3e4:
            out = page_heat(compose(read(t_end - 0.05), t_end - 0.05), A, 0.95)
        elif a.still >= 4e4:
            out = page_qa(compose(read(t_end - 0.05), t_end - 0.05), A, ev, ball, 0.98)
        elif a.still >= 3e4:
            out = page_analyst(compose(read(t_end - 0.05), t_end - 0.05), A, ev, ball, mm_shot, 0.95, mm.P)
        elif a.still < 0:
            out = intro(compose(read(t_start), t_start), 0.5)
        elif a.still >= 1e4:
            out = outro(compose(read(t_end - 0.05), t_end - 0.05), 0.9, ev, ball)
        else:
            out = compose(read(a.still), a.still)
        cv2.imwrite(a.out, cv2.resize(out, size, interpolation=cv2.INTER_AREA)); return

    wr = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
                           '-s', f'{size[0]}x{size[1]}', '-r', f'{FPS:.5f}', '-i', '-', '-c:v', 'libx264',
                           '-preset', 'slow', '-crf', '20', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', a.out],
                          stdin=subprocess.PIPE)
    put = lambda img: wr.stdin.write(cv2.resize(img, size, interpolation=cv2.INTER_AREA).tobytes())
    rd = subprocess.Popen(['ffmpeg', '-loglevel', 'error', '-i', RAW, '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'],
                          stdout=subprocess.PIPE)
    frames, k = [], 0
    while True:
        buf = rd.stdout.read(1280 * 720 * 3)
        if len(buf) < 1280 * 720 * 3:
            break
        frames.append(np.frombuffer(buf, np.uint8).reshape(720, 1280, 3).copy())
    rd.wait()
    first = compose(frames[0], t_start)
    n_in = int(INTRO_S * FPS)
    for i in range(n_in):
        put(intro(first.copy(), i / n_in))
    rep = max(1, int(round(a.slow)))
    last = None
    for k, img in enumerate(frames):
        last = compose(img, t_start + k / FPS)
        for _ in range(rep):
            put(last)
    n_out = int(OUTRO_S * FPS)
    for i in range(n_out):
        put(outro(last.copy(), i / n_out, ev, ball))
    for secs, page in ((HEAT_S, lambda f: page_heat(last.copy(), A, f)),
                       (ANALYST_S, lambda f: page_analyst(last.copy(), A, ev, ball, mm_shot, f, mm.P)),
                       (QA_S, lambda f: page_qa(last.copy(), A, ev, ball, f))):
        n = int(secs * FPS)
        for i in range(n):
            put(page(i / n))
    wr.stdin.close(); wr.wait()
    print(a.out, len(frames), 'video frames')


if __name__ == '__main__':
    main()
