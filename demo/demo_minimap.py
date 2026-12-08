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
import argparse, bisect, csv, math, os, subprocess, sys

import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import analyze_events as ae
import draw_assist_clips as dac
from assist_zone_events import draw_zones, zone_of

RAW = os.path.join(ROOT, 'claude_runpod/ball_physics_videos/physics2_attack_high_shot_0h15m25s_raw.mp4')
LABELS = os.path.join(ROOT, 'claude_runpod/ball_physics_videos/physics2_attack_high_shot_0h15m25s_labels.csv')
FIT = os.path.join(ROOT, 'claude_runpod/physics/out/seg2_fit.csv')
DET = os.path.join(ROOT, 'results/full_match/detections_ballA_fixed.pkl.gz')
FPS = 30000 / 1001
VW, VH, PW = 1920, 1080, 900
R_BALL, AIR_M, BAR = 0.11, 0.5, 2.44
INTRO_S, OUTRO_S = 2.0, 4.0
FONT_R = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
FONT_B = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'

# RGB for PIL, BGR for OpenCV: bgr(c)
RED, GREEN, GREY = (232, 72, 72), (80, 200, 100), (190, 190, 190)
GOLD, ORANGE, WHITE, INK = (255, 205, 40), (255, 145, 30), (246, 246, 242), (18, 22, 26)
CARD, CARD2 = (18, 22, 28, 215), (34, 40, 48, 255)
TEAM = {'red': RED, 'green': GREEN, 'other': GREY}
ZONE_ON, ZONE_OFF = (255, 210, 40), (150, 205, 235)
GRASS_A, GRASS_B, LINE = (52, 124, 60), (47, 114, 54), (236, 242, 236)


def bgr(c):
    return tuple(int(v) for v in c[:3][::-1])


_fonts = {}


def font(size, bold=False):
    k = (size, bold)
    if k not in _fonts:
        _fonts[k] = ImageFont.truetype(FONT_B if bold else FONT_R, size, layout_engine=ImageFont.Layout.RAQM)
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
    b = ball.at(t); st['b'] = b
    holder = None
    if b and b['h'] < 1.2:
        near = [(math.hypot(u - b['X'], d - b['Y']), tid) for tid, tm, u, d, _ in st['players'] if tm != 'other']
        if near and min(near)[0] <= ae.POSSESS_M:
            holder = min(near)[1]
    st['holder'] = holder
    st['inside'] = {z for z in (zone_of(u, d, st['zones']) for _, tm, u, d, _ in st['players'] if tm != 'other') if z}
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


# ------------------------------------------------------------------ video side
def glow(img, c, r, col, strength=0.9):
    x0, y0 = max(c[0] - 3 * r, 0), max(c[1] - 3 * r, 0); x1, y1 = min(c[0] + 3 * r, VW), min(c[1] + 3 * r, VH)
    if x1 <= x0 or y1 <= y0:
        return
    roi = img[y0:y1, x0:x1].astype(np.float32)
    g = np.zeros_like(roi); cv2.circle(g, (c[0] - x0, c[1] - y0), r, bgr(col), -1, cv2.LINE_AA)
    g = cv2.GaussianBlur(g, (0, 0), r * 0.8)
    img[y0:y1, x0:x1] = np.clip(roi + g * strength, 0, 255).astype(np.uint8)


def draw_video(img, st, t, ev, t0, t1):
    if st:
        img = draw_zones(img, st['W2I'], st['zones'], {z: [1] for z in st['inside']})
        pulse = 0.5 + 0.5 * math.sin(t * 9)
        for tid, tm, u, d, box in st['players']:
            x1, y1, x2, y2 = map(int, box)
            z = tm != 'other' and zone_of(u, d, st['zones'])
            cv2.rectangle(img, (x1, y1), (x2, y2), bgr(TEAM[tm]), 4 if z else 2, cv2.LINE_AA)
            if tid == st['holder']:
                m = int(6 + 5 * pulse)
                cv2.rectangle(img, (x1 - m, y1 - m), (x2 + m, y2 + m), bgr(GOLD), 4, cv2.LINE_AA)
        b = st['b']
        if b:
            pts = [(int(r['x']), int(r['y'])) for r in st['trail']]
            n = len(pts)
            for k, (p, q) in enumerate(zip(pts, pts[1:])):          # comet tail: thin and dim -> thick and bright
                f = (k + 1) / max(n - 1, 1)
                col = tuple(int(c * (0.35 + 0.65 * f)) for c in bgr(ORANGE if b['h'] > AIR_M else WHITE))
                cv2.line(img, p, q, col, max(1, int(2 + 6 * f)), cv2.LINE_AA)
            c = (int(b['x']), int(b['y'])); air = b['h'] > AIR_M
            if air:
                g = tuple(int(v) for v in to_img(st['W2I'], b['X'], b['Y']))
                for k in range(0, 100, 12):                        # dashed height line
                    p = (int(g[0] + (c[0] - g[0]) * k / 100), int(g[1] + (c[1] - g[1]) * k / 100))
                    q = (int(g[0] + (c[0] - g[0]) * (k + 6) / 100), int(g[1] + (c[1] - g[1]) * (k + 6) / 100))
                    cv2.line(img, p, q, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.ellipse(img, g, (18, 7), 0, 0, 360, (10, 10, 10), -1, cv2.LINE_AA)
            glow(img, c, 22, ORANGE if air else WHITE)
            cv2.circle(img, c, 27, (10, 10, 10), 9, cv2.LINE_AA)
            cv2.circle(img, c, 27, bgr(ORANGE if air else WHITE), 5, cv2.LINE_AA)
    ui = UI(img)
    # top bar
    ui.card((0, 0, VW, 78), fill=(12, 14, 18, 235), r=0)
    ui.card((VW - 190, 16, VW - 24, 62), fill=(*RED, 255), r=23)
    ui.text('אדום תוקף', (VW - 107, 39), 26, WHITE, True, 'mm')
    ui.text('התקפה בדקה 15: אזור ה-Assist של שער B', (VW - 214, 39), 34, WHITE, True, 'rm')
    ui.text(fmt(t), (28, 39), 34, WHITE, True, 'lm')
    ui.text('זמן במשחק', (250, 39), 22, (170, 170, 170), False, 'lm')
    if st and st['b']:
        b = st['b']
        if b['h'] > AIR_M:
            c = (int(b['x']), int(b['y']))
            ui.card((c[0] + 40, c[1] - 26, c[0] + 196, c[1] + 22), fill=(*ORANGE, 235), r=24)
            ui.text(f'{b["h"]:.1f} מטר', (c[0] + 118, c[1] - 2), 28, INK, True, 'mm')
        # live HUD, bottom left
        x0, y0 = 28, VH - 250
        ui.card((x0, y0, x0 + 600, y0 + 140))
        for k, (lab, val, unit, col) in enumerate([('מהירות', f'{b["v"]:.0f}', 'קמ״ש', WHITE),
                                                     ('גובה', f'{b["h"]:.1f}', 'מטר', ORANGE if b['h'] > AIR_M else WHITE),
                                                     ('מהשער', f'{math.hypot(b["X"], b["Y"]):.0f}', 'מטר', GOLD)]):
            cx = x0 + 500 - k * 200
            ui.text(lab, (cx, y0 + 30), 22, (175, 180, 188), False, 'mm')
            ui.text(val, (cx, y0 + 80), 56, col, True, 'mm')
            ui.text(unit, (cx, y0 + 120), 20, (175, 180, 188), False, 'mm')
        # speed bar
        f = min(b['v'] / 90.0, 1.0)
        ui.d.rounded_rectangle((x0 + 20, y0 + 132, x0 + 580, y0 + 136), 2, fill=(70, 74, 82, 255))
        ui.d.rounded_rectangle((x0 + 580 - int(560 * f), y0 + 132, x0 + 580, y0 + 136), 2, fill=(*GOLD, 255))
    # touch pop-up (slides in from the right, holds, fades)
    cur = [e for e in ev if e['t'] <= t < e['t'] + 2.4]
    if cur:
        e = cur[-1]; age = t - e['t']
        dx = int((1 - ease(age / 0.3)) * 640); alpha = int(255 * min(1.0, (2.4 - age) / 0.4))
        x1, y1 = VW - 28 + dx, 100; x0 = x1 - 800
        accent = TEAM.get(e['team'], GOLD) if e['kind'] == 'touch' else ORANGE
        ui.card((x0, y1, x1, y1 + 150), fill=(18, 22, 28, int(225 * alpha / 255)))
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
    ui.card((0, VH - 92, VW, VH), fill=(12, 14, 18, 225), r=0)
    X = lambda tt: int(xa + (xb - xa) * (tt - t0) / (t1 - t0))     # time runs left to right, like the video
    ui.d.rounded_rectangle((xa, y - 4, xb, y + 4), 4, fill=(70, 74, 82, 255))
    ui.d.rounded_rectangle((xa, y - 4, X(min(t, t1)), y + 4), 4, fill=(*GOLD, 255))
    for e in ev:
        col = TEAM.get(e['team'], WHITE) if e['kind'] == 'touch' else ORANGE
        on = e['t'] <= t; r = 15 if on else 11
        ui.d.ellipse((X(e['t']) - r, y - r, X(e['t']) + r, y + r), fill=(*col, 255) if on else (40, 44, 52, 255),
                     outline=(*col, 255), width=3)
        ui.text(str(e['n']), (X(e['t']), y), 16 if on else 14, INK if on else col, True, 'mm')
    ui.d.ellipse((X(min(t, t1)) - 8, y - 22, X(min(t, t1)) + 8, y - 6), fill=(*WHITE, 255))
    ui.text('ציר הנגיעות', (xb, VH - 80), 18, (150, 154, 160), False, 'rm')
    return ui.done()


# ------------------------------------------------------------------ the mini-map panel
U0, U1, D0, D1 = -36.0, 36.0, -3.0, 44.0
BOX, SIX, GOAL = (20.16, 16.5), (9.16, 5.5), 3.66


class MiniMap:
    def __init__(self, goal, ball, ev):
        self.goal, self.ball, self.ev = goal, ball, ev
        self.s = 11.0; self.ox, self.oy = 28, 120
        self.pw, self.ph = int((D1 - D0) * self.s), int((U1 - U0) * self.s)
        self.base = np.full((VH, PW, 3), (28, 24, 20), np.uint8)
        for k in range(int(D0), int(D1), 4):
            a, b = self.px(U0, k), self.px(U1, min(k + 4, D1))
            cv2.rectangle(self.base, (min(a[0], b[0]), a[1]), (max(a[0], b[0]), b[1]),
                          bgr(GRASS_A if (k // 4) % 2 else GRASS_B), -1)

    def px(self, u, d):
        x = self.ox + ((d - D0) if self.goal == 'B' else (D1 - d)) * self.s
        return int(round(x)), int(round(self.oy + (u - U0) * self.s))

    def lines(self, img):
        def ln(a, b, th=3):
            cv2.line(img, self.px(*a), self.px(*b), bgr(LINE), th, cv2.LINE_AA)
        ln((-34, 0), (34, 0)); ln((-34, 0), (-34, D1)); ln((34, 0), (34, D1))
        for hw, dep in (BOX, SIX):
            ln((-hw, 0), (-hw, dep)); ln((-hw, dep), (hw, dep)); ln((hw, dep), (hw, 0))
        cv2.circle(img, self.px(0, 11), 4, bgr(LINE), -1, cv2.LINE_AA)
        arc = [(9.15 * np.sin(a), 11 + 9.15 * np.cos(a)) for a in np.linspace(-0.93, 0.93, 40)]
        for a, b in zip(arc, arc[1:]):
            ln(a, b)
        ln((-GOAL, 0), (-GOAL, -2.0), 5); ln((-GOAL, -2.0), (GOAL, -2.0), 5); ln((GOAL, -2.0), (GOAL, 0), 5)

    def zones(self, img, st):
        ov = img.copy()
        for name, (u0, u1, d0, d1) in st['zones'].items():
            pts = np.array([self.px(u0, d0), self.px(u1, d0), self.px(u1, d1), self.px(u0, d1)])
            cv2.fillPoly(ov, [pts], bgr(ZONE_ON if name in st['inside'] else ZONE_OFF))
        cv2.addWeighted(ov, 0.30, img, 0.70, 0, img)
        for name, (u0, u1, d0, d1) in st['zones'].items():
            on = name in st['inside']
            pts = np.array([self.px(u0, d0), self.px(u1, d0), self.px(u1, d1), self.px(u0, d1)])
            cv2.polylines(img, [pts], True, bgr(ZONE_ON if on else ZONE_OFF), 4 if on else 2, cv2.LINE_AA)

    def shade(self, img, W2I):
        ys, xs = np.mgrid[self.oy:self.oy + self.ph:4, self.ox:self.ox + self.pw:4]
        u = (ys - self.oy) / self.s + U0; k = (xs - self.ox) / self.s
        d = k + D0 if self.goal == 'B' else D1 - k
        p = np.tensordot(W2I, np.stack([u, d, np.ones_like(u)]), 1)
        ok = p[2] > 1e-6
        ix, iy = p[0] / np.where(ok, p[2], 1), p[1] / np.where(ok, p[2], 1)
        unseen = ~(ok & (ix >= 0) & (ix < VW) & (iy >= 0) & (iy < VH))
        m = np.zeros(img.shape[:2], bool)
        m[self.oy:self.oy + self.ph, self.ox:self.ox + self.pw] = np.kron(unseen, np.ones((4, 4), bool))[:self.ph, :self.pw]
        img[m] = (img[m] * 0.38).astype(np.uint8)

    def draw(self, st, t):
        img = self.base.copy()
        if st is None:
            return img
        self.zones(img, st); self.shade(img, st['W2I']); self.lines(img)
        # last defender line (deepest green outfield player)
        if st['last_def'] is not None:
            a, b = self.px(U0 + 2, st['last_def']), self.px(U1 - 2, st['last_def'])
            for k in range(a[1], b[1], 22):
                cv2.line(img, (a[0], k), (a[0], min(k + 12, b[1])), bgr(GREEN), 2, cv2.LINE_AA)
        # path of the move so far: ground points of the ball, orange in the air
        path = [r for r in self.ball.rows if r['t'] <= t]
        for p, q in zip(path, path[1:]):
            air = p['h'] > AIR_M or q['h'] > AIR_M
            cv2.line(img, self.px(p['X'], p['Y']), self.px(q['X'], q['Y']), bgr(ORANGE if air else WHITE), 2, cv2.LINE_AA)
        tr = st['trail']; n = len(tr)
        for k, (p, q) in enumerate(zip(tr, tr[1:])):
            f = (k + 1) / max(n - 1, 1)
            cv2.line(img, self.px(p['X'], p['Y']), self.px(q['X'], q['Y']),
                     bgr(ORANGE if (p['h'] > AIR_M or q['h'] > AIR_M) else WHITE), int(2 + 5 * f), cv2.LINE_AA)
        pulse = 0.5 + 0.5 * math.sin(t * 9)
        for tid, tm, u, d, _ in sorted(st['players'], key=lambda p: p[1] == 'red'):
            if not (U0 <= u <= U1 and D0 <= d <= D1):
                continue
            c = self.px(u, d)
            cv2.circle(img, c, 13, bgr(TEAM[tm]), -1, cv2.LINE_AA); cv2.circle(img, c, 13, bgr(WHITE), 2, cv2.LINE_AA)
            if tid == st['holder']:
                cv2.circle(img, c, int(19 + 5 * pulse), bgr(GOLD), 4, cv2.LINE_AA)
        b = st['b']
        if b:
            c = self.px(b['X'], b['Y'])
            if b['h'] > AIR_M:
                cv2.ellipse(img, c, (13, 7), 0, 0, 360, (8, 8, 8), -1, cv2.LINE_AA)
                top = (c[0], c[1] - int(min(b['h'], 8) * 8) - 4)
                cv2.line(img, c, top, bgr(ORANGE), 3, cv2.LINE_AA); c = top
            cv2.circle(img, c, 16, (8, 8, 8), 8, cv2.LINE_AA)
            cv2.circle(img, c, 16, bgr(ORANGE if b['h'] > AIR_M else WHITE), -1, cv2.LINE_AA)
        ui = UI(img)
        for e in self.ev:                                      # numbered touches on the map
            if e['t'] <= t:
                x, y = self.px(e['X'], e['Y'])
                col = TEAM.get(e['team'], WHITE) if e['kind'] == 'touch' else ORANGE
                ui.d.ellipse((x - 13, y - 13, x + 13, y + 13), fill=(*col, 235), outline=(*INK, 255), width=2)
                ui.text(str(e['n']), (x, y), 15, INK, True, 'mm')
        if st['last_def'] is not None:
            a = self.px(U0 + 2, st['last_def'])
            ui.text('המגן האחרון', (a[0] + 8, a[1] + 14), 17, GREEN, True, 'lm')
        ui.text('מבט מלמעלה', (PW - 28, 46), 42, WHITE, True, 'rm')
        ui.text('כל שחקן שהמצלמה רואה, הכדור ומסלול המהלך', (PW - 28, 92), 22, (190, 194, 200), False, 'rm')
        self.side(ui, st, t)
        return ui.done()

    def side(self, ui, st, t):
        x1 = self.ox + self.pw + 22; x2 = PW - 26; w = x2 - x1
        s = st['so_far']; y = self.oy
        ui.card((x1, y, x2, y + 300), fill=CARD2, r=16)
        ui.text('המהלך במספרים', (x2 - 16, y + 30), 24, GOLD, True, 'rm')
        for k, (lab, val) in enumerate([('נגיעות', f'{s["touches"]}'), ('מהירות שיא', f'{s["vmax"]:.0f} קמ״ש'),
                                         ('גובה שיא', f'{s["hmax"]:.1f} מטר'), ('הכדור עבר', f'{s["dist"]:.0f} מטר')]):
            yy = y + 82 + k * 58
            ui.text(lab, (x2 - 16, yy - 14), 19, (175, 180, 188), False, 'rm')
            ui.text(val, (x2 - 16, yy + 12), 30, WHITE, True, 'rm')
        y += 320
        ui.card((x1, y, x2, y + 196), fill=CARD2, r=16)
        cr, cg = x1 + int(w * 0.36), x1 + int(w * 0.12)
        ui.text('שחקנים', (x2 - 16, y + 30), 24, GOLD, True, 'rm')
        ui.text('אדום', (cr, y + 66), 20, RED, True, 'mm'); ui.text('ירוק', (cg, y + 66), 20, GREEN, True, 'mm')
        b = st['b']
        c = dac.tactics.counts({**st, 'ball': (b['X'], b['Y']) if b else None})
        for k, (lab, key) in enumerate([('נראים', 'visible'), ('ברחבה', 'in_box'), ('באזורי Assist', 'in_zones')]):
            yy = y + 104 + k * 34
            ui.text(lab, (x2 - 16, yy), 21, WHITE, False, 'rm')
            ui.text(str(c[f'red_{key}']), (cr, yy), 26, WHITE, True, 'mm'); ui.text(str(c[f'green_{key}']), (cg, yy), 26, WHITE, True, 'mm')
        y += 216
        leg = [('dot', RED, 'שחקן אדום'), ('dot', GREEN, 'שחקן ירוק'), ('dot', GREY, 'שוער או שופט'),
               ('ring', GOLD, 'מחזיק בכדור'), ('num', WHITE, 'נגיעה בכדור'), ('dash', GREEN, 'קו המגן האחרון'),
               ('zone', ZONE_ON, 'אזור Assist עם שחקן')]
        for k, (kind, col, lab) in enumerate(leg):
            yy = y + 12 + k * 34; cx = x2 - 18
            if kind == 'dot':
                ui.d.ellipse((cx - 10, yy - 10, cx + 10, yy + 10), fill=(*col, 255), outline=(*WHITE, 255), width=2)
            elif kind == 'ring':
                ui.d.ellipse((cx - 12, yy - 12, cx + 12, yy + 12), outline=(*col, 255), width=4)
            elif kind == 'num':
                ui.d.ellipse((cx - 11, yy - 11, cx + 11, yy + 11), fill=(*col, 255)); ui.text('1', (cx, yy), 14, INK, True, 'mm')
            elif kind == 'dash':
                ui.d.line((cx, yy - 12, cx, yy - 3), fill=(*col, 255), width=3); ui.d.line((cx, yy + 3, cx, yy + 12), fill=(*col, 255), width=3)
            else:
                ui.d.rectangle((cx - 12, yy - 10, cx + 12, yy + 10), fill=(*col, 110), outline=(*col, 255), width=2)
            ui.text(lab, (cx - 24, yy), 19, WHITE, False, 'rm')
        # ball height graph under the pitch, with the touches
        rows = self.ball.rows; t0, t1 = rows[0]['t'], rows[-1]['t']
        gy0, gy1 = self.oy + self.ph + 34, VH - 26; gx0, gx1 = self.ox + 20, PW - 28
        gx = lambda tt: int(gx0 + (tt - t0) / (t1 - t0) * (gx1 - gx0))
        gy = lambda hh: int(gy1 - min(hh, 8) / 8 * (gy1 - gy0 - 28))
        ui.d.line((gx0, gy1, gx1, gy1), fill=(110, 110, 110, 255), width=2)
        ui.d.line((gx0, gy(BAR), gx1, gy(BAR)), fill=(160, 160, 160, 160), width=1)
        ui.text('משקוף', (gx1, gy(BAR) - 10), 14, (170, 170, 170), False, 'rm')
        pts = [(gx(r['t']), gy(r['h'])) for r in rows]
        ui.d.line(pts, fill=(120, 124, 130, 255), width=2)
        done = [p for p, r in zip(pts, rows) if r['t'] <= t]
        if len(done) > 1:
            ui.d.polygon(done + [(done[-1][0], gy1), (done[0][0], gy1)], fill=(*ORANGE, 70))
            ui.d.line(done, fill=(*ORANGE, 255), width=4)
        for e in self.ev:
            ui.d.ellipse((gx(e['t']) - 4, gy1 - 4, gx(e['t']) + 4, gy1 + 4), fill=(*WHITE, 255))
        ui.d.line((gx(min(t, t1)), gy0 + 22, gx(min(t, t1)), gy1), fill=(*WHITE, 255), width=2)
        ui.text('גובה הכדור, במטרים', (gx1, gy0 + 4), 18, (190, 194, 200), False, 'rm')
        ui.text('8', (gx0 - 6, gy(8)), 14, (150, 150, 150), False, 'rm'); ui.text('0', (gx0 - 6, gy1), 14, (150, 150, 150), False, 'rm')


# ------------------------------------------------------------------ opening and closing cards
def dim(img, k=0.35, blur=9):
    return cv2.GaussianBlur((img * k).astype(np.uint8), (0, 0), blur)


def intro(img, f):
    img = dim(img, 0.4 + 0.6 * ease(max(0, f - 0.75) / 0.25), 9 * (1 - ease(max(0, f - 0.75) / 0.25)) + 0.1)
    ui = UI(img); a = int(255 * min(1, f / 0.15) * min(1, (1 - f) / 0.2)); W = img.shape[1]
    ui.card((W // 2 - 140, 300, W // 2 + 140, 352), fill=(*RED, a), r=26)
    ui.text('אדום תוקף', (W // 2, 326), 28, WHITE, True, 'mm', a)
    ui.text('התקפה בדקה 15', (W // 2, 430), 96, WHITE, True, 'mm', a)
    ui.text('רגע אחד מהמשחק, כפי שהמערכת רואה אותו', (W // 2, 530), 40, (210, 214, 220), False, 'mm', a)
    for k, lab in enumerate(['שחקנים וקבוצות', 'כדור מתויג ביד', 'גובה מהפיזיקה', 'מבט מלמעלה']):
        x = W // 2 + 450 - k * 300
        ui.card((x - 130, 620, x + 130, 672), fill=(40, 46, 56, int(a * 0.9)), r=26)
        ui.text(lab, (x, 646), 24, GOLD, True, 'mm', a)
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
        ui.card((x - 135, y - 110, x + 135, y + 110), fill=(30, 36, 44, int(235 * g)), r=22)
        ui.text(val, (x, y - 20), 88, GOLD, True, 'mm', int(255 * g))
        ui.text(lab, (x, y + 70), 24, WHITE, False, 'mm', int(255 * g))
    if gl:
        e = gl[0]; g = ease((f - 0.35) / 0.25)
        ui.card((W // 2 - 620, 600, W // 2 + 620, 690), fill=(*ORANGE, int(235 * g)), r=45)
        ui.text('והסיום: הכדור חוצה את קו השער בגובה המשקוף, כ-2.4 מטר', (W // 2, 645), 34, INK, True,
                'mm', int(255 * g))
    g = ease((f - 0.5) / 0.25)
    ui.text('הכדור: תיוג ידני ופיזיקה  ·  השחקנים: זיהוי אוטומטי  ·  HBS-anlsys', (W // 2, 800), 26, (190, 194, 200), False,
            'mm', int(255 * g))
    return ui.done()


# ------------------------------------------------------------------ analyst pages: heatmaps and the numbers
HEAT_S, ANALYST_S = 6.0, 7.0


class Pitch:
    """A half pitch drawn top-down at (ox, oy), s px per metre, goal on the left (as the camera sees goal B)."""

    def __init__(self, ox, oy, s, goal='B'):
        self.ox, self.oy, self.s, self.goal = ox, oy, s, goal
        self.pw, self.ph = int((D1 - D0) * s), int((U1 - U0) * s)

    def px(self, u, d):
        x = self.ox + ((d - D0) if self.goal == 'B' else (D1 - d)) * self.s
        return int(round(x)), int(round(self.oy + (u - U0) * self.s))

    def grass(self, img):
        for k in range(int(D0), int(D1), 4):
            a, b = self.px(U0, k), self.px(U1, min(k + 4, D1))
            cv2.rectangle(img, (min(a[0], b[0]), a[1]), (max(a[0], b[0]), b[1]), bgr(GRASS_A if (k // 4) % 2 else GRASS_B), -1)

    def lines(self, img, zones=None):
        def ln(a, b, th=2):
            cv2.line(img, self.px(*a), self.px(*b), bgr(LINE), th, cv2.LINE_AA)
        ln((-34, 0), (34, 0)); ln((-34, 0), (-34, D1)); ln((34, 0), (34, D1))
        for hw, dep in (BOX, SIX):
            ln((-hw, 0), (-hw, dep)); ln((-hw, dep), (hw, dep)); ln((hw, dep), (hw, 0))
        arc = [(9.15 * np.sin(a), 11 + 9.15 * np.cos(a)) for a in np.linspace(-0.93, 0.93, 40)]
        for a, b in zip(arc, arc[1:]):
            ln(a, b)
        ln((-GOAL, 0), (-GOAL, -2.0), 4); ln((-GOAL, -2.0), (GOAL, -2.0), 4); ln((GOAL, -2.0), (GOAL, 0), 4)
        for name, (u0, u1, d0, d1) in (zones or {}).items():
            pts = np.array([self.px(u0, d0), self.px(u1, d0), self.px(u1, d1), self.px(u0, d1)])
            cv2.polylines(img, [pts], True, bgr(ZONE_ON), 2, cv2.LINE_AA)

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
        if self.goal != 'B':
            H = H[:, ::-1]
        Hp = cv2.resize(H, (self.pw, self.ph), interpolation=cv2.INTER_LINEAR)
        roi = img[self.oy:self.oy + self.ph, self.ox:self.ox + self.pw].astype(np.float32)
        a = (Hp * 0.85)[..., None]
        c = np.array(bgr(col), np.float32)
        hot = np.clip(c + (255 - c) * np.clip(Hp - 0.75, 0, 1)[..., None] * 2.5, 0, 255)   # white-hot centre
        roi = roi * (1 - a) + hot * a
        if unseen is not None:
            m = cv2.resize(unseen.astype(np.uint8), (self.pw, self.ph), interpolation=cv2.INTER_NEAREST).astype(bool)
            hatch = ((np.add.outer(np.arange(self.ph), np.arange(self.pw)) // 6) % 3 == 0)
            roi[m] *= 0.35
            roi[m & hatch] = roi[m & hatch] * 0.5 + 40
        img[self.oy:self.oy + self.ph, self.ox:self.ox + self.pw] = roi.astype(np.uint8)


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


def page_heat(bg, A, f):
    img = dim(bg, 0.22, 14)
    W = img.shape[1]
    pitches = [Pitch(185 + k * 680, 180, 9.5) for k in range(3)]
    data = [(A['red'], RED, 'אדום', 'איפה השחקנים האדומים היו'), (A['green'], GREEN, 'ירוק', 'איפה השחקנים הירוקים היו'),
            (A['ball'], ORANGE, 'הכדור', 'איפה הכדור היה, על הדשא')]
    g = ease(f / 0.2)
    for k, (P, (pts, col, name, sub)) in enumerate(zip(pitches[::-1], data)):
        gk = ease((f - 0.08 * k) / 0.25)
        if gk <= 0:
            continue
        sub_img = img.copy()
        P.grass(sub_img); P.heat(sub_img, pts, col, A['unseen']); P.lines(sub_img, make_zones_B())
        m = np.zeros(img.shape[:2], np.float32); m[P.oy:P.oy + P.ph, P.ox:P.ox + P.pw] = gk
        img = (img * (1 - m[..., None]) + sub_img * m[..., None]).astype(np.uint8)
    ui = UI(img); a = int(255 * g)
    ui.text('מפות חום של המהלך', (W - 150, 70), 60, WHITE, True, 'rm', a)
    ui.text('13 שניות, 10 מדידות בשנייה. רק מה שהמצלמה ראתה: השטח המקווקו לא נראה אף פעם', (W - 150, 135), 28,
            (190, 194, 200), False, 'rm', a)
    for k, (P, (pts, col, name, sub)) in enumerate(zip(pitches[::-1], data)):
        cx = P.ox + P.pw // 2
        ui.card((P.ox, P.oy + P.ph + 20, P.ox + P.pw, P.oy + P.ph + 120), fill=(26, 30, 38, int(230 * g)), r=16)
        ui.d.ellipse((P.ox + P.pw - 46, P.oy + P.ph + 42, P.ox + P.pw - 18, P.oy + P.ph + 70), fill=(*col, a))
        ui.text(name, (P.ox + P.pw - 60, P.oy + P.ph + 56), 34, WHITE, True, 'rm', a)
        ui.text(sub, (P.ox + P.pw - 18, P.oy + P.ph + 98), 22, (190, 194, 200), False, 'rm', a)
    # side notes: share of time in key areas
    x2 = 150 + 3 * 680 + 560; x1 = x2 - 520
    if W > x2:
        pass
    tot = lambda pts, fn: (100 * sum(fn(u, d) for u, d in pts) / max(len(pts), 1))
    zones = make_zones_B()
    inz = lambda u, d: bool(zone_of(u, d, zones)); inb = lambda u, d: abs(u) <= BOX[0] and 0 <= d <= BOX[1]
    xs = 2240; ys = 200
    ui.card((xs, ys, W - 60, ys + 560), fill=(26, 30, 38, int(235 * g)), r=18)
    ui.text('זמן בשטחים החשובים', (W - 84, ys + 40), 28, GOLD, True, 'rm', a)
    ui.text('אחוז מזמן השחקנים שנראו', (W - 84, ys + 78), 20, (175, 180, 188), False, 'rm', a)
    for k, (lab, fn) in enumerate([('ברחבה', inb), ('באזורי Assist', inz)]):
        y = ys + 150 + k * 190
        ui.text(lab, (W - 84, y), 26, WHITE, True, 'rm', a)
        for j, (tm, col) in enumerate([('red', RED), ('green', GREEN)]):
            v = tot(A[tm], fn); yy = y + 50 + j * 50
            ui.d.rounded_rectangle((xs + 30, yy - 12, W - 160, yy + 12), 12, fill=(50, 56, 66, a))
            w = int((W - 190 - xs) * v / 100 * ease((f - 0.2) / 0.4))
            ui.d.rounded_rectangle((W - 160 - w, yy - 12, W - 160, yy + 12), 12, fill=(*col, a))
            ui.text(f'{v:.0f}%', (W - 84, yy), 24, col, True, 'rm', a)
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


def page_analyst(bg, A, ev, ball, mm_shot, f):
    img = dim(bg, 0.2, 14); W = img.shape[1]
    g = ease(f / 0.2); a = int(255 * g)
    # the moment of the shot (mini-map pitch cut out of the panel picture)
    if mm_shot is not None:
        crop = mm_shot[110:930, 20:560]
        y0, x0 = 190, W - 60 - crop.shape[1]
        gk = ease((f - 0.1) / 0.3)
        img[y0:y0 + crop.shape[0], x0:x0 + crop.shape[1]] = (img[y0:y0 + crop.shape[0], x0:x0 + crop.shape[1]] * (1 - gk) +
                                                             crop * gk).astype(np.uint8)
    ui = UI(img)
    ui.text('ניתוח המהלך', (W - 60, 70), 60, WHITE, True, 'rm', a)
    ui.text('מה שאנליסט בודק אחרי ההתקפה', (W - 60, 132), 28, (190, 194, 200), False, 'rm', a)
    if mm_shot is not None:
        ui.card((W - 600, 1020 - 70, W - 60, 1020), fill=(*ORANGE, a), r=20)
        ui.text(f'רגע הבעיטה, {fmt(A["shot"]["t"])}', (W - 90, 985), 26, INK, True, 'rm', a)
    s = A['series']; t0, t1 = ball.rows[0]['t'], ball.rows[-1]['t']
    L, R = 60, W - 660
    # KPI tiles
    sh = A.get('at_shot') or {}
    tiles = [(f'{100 * A["poss"]["red"]:.0f}%', 'החזקה של האדומים', RED),
             (f'{100 * A["poss"]["green"]:.0f}%', 'החזקה של הירוקים', GREEN),
             (f'{100 * A["air"]:.0f}%', 'מהזמן הכדור באוויר', ORANGE),
             (f'{sh.get("press") or 0:.1f} מ׳'.replace('מ׳', 'מטר'), 'הירוק הקרוב לכדור, בבעיטה', GOLD),
             (f'{sh.get("red_box", 0)} מול {sh.get("green_box", 0)}', 'אדום מול ירוק ברחבה, בבעיטה', WHITE),
             (f'{A["line_avg"]:.0f} מטר' if A['line_avg'] else '-', 'גובה ממוצע של קו ההגנה', GREEN)]
    tw = (R - L - 5 * 20) // 6
    for k, (val, lab, col) in enumerate(tiles):
        gk = ease((f - 0.05 * k) / 0.25); x2 = R - k * (tw + 20); x1 = x2 - tw
        ui.card((x1, 190, x2, 350), fill=(26, 30, 38, int(235 * gk)), r=18)
        ui.d.rounded_rectangle((x1, 190, x2, 197), 3, fill=(*col, int(255 * gk)))
        ui.text(val, ((x1 + x2) // 2, 262), 50, col, True, 'mm', int(255 * gk))
        ui.text(lab, ((x1 + x2) // 2, 322), 20, (200, 204, 210), False, 'mm', int(255 * gk))
    # charts
    cw = (R - L - 20) // 2
    chart(ui, (R - cw, 375, R, 680), [([(r['t'], r['red_box']) for r in s], RED, 'אדום'),
                                      ([(r['t'], r['green_box']) for r in s], GREEN, 'ירוק')],
          t0, t1, 8, 'שחקנים ברחבה לאורך המהלך', ev, a, (f - 0.15) / 0.5)
    chart(ui, (L, 375, L + cw, 680), [([(r['t'], r['line']) for r in s], GREEN, 'קו ההגנה'),
                                      ([(r['t'], r['ball_d']) for r in s], ORANGE, 'הכדור')],
          t0, t1, 40, 'מרחק מקו השער: קו ההגנה הירוק מול הכדור', ev, a, (f - 0.2) / 0.5, 'מטר')
    chart(ui, (R - cw, 700, R, 1020), [([(r['t'], r['press']) for r in s], GOLD, 'הירוק הקרוב')],
          t0, t1, 12, 'לחץ על הכדור: המרחק של הירוק הקרוב ביותר', ev, a, (f - 0.25) / 0.5, 'מטר')
    # touch types
    box = (L, 700, L + cw, 1020)
    ui.card(box, fill=(26, 30, 38, int(235 * g)), r=18)
    ui.text('סוגי הנגיעות', (box[2] - 24, box[1] + 36), 26, WHITE, True, 'rm', a)
    types = sorted(A['types'].items(), key=lambda kv: -kv[1]); mx = max(v for _, v in types)
    for k, (name, v) in enumerate(types):
        y = box[1] + 90 + k * 40; gk = ease((f - 0.3 - 0.05 * k) / 0.3)
        ui.text(name, (box[2] - 24, y), 22, WHITE, False, 'rm', a)
        w = int((box[2] - box[0] - 300) * v / mx * gk)
        ui.d.rounded_rectangle((box[2] - 200 - w, y - 12, box[2] - 200, y + 12), 8, fill=(*GOLD, a))
        ui.text(str(v), (box[2] - 210 - w, y), 22, GOLD, True, 'rm', a)
    if A['g_width']:
        ui.text(f'צורת ההגנה הירוקה (חציון): רוחב {A["g_width"]:.0f} מטר, עומק {A["g_depth"]:.0f} מטר  ·  '
                f'הכדור ברחבה {100 * A["ball_in_box"]:.0f}% מהזמן, באזורי Assist {100 * A["ball_in_zone"]:.0f}%',
                (R, 160), 22, (190, 194, 200), False, 'rm', a)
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
    mm = MiniMap('B', ball, ev)
    size = (int(round((VW + PW) * a.height / VH / 2)) * 2, a.height)

    def compose(img720, t):
        img = cv2.resize(img720, (VW, VH), interpolation=cv2.INTER_CUBIC)
        st = state(tr, ball, ev, t)
        return np.hstack([draw_video(img, st, t, ev, t_start, t_end), mm.draw(st, t)])

    def read(t):
        r = subprocess.run(['ffmpeg', '-loglevel', 'error', '-ss', f'{max(t - t_start, 0):.3f}', '-i', RAW, '-frames:v', '1',
                            '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'], capture_output=True)
        return np.frombuffer(r.stdout, np.uint8).reshape(720, 1280, 3).copy()

    A = analyse(tr, ball, ev, t_start, t_end)
    shot = A['shot']
    mm_shot = mm.draw(state(tr, ball, ev, shot['t']), shot['t']) if shot else None
    print('possession', A['poss'], 'air', round(A['air'], 2), 'at shot', A.get('at_shot'))

    if a.still is not None:
        if 2e4 <= a.still < 3e4:
            out = page_heat(compose(read(t_end - 0.05), t_end - 0.05), A, 0.95)
        elif a.still >= 3e4:
            out = page_analyst(compose(read(t_end - 0.05), t_end - 0.05), A, ev, ball, mm_shot, 0.95)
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
                       (ANALYST_S, lambda f: page_analyst(last.copy(), A, ev, ball, mm_shot, f))):
        n = int(secs * FPS)
        for i in range(n):
            put(page(i / n))
    wr.stdin.close(); wr.wait()
    print(a.out, len(frames), 'video frames')


if __name__ == '__main__':
    main()
