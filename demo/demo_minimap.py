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

    if a.still is not None:
        if a.still < 0:
            out = intro(compose(read(t_start), t_start), 0.5)
        elif a.still > 1e4:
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
    wr.stdin.close(); wr.wait()
    print(a.out, len(frames), 'video frames')


if __name__ == '__main__':
    main()
