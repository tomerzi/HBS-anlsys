#!/usr/bin/env python3
"""The red attack at 0:15:27-0:15:40 as a 16:9 video (designed at 2560x1440, written at 1920x1080 by default).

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
OUTRO_S, HEAT_S, ANALYST_S, QA_S = 4.0, 7.0, 8.0, 12.0
CHAPTERS = ['המהלך', 'במספרים', 'איפה', 'ניתוח', 'שאלות']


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


def state(tr, ball, ev, t):
    """dm.state plus where each player is looking and who is looking at the ball."""
    st = dm.state(tr, ball, ev, t)
    if st is None:
        return None
    k = int(round((t - dm.T_START) * FPS))
    st['gaze'] = GAZE[k] if GAZE is not None and 0 <= k < len(GAZE) else {}
    b = st['b']
    st['watch'] = gz.watching(st['players'], st['gaze'], (b['X'], b['Y']) if b else None)
    return st


def cone_pts(u, d, v, radius, n=9):
    """The vision cone of a player on the pitch: apex at the feet, an arc of CONE_DEG each side."""
    a0 = math.atan2(v[1], v[0]); pts = [(u, d)]
    for i in range(n):
        a = a0 + math.radians(-CONE_DEG + 2 * CONE_DEG * i / (n - 1))
        pts.append((u + radius * math.cos(a), d + radius * math.sin(a)))
    return pts


# ------------------------------------------------------------------ the match video: only what is on the pitch
def draw_video(img, st, t):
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
            looks.append((np.array([(box[0] + box[2]) / 2, box[3]]), dm.to_img(st['W2I'], u, d), u, d, v, tm))
    for rad, al in ((CONE_M, 0.16), (CONE_M * 0.66, 0.16), (CONE_M * 0.33, 0.2)):
        cones = img.copy()
        for foot, base_, u, d, v, tm in looks:
            p = np.array([foot + dm.to_img(st['W2I'], a, b_) - base_ for a, b_ in cone_pts(u, d, v, rad)], np.int32)
            cv2.fillPoly(cones, [p], bgr(TEAM[tm]), cv2.LINE_AA)
        blend(img, cones, al)
    sh = img.copy()
    for tid, tm, u, d, box in pl:
        x1, y1, x2, y2 = map(int, box); w = max(18, int((x2 - x1) * 0.75))
        if tid not in st.get('filled', ()):
            cv2.ellipse(sh, ((x1 + x2) // 2, y2), (w, max(7, int(w * 0.32))), 0, 0, 360, bgr(TEAM[tm]), -1, cv2.LINE_AA)
    blend(img, sh, 0.28)
    for tid, tm, u, d, box in pl:
        x1, y1, x2, y2 = map(int, box)
        cx, w = (x1 + x2) // 2, max(18, int((x2 - x1) * 0.75)); ax = (w, max(7, int(w * 0.32)))
        if tid in st.get('filled', ()):
            for a0 in range(0, 360, 30):
                cv2.ellipse(img, (cx, y2), ax, 0, a0, a0 + 18, bgr(TEAM[tm]), 3, cv2.LINE_AA)
        else:
            cv2.ellipse(img, (cx, y2), ax, 0, 0, 360, bgr(TEAM[tm]), 4, cv2.LINE_AA)
        if tid == st['holder']:
            m = int(8 + 6 * pulse)
            cv2.ellipse(img, (cx, y2), (ax[0] + m, ax[1] + m // 2), 0, 0, 360, bgr(WHITE), 3, cv2.LINE_AA)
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
            pill(ui, (c[0] + 36, c[1]), f'כ-{b["h"]:.1f} מטר באוויר', 20, INK, BALL, 'lm', (12, 5))
        if st.get('ball_zone'):
            pill(ui, (VW_R - 24, 44), 'הכדור באזור ה-Assist', 26, INK, ZONE, 'rm', (18, 9))
        img = ui.done()
    ui = UI(img)
    pill(ui, (24, 1080 - 34), 'המשולש מול כל שחקן: לאן הוא מסתכל (הערכה מתנוחת הגוף)', 20, WHITE, (12, 15, 22), 'lm',
         (14, 7), alpha=215)
    return ui.done()


VW_R = 1920                                           # the video is drawn at 1920 wide before it is scaled


# ------------------------------------------------------------------ the strip under the video
def event_text(e):
    who = {'red': 'אדום', 'green': 'ירוק'}.get(e['team'])
    if e['kind'] == 'goalline':
        sub = 'בגובה המשקוף, כ-2.4 מטר'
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
    ui.card((ex0, y0, x1, y0 + 150), fill=CARD, r=22)
    if past:
        e = past[-1]; age = t - e['t']; k = back_out(age / 0.35); a = 255
        col = TEAM.get(e['team'], WHITE) if e['kind'] == 'touch' else BALL
        dy = int((1 - k) * 40)
        name, who, sub = event_text(e)
        ui.d.rounded_rectangle((x1 - 12, y0, x1, y0 + 150), 6, fill=(*col, 255))
        ui.d.ellipse((x1 - 104, y0 + 31 + dy, x1 - 40, y0 + 95 + dy), fill=(*col, a))
        ui.text(str(e['n']), (x1 - 72, y0 + 63 + dy), 34, INK, True, 'mm', a)
        ui.text(name + (f'  ·  {who}' if who else ''), (x1 - 124, y0 + 60 + dy), 44, WHITE, True, 'rm', a)
        ui.text(sub, (x1 - 124, y0 + 114 + dy), 26, (196, 202, 212), False, 'rm', a)
        if age < 0.25:                                     # a quick flash on a new touch
            ui.d.rounded_rectangle((ex0, y0, x1, y0 + 150), 22, outline=(*col, int(255 * (1 - age / 0.25))), width=4)
    else:
        ui.text('המהלך מתחיל', (x1 - 40, y0 + 75), 40, MUTED, True, 'rm')
    # the ball now (left): three live numbers
    b = st['b'] if st else None
    first = b is not None and b['piece'] == ball.rows[0]['piece']       # the fit's first piece has no trusted speed
    tiles = [('מהירות', f'{b["v"]:.0f}' if b and not first else '–', 'קמ״ש', WHITE),
             ('גובה', f'{b["h"]:.1f}' if b else '-', 'מטר', BALL if b and b['h'] > AIR_M else WHITE),
             ('מהשער', f'{math.hypot(b["X"], b["Y"]):.0f}' if b else '-', 'מטר', WHITE)]
    tw = (ex0 - 24 - x0 - 2 * 16) / 3
    for k, (lab, val, unit, col) in enumerate(tiles):
        r = ex0 - 24 - k * (tw + 16); l = r - tw
        ui.card((l, y0, r, y0 + 150), fill=CARD, r=22)
        ui.text(lab, (r - 22, y0 + 32), 22, MUTED, False, 'rm')
        ui.text(val, (l + 24, y0 + 92), 62, col, True, 'lm')
        ui.text(unit, (r - 22, y0 + 112), 22, MUTED, False, 'rm')
    # timeline: the ball's height over the move with the touches, the assist-zone stretches and now
    ty0, ty1 = y0 + 172, SY1
    ui.card((x0, ty0, x1, ty1), fill=CARD, r=22)
    ui.text('ציר המהלך', (x1 - 24, ty0 + 30), 24, WHITE, True, 'rm')
    ui.text('גובה הכדור, נגיעות ואזור ה-Assist', (x1 - 170, ty0 + 31), 20, MUTED, False, 'rm')
    ui.text(fmt(t), (x0 + 24, ty0 + 30), 26, WHITE, True, 'lm')
    gx0, gx1, ga, gb = x0 + 60, x1 - 40, ty0 + 58, ty1 - 40
    X = lambda tt: gx0 + (tt - t0) / (t1 - t0) * (gx1 - gx0)
    Y = lambda hh: gb - min(hh, 8) / 8 * (gb - ga)
    zones = dm.make_zones_B(); rows = ball.rows
    inz = [dm.zone_of(r['X'], r['Y'], zones) is not None for r in rows]
    for (r0, z0), (r1_, _) in zip(zip(rows, inz), list(zip(rows, inz))[1:]):
        if z0:
            ui.d.rectangle((X(r0['t']), ga, X(r1_['t']) + 1, gb), fill=(*ZONE, 46))
    for k in range(int(gx0), int(gx1), 14):
        ui.d.line((k, Y(BAR), k + 7, Y(BAR)), fill=(*WHITE, 120), width=2)
    ui.text('משקוף', (gx1, Y(BAR) - 12), 16, MUTED, False, 'rm')
    pts = [(X(r['t']), Y(r['h'])) for r in rows]
    ui.d.line(pts, fill=(62, 68, 80, 255), width=3)
    done = [p for p, r in zip(pts, rows) if r['t'] <= t]
    if len(done) > 1:
        ui.d.polygon(done + [(done[-1][0], gb), (done[0][0], gb)], fill=(*BALL, 52))
        ui.d.line(done, fill=(*BALL, 255), width=4)
    ui.d.line((gx0, gb, gx1, gb), fill=(70, 76, 88, 255), width=2)
    for e in ev:
        col = TEAM.get(e['team'], WHITE) if e['kind'] == 'touch' else BALL
        on = e['t'] <= t; rr = 14 if on else 11; x = X(e['t'])
        ui.d.ellipse((x - rr, gb - rr, x + rr, gb + rr), fill=(*col, 255) if on else (30, 35, 46, 255), outline=(*col, 255), width=3)
        ui.text(str(e['n']), (x, gb), 15 if on else 13, INK if on else col, True, 'mm')
    xn = X(min(t, t1))
    ui.d.line((xn, ga - 6, xn, gb), fill=(*WHITE, 255), width=2)
    ui.d.ellipse((xn - 7, ga - 13, xn + 7, ga + 1), fill=(*WHITE, 255))


# ------------------------------------------------------------------ the right panel
class Panel:
    def __init__(self, ball, ev):
        self.ball, self.ev = ball, ev
        s = (PX1 - PX0 - 16) / (U1 - U0)
        self.P = dm.Pitch(PX0 + 8, 150, s)

    def map(self, img, st, t):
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
            cv2.fillPoly(ov, [np.array([P.px(a, b_) for a, b_ in cone_pts(u, d, v, 5.5)], np.int32)], bgr(TEAM[tm]),
                         cv2.LINE_AA)
        blend(img, ov, 0.42)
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
        ui.text('שער B', P.px(0, -2.6), 14, WHITE, True, 'mm')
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
        txt = {'red': ('האדומים', RED), 'green': ('הירוקים', GREEN)}.get(hold, ('אף אחד, הכדור חופשי', MUTED))
        ui.text('הכדור אצל', (x1 - 18, y + 42), 22, MUTED, False, 'rm')
        ui.text(txt[0], (x1 - 150, y + 42), 30, txt[1], True, 'rm')
        if st.get('ball_zone'):
            pill(ui, (x0 + 16, y + 42), 'באזור Assist', 20, INK, ZONE, 'lm', (12, 6))
        y += 100
        # who is looking at the ball
        ui.card((x0, y, x1, y + 84), fill=CARD, r=18)
        ui.text('מסתכלים על הכדור', (x1 - 18, y + 42), 22, MUTED, False, 'rm')
        for j, (tm, col) in enumerate((('red', RED), ('green', GREEN))):
            n, of = st['watch'][tm]; xx = x1 - 236 - j * 190
            ui.text('אדום' if tm == 'red' else 'ירוק', (xx, y + 43), 18, MUTED, False, 'rm')
            ui.text(f'{n}/{of}' if of else '-', (xx - 50, y + 42), 32, col, True, 'rm')
        y += 100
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
    v = dm.grade(cv2.resize(img720, (1920, 1080), interpolation=cv2.INTER_CUBIC))
    v = draw_video(v, st, t)
    img = base()
    put_video(img, v)
    img = panel.draw(img, st, t)
    ui = UI(img)
    strip(ui, st, t, ev, ball)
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
    title(ui, 1, 'המהלך במספרים', '13 שניות, מהמסירה הראשונה ועד קו השער', a)
    rows = ball.rows
    touches = sum(e['kind'] == 'touch' for e in ev)
    vmax = max(r['v'] for r in rows if r['piece'] != rows[0]['piece'])
    hmax = max(r['h'] for r in rows)
    dist = sum(math.dist((p['X'], p['Y']), (q['X'], q['Y'])) for p, q in zip(rows, rows[1:]) if p['piece'] == q['piece'])
    tiles = [(touches, '{:.0f}', 'נגיעות בכדור', WHITE), (vmax, '{:.0f}', 'קמ״ש, הבעיטה החזקה', BALL),
             (hmax, '{:.1f}', 'מטר, הגובה המרבי', BALL), (dist, '{:.0f}', 'מטר שהכדור עבר', WHITE)]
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
        ui.text('והסיום: הכדור חוצה את קו השער בגובה המשקוף, כ-2.4 מטר', (CW // 2, y + 55), 40, INK, True, 'mm', ak)
    ag = int(255 * ease((f - 0.55) / 0.2))
    ui.text('כל המספרים הם ' + EST, (CW // 2, 1100), 30, EST_C, False, 'mm', ag)
    ui.text('הכדור: תיוג ידני ופיזיקה  ·  השחקנים: זיהוי אוטומטי בכל פריים  ·  HBS-anlsys', (CW // 2, 1160), 26,
            MUTED, False, 'mm', ag)
    return ui.done()


def page_where(last, A, f):
    img = page_bg(last)
    s = (CW - 120 - 2 * 44) / 3 / (U1 - U0); pw = int((U1 - U0) * s)
    xs = [60 + k * (pw + 44) for k in range(3)][::-1]
    pitches = [dm.Pitch(x, 250, s) for x in xs]
    US = dm.cell_unseen(A['unseen'])
    data = [(A['red'], RED, 'אדום', 'איפה השחקנים האדומים בילו את הזמן'),
            (A['green'], GREEN, 'ירוק', 'איפה השחקנים הירוקים בילו את הזמן'),
            (A['ball'], BALL, 'הכדור', 'איפה הכדור היה')]
    shares = [dm.cell_shares(p) for p, *_ in data]
    for k, (P, S, (pts, col, name, sub)) in enumerate(zip(pitches, shares, data)):
        fk = f - 0.08 * k
        cv2.rectangle(img, (P.ox - 8, P.oy - 8), (P.ox + P.pw + 8, P.oy + P.ph + 8), bgr((24, 30, 40)), -1)
        P.grass(img)
        dm.heat_grid(img, None, P, S, US, col, 255, fk)
        P.unseen(img, P.mask_from_grid(A['unseen']) > 0.5); P.lines(img)
        for d0, _, _ in dm.ROWS[1:]:
            cv2.line(img, P.px(U1, d0), P.px(U0, d0), (90, 104, 100), 1, cv2.LINE_AA)
        for u0, _, _ in dm.COLS[:-1]:
            cv2.line(img, P.px(u0, D0), P.px(u0, D1), (90, 104, 100), 1, cv2.LINE_AA)
    ui = UI(img); a = int(255 * ease(f / 0.1))
    title(ui, 2, 'איפה המהלך התרחש', 'המגרש מחולק ל-20 משבצות. בכל משבצת: אחוז מהזמן שם. צבע חזק יותר = יותר זמן. השער למעלה', a)
    for k, (P, S, (pts, col, name, sub)) in enumerate(zip(pitches, shares, data)):
        ak = int(255 * ease((f - 0.08 * k) / 0.2))
        dm.heat_labels(ui, P, S, US, col, ak, f - 0.08 * k)
        y0 = P.oy + P.ph + 26; dy = int((1 - back_out((f - 0.1 - 0.08 * k) / 0.25)) * 40)
        ui.card((P.ox - 8, y0 + dy, P.ox + P.pw + 8, y0 + 190 + dy), fill=(22, 27, 36, ak), r=22)
        ui.d.rounded_rectangle((P.ox + P.pw - 4, y0 + dy, P.ox + P.pw + 8, y0 + 190 + dy), 5, fill=(*col, ak))
        ui.text(name, (P.ox + P.pw - 24, y0 + 44 + dy), 44, col, True, 'rm', ak)
        ui.text(sub, (P.ox + P.pw - 24, y0 + 96 + dy), 25, (196, 202, 210), False, 'rm', ak)
        ui.text('רוב הזמן: ' + dm.where_most(S), (P.ox + P.pw - 24, y0 + 148 + dy), 32, WHITE, True, 'rm', ak)
    # time in the key areas, the two teams side by side
    zones = dm.make_zones_B()
    tot = lambda pts, fn: 100 * sum(fn(u, d) for u, d in pts) / max(len(pts), 1)
    inz = lambda u, d: bool(dm.zone_of(u, d, zones)); inb = lambda u, d: abs(u) <= BOX[0] and 0 <= d <= BOX[1]
    yb = pitches[0].oy + pitches[0].ph + 26 + 190 + 30
    ak = int(255 * ease((f - 0.3) / 0.2)); dy = int((1 - back_out((f - 0.3) / 0.25)) * 40)
    ui.card((60, yb + dy, CW - 60, yb + 200 + dy), fill=(22, 27, 36, ak), r=22)
    ui.text('זמן בשטחים החשובים', (CW - 90, yb + 56 + dy), 34, GOLD, True, 'rm', ak)
    ui.text('אחוז מזמן השחקנים שנראו', (CW - 90, yb + 104 + dy), 23, MUTED, False, 'rm', ak)
    for k, (lab, fn, lc) in enumerate([('ברחבה', inb, WHITE), ('באזורי Assist', inz, ZONE)]):
        xr_ = CW - 560 - k * 980; xl = xr_ - 860
        ui.text(lab, (xr_, yb + 44 + dy), 28, lc, True, 'rm', ak)
        for j, (tm, col) in enumerate([('red', RED), ('green', GREEN)]):
            v = tot(A[tm], fn); yy = yb + 100 + j * 50 + dy
            ui.d.rounded_rectangle((xl, yy - 13, xr_ - 100, yy + 13), 13, fill=(46, 52, 64, ak))
            w = int((xr_ - 100 - xl) * v / 100 * ease((f - 0.35) / 0.4))
            ui.d.rounded_rectangle((xr_ - 100 - w, yy - 13, xr_ - 100, yy + 13), 13, fill=(*col, ak))
            ui.text(f'{v:.0f}%', (xr_, yy), 30, col, True, 'rm', ak)
    # colour scale and the honest note
    ag = int(255 * ease((f - 0.35) / 0.2))
    ys = CH - 120
    ui.text('פחות זמן', (CW - 60, ys), 22, MUTED, False, 'rm', ag)
    for i in range(10):
        x = CW - 200 - i * 34
        ui.d.rounded_rectangle((x - 30, ys - 12, x, ys + 12), 5, fill=(*WHITE, int(ag * (0.12 + 0.88 * (i / 9)))))
    ui.text('יותר זמן', (CW - 200 - 10 * 34 - 12, ys), 22, MUTED, False, 'rm', ag)
    ui.text('המסגרת הלבנה: המשבצת עם הכי הרבה זמן  ·  "לא נראה" ושטח מקווקו: המצלמה לא ראתה אותם', (60, ys), 22, MUTED,
            False, 'lm', ag)
    pill(ui, (60, CH - 60), EST, 22, EST_C, EST_BG, 'lm', (16, 8), alpha=ag, outline=(*EST_C, ag))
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
        out.append(('הכדור חופשי', BALL))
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
    pill(ui, (60, CH - 52), 'כל הערכים הם ' + EST + '  ·  כיוון המבט: מתנוחת הגוף, לא זיהוי פנים', 22, EST_C, EST_BG,
         'lm', (16, 8), alpha=a, outline=(*EST_C, a))
    return ui.done()


def page_qa(last, A, ev, ball, f):
    img = page_bg(last); W = CW
    ui = UI(img); a = int(255 * ease(f / 0.1))
    title(ui, 4, 'מה הסרטון מראה לנו', 'השאלות שאנליסט שואל, והתשובות שעולות מהנתונים', a)
    qa = dm.qa_items(A, ev, ball)
    w = A.get('watch') or {}
    if w.get('green') is not None:
        g, r = w['green'], w['red'] or 0
        ans = ('ההגנה עקבה אחרי הכדור ' + ('רוב הזמן' if g > 0.6 else 'רק בערך חצי מהזמן') +
               (', התוקפים פחות' if r < g - 0.1 else ', כמו התוקפים'))
        ws = (A.get('watch_shot') or {}).get('green')
        if ws and ws[1] and ws[0] / ws[1] < 0.5:
            ans += '. ברגע הבעיטה רוב המגינים לא הסתכלו על הכדור'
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
    pill(ui, (60, CH - 60), 'כל התשובות נשענות על ' + EST, 22, EST_C, EST_BG, 'lm', (16, 8), alpha=a, outline=(*EST_C, a))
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
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True)
    ap.add_argument('--slow', type=float, default=1.0)
    ap.add_argument('--height', type=int, default=1080)
    ap.add_argument('--still', type=float, default=None, help='video time (s), or -1 intro, 1e4 numbers, 2e4 where, 3e4 analyst, 4e4 questions')
    a = ap.parse_args()

    ball = dm.Ball()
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
    panel = Panel(ball, ev)
    ctx = dict(tr=tr, ball=ball, ev=ev, panel=panel)

    # who looked at the ball, over the move
    wsum = {'red': [0, 0], 'green': [0, 0]}; zone_t = None
    for k in range(0, len(dm.PER or []), 2):
        tt = t_start + k / FPS; st = state(tr, ball, ev, tt)
        if st is None:
            continue
        for tm in wsum:
            wsum[tm][0] += st['watch'][tm][0]; wsum[tm][1] += st['watch'][tm][1]
        if zone_t is None and st.get('ball_zone'):
            zone_t = tt
    share = {tm: (n / of if of else None) for tm, (n, of) in wsum.items()}
    A['watch'] = share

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
             (f'לחץ: {sh.get("press") or 0:.1f} מטר', 'הירוק הקרוב לבועט', GREEN)]
    if ln:
        notes.append((f'קו ההגנה נסוג {ln[0] - ln[-1]:.0f} מטר', f'מ-{ln[0]:.0f} ל-{ln[-1]:.0f} מטר מהשער', GREEN))
    notes.append((f'הגנה: {word(share["green"])}', 'הירוקים מסתכלים על הכדור', GREEN))
    notes.append((f'התקפה: {word(share["red"])}', 'האדומים מסתכלים על הכדור', RED))
    A['notes'] = notes
    print('watch share', share, 'zone_t', zone_t)

    def read(t):
        r = subprocess.run(['ffmpeg', '-loglevel', 'error', '-ss', f'{max(t - t_start, 0):.3f}', '-i', dm.RAW, '-frames:v', '1',
                            '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'], capture_output=True)
        return np.frombuffer(r.stdout, np.uint8).reshape(720, 1280, 3).copy()

    size = (int(round(CW * a.height / CH / 2)) * 2, a.height)
    pages = [(OUTRO_S, lambda last, f: page_numbers(last, f, ev, ball)),
             (HEAT_S, lambda last, f: page_where(last, A, f)),
             (ANALYST_S, lambda last, f: page_analyst(last, A, moments, f)),
             (QA_S, lambda last, f: page_qa(last, A, ev, ball, f))]
    if a.still is not None:
        if a.still < 0:
            out = intro_page(frame_of(read(t_start), t_start, ctx), 0.9)
        elif a.still >= 1e4:
            last = frame_of(read(t_end - 0.05), t_end - 0.05, ctx)
            out = pages[int(a.still // 1e4) - 1][1](last, 0.97)
        else:
            out = frame_of(read(a.still), a.still, ctx)
        cv2.imwrite(a.out, cv2.resize(out, size, interpolation=cv2.INTER_AREA)); return

    wr = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
                           '-s', f'{size[0]}x{size[1]}', '-r', f'{FPS:.5f}', '-i', '-', '-c:v', 'libx264',
                           '-preset', 'slow', '-crf', '19', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', a.out],
                          stdin=subprocess.PIPE)
    put = lambda img: wr.stdin.write(cv2.resize(img, size, interpolation=cv2.INTER_AREA).tobytes())
    rd = subprocess.Popen(['ffmpeg', '-loglevel', 'error', '-i', dm.RAW, '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'],
                          stdout=subprocess.PIPE)
    frames = []
    while True:
        buf = rd.stdout.read(1280 * 720 * 3)
        if len(buf) < 1280 * 720 * 3:
            break
        frames.append(np.frombuffer(buf, np.uint8).reshape(720, 1280, 3).copy())
    rd.wait()
    nT = int(TRANS_S * FPS)
    first = frame_of(frames[0], t_start, ctx)
    n_in = int(2.4 * FPS)
    title_last = None
    for i in range(n_in):
        title_last = intro_page(first, i / n_in); put(title_last)
    for i in range(nT):
        put(zoom_in(title_last, first, (i + 1) / nT))
    rep = max(1, int(round(a.slow)))
    last = None
    for k, img in enumerate(frames):
        last = frame_of(img, t_start + k / FPS, ctx)
        for _ in range(rep):
            put(last)
    prev = last
    for secs, page in pages:
        n = int(secs * FPS)
        for i in range(nT):
            put(whip(prev, page(last, 0.6 * i / nT / max(secs, 1)), (i + 1) / nT))
        for i in range(n):
            prev = page(last, i / n); put(prev)
    wr.stdin.close(); wr.wait()
    print(a.out, len(frames), 'video frames')


if __name__ == '__main__':
    main()
