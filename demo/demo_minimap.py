#!/usr/bin/env python3
"""Demo clip: the red attack at 0:15:27-0:15:40 with the assist zones, every player, the ball, and a top-down
mini-map next to the video.

The ball is NOT the automatic tracker's: it is the hand-labelled ball (round 5, segment 2, every 3rd frame) and,
for where it is on the pitch and how high, the physics fit of those labels (claude_runpod/physics/out/seg2_fit.csv).
Players, teams and the camera come from the detections with dropped players re-detected
(results/full_match/detections_ballA_fixed.pkl.gz, branch claude/gifted-hypatia-1zxelx).

  python demo_minimap.py --out demo/assist_zone_attack_0-15-27_minimap.mp4 [--slow 2]

Runs on the CPU from files in the repo (the 720p raw video of the segment is in claude_runpod/ball_physics_videos/).
"""
import argparse, bisect, csv, math, os, subprocess, sys

import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, 'claude_runpod', 'physics'))
import analyze_events as ae
import draw_assist_clips as dac
from assist_zone_events import draw_zones, zone_of, TEAM_BGR

RAW = os.path.join(ROOT, 'claude_runpod/ball_physics_videos/physics2_attack_high_shot_0h15m25s_raw.mp4')
LABELS = os.path.join(ROOT, 'claude_runpod/ball_physics_videos/physics2_attack_high_shot_0h15m25s_labels.csv')
FIT = os.path.join(ROOT, 'claude_runpod/physics/out/seg2_fit.csv')
DET = os.path.join(ROOT, 'results/full_match/detections_ballA_fixed.pkl.gz')
FPS = 30000 / 1001
VW, VH = 1920, 1080                      # video drawn at the detections' pixel size
PW = 900                                 # mini-map panel width
R_BALL, AIR_M = 0.11, 0.5               # ball radius; above this height (m) the ball counts as in the air
FONT_R = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
FONT_B = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'

# colours (BGR)
WHITE, BLACK, YELLOW = (245, 245, 245), (20, 20, 20), (0, 215, 255)
AIR = (0, 140, 255)                       # orange: ball in the air
BG = (30, 26, 22)
GRASS_A, GRASS_B, LINE = (58, 122, 52), (52, 112, 47), (235, 240, 235)
ZONE_ON, ZONE_OFF = (0, 215, 255), (120, 200, 230)
TEAM = {'red': (64, 64, 228), 'green': (90, 190, 70), 'other': (190, 190, 190)}

_fonts = {}


def font(size, bold=False):
    k = (size, bold)
    if k not in _fonts:
        _fonts[k] = ImageFont.truetype(FONT_B if bold else FONT_R, size, layout_engine=ImageFont.Layout.RAQM)
    return _fonts[k]


def texts(img, items):
    """items: (text, (x, y), size, colour BGR, bold, anchor). Hebrew is shaped right-to-left."""
    pil = Image.fromarray(img[:, :, ::-1]); d = ImageDraw.Draw(pil)
    for txt, xy, size, col, bold, anchor in items:
        heb = any('֐' <= ch <= '׿' for ch in txt)
        d.text(xy, txt, font=font(size, bold), fill=col[::-1], anchor=anchor, direction='rtl' if heb else None,
               stroke_width=2 if size >= 26 and anchor != 'plain' else 0, stroke_fill=(0, 0, 0))
    img[:] = np.asarray(pil)[:, :, ::-1]


def fmt(t):
    return f"{int(t // 3600)}:{int(t // 60 % 60):02d}:{t % 60:04.1f}"


# ------------------------------------------------------------------ the ball (hand labels + physics fit)
class Ball:
    def __init__(self):
        lab = {round(float(r['t']), 3): r for r in csv.DictReader(open(LABELS))}
        self.rows = []
        for r in csv.DictReader(open(FIT)):
            t = round(float(r['t']), 3); l = lab.get(t)
            if l is None:
                continue
            self.rows.append(dict(t=t, x=float(l['x']), y=float(l['y']), X=float(r['X']), Y=float(r['Y']),
                                  h=max(float(r['Z']) - R_BALL, 0.0)))
        self.ts = [r['t'] for r in self.rows]

    def at(self, t):
        i = bisect.bisect_left(self.ts, t)
        if i == 0 or i >= len(self.rows):
            r = self.rows[min(i, len(self.rows) - 1)]
            return dict(r) if abs(r['t'] - t) < 0.06 else None
        a, b = self.rows[i - 1], self.rows[i]
        if b['t'] - a['t'] > 0.2:
            return None
        w = (t - a['t']) / (b['t'] - a['t'])
        return {k: a[k] + (b[k] - a[k]) * w for k in ('t', 'x', 'y', 'X', 'Y', 'h')}

    def trail(self, t, back):
        return [r for r in self.rows if t - back <= r['t'] <= t] + ([self.at(t)] if self.at(t) else [])


# ------------------------------------------------------------------ state per video frame
def state(tr, ball, t):
    st = dac.state_at(tr, t)
    if st is None:
        return None
    b = ball.at(t)
    st['b'] = b
    holder = None
    if b and b['h'] < 1.2:
        near = [(math.hypot(u - b['X'], d - b['Y']), tid) for tid, tm, u, d, _ in st['players'] if tm != 'other']
        if near and min(near)[0] <= ae.POSSESS_M:
            holder = min(near)[1]
    st['holder'] = holder
    st['inside'] = {z for z in (zone_of(u, d, st['zones']) for _, tm, u, d, _ in st['players'] if tm != 'other') if z}
    st['trail'] = ball.trail(t, 1.6)
    return st


def to_img(W2I, X, Y):
    p = W2I @ np.array([X, Y, 1.0])
    return p[:2] / p[2]


# ------------------------------------------------------------------ the video side
def draw_video(img, st, t):
    if st:
        img = draw_zones(img, st['W2I'], st['zones'], {z: [1] for z in st['inside']})
        for tid, tm, u, d, box in st['players']:
            x1, y1, x2, y2 = map(int, box)
            z = tm != 'other' and zone_of(u, d, st['zones'])
            cv2.rectangle(img, (x1, y1), (x2, y2), TEAM[tm], 4 if z else 2, cv2.LINE_AA)
            if tid == st['holder']:
                cv2.rectangle(img, (x1 - 6, y1 - 6), (x2 + 6, y2 + 6), YELLOW, 4, cv2.LINE_AA)
        b = st['b']
        if b:
            pts = [(int(r['x']), int(r['y'])) for r in st['trail']]
            for k, (p, q) in enumerate(zip(pts, pts[1:])):
                cv2.line(img, p, q, WHITE, 3, cv2.LINE_AA)
            c = (int(b['x']), int(b['y'])); air = b['h'] > AIR_M
            if air:                                       # shadow on the grass under the ball + the height line
                g = tuple(int(v) for v in to_img(st['W2I'], b['X'], b['Y']))
                cv2.line(img, g, c, WHITE, 2, cv2.LINE_AA)
                cv2.ellipse(img, g, (16, 6), 0, 0, 360, BLACK, -1, cv2.LINE_AA)
            cv2.circle(img, c, 26, BLACK, 9, cv2.LINE_AA)
            cv2.circle(img, c, 26, AIR if air else WHITE, 5, cv2.LINE_AA)
            if air:
                texts(img, [(f'{b["h"]:.1f} מטר', (c[0] + 50, c[1] - 6), 34, AIR, True, 'lm')])
    # caption bar and legend
    cv2.rectangle(img, (0, 0), (VW, 70), (0, 0, 0), -1)
    cv2.rectangle(img, (0, VH - 62), (VW, VH), (0, 0, 0), -1)
    texts(img, [('התקפה של האדומים: הרמה, ואז בעיטה גבוהה לשער', (VW - 24, 35), 38, (110, 110, 255), True, 'rm'),
                (fmt(t), (24, 35), 38, WHITE, True, 'lm')])
    x = VW - 30; y = VH - 31; items = []
    for lab, kind, col in [('אדום', 'box', TEAM['red']), ('ירוק', 'box', TEAM['green']), ('בתוך אזור Assist', 'thick', WHITE),
                           ('מחזיק בכדור', 'box', YELLOW), ('כדור על הקרקע', 'ball', WHITE), ('כדור באוויר', 'ball', AIR)]:
        if kind == 'ball':
            cv2.circle(img, (x - 14, y), 13, col, 4, cv2.LINE_AA)
        else:
            cv2.rectangle(img, (x - 26, y - 14), (x - 2, y + 14), col, 5 if kind == 'thick' else 3)
        items.append((lab, (x - 40, y), 28, WHITE, False, 'rm'))
        x -= 40 + int(font(28).getlength(lab)) + 50
    texts(img, items)
    return img


# ------------------------------------------------------------------ the mini-map
U0, U1, D0, D1 = -36.0, 36.0, -3.0, 44.0
BOX, SIX, GOAL = (20.16, 16.5), (9.16, 5.5), 3.66


class MiniMap:
    def __init__(self, goal, height_curve):
        self.goal = goal
        self.s = 11.0
        self.ox, self.oy = 28, 120                          # pitch top-left on the panel
        self.pw, self.ph = int((D1 - D0) * self.s), int((U1 - U0) * self.s)
        self.curve = height_curve                           # [(t, h)] for the bottom graph
        self.base = self._pitch()

    def px(self, u, d):
        x = self.ox + ((d - D0) if self.goal == 'B' else (D1 - d)) * self.s
        y = self.oy + (u - U0) * self.s
        return int(round(x)), int(round(y))

    def _pitch(self):
        img = np.full((VH, PW, 3), BG, np.uint8)
        for k in range(int(D0), int(D1), 4):                  # mowing stripes
            a, b = self.px(U0, k), self.px(U1, min(k + 4, D1))
            cv2.rectangle(img, (min(a[0], b[0]), a[1]), (max(a[0], b[0]), b[1]), GRASS_A if (k // 4) % 2 else GRASS_B, -1)
        return img

    def lines(self, img):
        def ln(a, b, th=3):
            cv2.line(img, self.px(*a), self.px(*b), LINE, th, cv2.LINE_AA)
        ln((-34, 0), (34, 0)); ln((-34, 0), (-34, D1)); ln((34, 0), (34, D1))
        for hw, dep in (BOX, SIX):
            ln((-hw, 0), (-hw, dep)); ln((-hw, dep), (hw, dep)); ln((hw, dep), (hw, 0))
        cv2.circle(img, self.px(0, 11), 4, LINE, -1, cv2.LINE_AA)
        arc = [(9.15 * np.sin(a), 11 + 9.15 * np.cos(a)) for a in np.linspace(-0.93, 0.93, 40)]
        for a, b in zip(arc, arc[1:]):
            ln(a, b)
        ln((-GOAL, 0), (-GOAL, -2.0), 5); ln((-GOAL, -2.0), (GOAL, -2.0), 5); ln((GOAL, -2.0), (GOAL, 0), 5)

    def zones(self, img, st):
        ov = img.copy()
        for name, (u0, u1, d0, d1) in st['zones'].items():
            on = name in st['inside']
            pts = np.array([self.px(u0, d0), self.px(u1, d0), self.px(u1, d1), self.px(u0, d1)])
            cv2.fillPoly(ov, [pts], ZONE_ON if on else ZONE_OFF)
        cv2.addWeighted(ov, 0.30, img, 0.70, 0, img)
        for name, (u0, u1, d0, d1) in st['zones'].items():
            on = name in st['inside']
            pts = np.array([self.px(u0, d0), self.px(u1, d0), self.px(u1, d1), self.px(u0, d1)])
            cv2.polylines(img, [pts], True, ZONE_ON if on else ZONE_OFF, 4 if on else 2, cv2.LINE_AA)

    def shade(self, img, W2I):
        ys, xs = np.mgrid[self.oy:self.oy + self.ph:4, self.ox:self.ox + self.pw:4]
        u = (ys - self.oy) / self.s + U0
        k = (xs - self.ox) / self.s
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
        texts(img, [('מבט מלמעלה', (PW - 28, 44), 42, WHITE, True, 'rm'),
                    ('המיקום של כל שחקן שהמצלמה רואה, והכדור', (PW - 28, 90), 24, (200, 200, 200), False, 'rm')])
        if st is None:
            return img
        self.zones(img, st); self.shade(img, st['W2I']); self.lines(img)
        b = st['b']
        # ball trail: ground position over the last 1.6 s, orange where the ball was in the air
        pts = [(self.px(r['X'], r['Y']), r['h'] > AIR_M) for r in st['trail']]
        for (p, a1), (q, a2) in zip(pts, pts[1:]):
            cv2.line(img, p, q, AIR if (a1 or a2) else WHITE, 4, cv2.LINE_AA)
        for tid, tm, u, d, _ in sorted(st['players'], key=lambda p: p[1] == 'red'):
            if not (U0 <= u <= U1 and D0 <= d <= D1):
                continue
            c = self.px(u, d)
            cv2.circle(img, c, 13, TEAM[tm], -1, cv2.LINE_AA)
            cv2.circle(img, c, 13, WHITE, 2, cv2.LINE_AA)
            if tid == st['holder']:
                cv2.circle(img, c, 21, YELLOW, 4, cv2.LINE_AA)
        if b:
            c = self.px(b['X'], b['Y']); air = b['h'] > AIR_M
            if air:                                       # shadow on the grass, ball lifted by its height
                cv2.ellipse(img, c, (13, 7), 0, 0, 360, BLACK, -1, cv2.LINE_AA)
                top = (c[0], c[1] - int(min(b['h'], 8) * 7) - 4)
                cv2.line(img, c, top, AIR, 3, cv2.LINE_AA)
                cv2.circle(img, top, 15, BLACK, 7, cv2.LINE_AA); cv2.circle(img, top, 15, WHITE, -1, cv2.LINE_AA)
                cv2.circle(img, top, 15, AIR, 4, cv2.LINE_AA)
            else:
                cv2.circle(img, c, 15, BLACK, 7, cv2.LINE_AA); cv2.circle(img, c, 15, WHITE, -1, cv2.LINE_AA)
        self.side(img, st, t)
        return img

    def side(self, img, st, t):
        """Right column: ball state, counts, legend.  Bottom: ball height over the clip."""
        x1 = self.ox + self.pw + 26; x2 = PW - 28; w = x2 - x1
        b = st['b']; items = []
        y = self.oy
        # ball state card
        cv2.rectangle(img, (x1, y), (x2, y + 150), (52, 46, 40), -1)
        items.append(('הכדור', (x2 - 16, y + 30), 26, (190, 190, 190), False, 'rm'))
        if b is None:
            items.append(('לא נראה', (x2 - 16, y + 90), 40, WHITE, True, 'rm'))
        elif b['h'] > AIR_M:
            items.append(('באוויר', (x2 - 16, y + 80), 40, AIR, True, 'rm'))
            items.append((f'גובה {b["h"]:.1f} מטר', (x2 - 16, y + 124), 30, AIR, True, 'rm'))
        else:
            items.append(('על הקרקע', (x2 - 16, y + 80), 40, WHITE, True, 'rm'))
        # counts table
        y += 180
        cv2.rectangle(img, (x1, y), (x2, y + 230), (52, 46, 40), -1)
        cr, cg = x1 + int(w * 0.38), x1 + int(w * 0.12)
        items += [('ספירה', (x2 - 16, y + 30), 26, (190, 190, 190), False, 'rm'),
                  ('אדום', (cr, y + 70), 24, TEAM['red'], True, 'mm'), ('ירוק', (cg, y + 70), 24, TEAM['green'], True, 'mm')]
        c = dac.tactics.counts({**st, 'ball': (b['X'], b['Y']) if b else None})
        for k, (lab, key) in enumerate([('נראים', 'visible'), ('ברחבה', 'in_box'), ('באזורי Assist', 'in_zones')]):
            yy = y + 112 + k * 40
            items += [(lab, (x2 - 16, yy), 26, WHITE, False, 'rm'),
                      (str(c[f'red_{key}']), (cr, yy), 30, WHITE, True, 'mm'), (str(c[f'green_{key}']), (cg, yy), 30, WHITE, True, 'mm')]
        # legend
        y += 262
        leg = [('player', TEAM['red'], 'שחקן אדום'), ('player', TEAM['green'], 'שחקן ירוק'), ('player', TEAM['other'], 'שוער או שופט'), ('holder', YELLOW, 'מחזיק בכדור'),
               ('ball', WHITE, 'כדור'), ('shadow', AIR, 'כדור באוויר, וצל על הדשא'), ('zone', ZONE_ON, 'אזור Assist עם שחקן'),
               ('zone', ZONE_OFF, 'אזור Assist ריק'), ('dark', None, 'מחוץ למצלמה')]
        for k, (kind, col, lab) in enumerate(leg):
            yy = y + k * 42; cx = x2 - 22
            if kind == 'player':
                cv2.circle(img, (cx, yy), 11, col, -1, cv2.LINE_AA); cv2.circle(img, (cx, yy), 11, WHITE, 2, cv2.LINE_AA)
            elif kind == 'holder':
                cv2.circle(img, (cx, yy), 9, TEAM['red'], -1, cv2.LINE_AA); cv2.circle(img, (cx, yy), 16, col, 4, cv2.LINE_AA)
            elif kind == 'ball':
                cv2.circle(img, (cx, yy), 12, BLACK, 6, cv2.LINE_AA); cv2.circle(img, (cx, yy), 12, WHITE, -1, cv2.LINE_AA)
            elif kind == 'shadow':
                cv2.ellipse(img, (cx, yy + 12), (10, 5), 0, 0, 360, (0, 0, 0), -1, cv2.LINE_AA)
                cv2.line(img, (cx, yy + 12), (cx, yy - 6), AIR, 3); cv2.circle(img, (cx, yy - 8), 9, WHITE, -1, cv2.LINE_AA)
                cv2.circle(img, (cx, yy - 8), 9, AIR, 3, cv2.LINE_AA)
            elif kind == 'zone':
                ov = img.copy(); cv2.rectangle(ov, (cx - 14, yy - 12), (cx + 14, yy + 12), col, -1)
                cv2.addWeighted(ov, 0.35, img, 0.65, 0, img); cv2.rectangle(img, (cx - 14, yy - 12), (cx + 14, yy + 12), col, 2)
            else:
                cv2.rectangle(img, (cx - 14, yy - 12), (cx + 14, yy + 12), tuple(int(v * 0.38) for v in GRASS_A), -1)
            items.append((lab, (cx - 30, yy), 23, WHITE, False, 'rm'))
        # height graph under the pitch
        gy0, gy1 = self.oy + self.ph + 40, VH - 30; gx0, gx1 = self.ox, PW - 28
        t0, t1 = self.curve[0][0], self.curve[-1][0]; hmax = 8.0
        gx = lambda tt: int(gx0 + (tt - t0) / (t1 - t0) * (gx1 - gx0))
        gy = lambda hh: int(gy1 - min(hh, hmax) / hmax * (gy1 - gy0 - 30))
        cv2.line(img, (gx0, gy1), (gx1, gy1), (120, 120, 120), 2)
        pts = np.array([(gx(tt), gy(hh)) for tt, hh in self.curve], np.int32)
        cv2.polylines(img, [pts], False, (140, 140, 140), 2, cv2.LINE_AA)
        done = pts[[tt <= t for tt, _ in self.curve]]
        if len(done) > 1:
            cv2.polylines(img, [done], False, AIR, 4, cv2.LINE_AA)
        cv2.line(img, (gx(t), gy0 + 24), (gx(t), gy1), WHITE, 2)
        items += [('גובה הכדור לאורך הקטע, במטרים', (gx1, gy0 + 6), 22, (200, 200, 200), False, 'rm'),
                  ('8', (gx0 - 4, gy(8)), 18, (160, 160, 160), False, 'rm'), ('0', (gx0 - 4, gy1), 18, (160, 160, 160), False, 'rm')]
        texts(img, items)


# ------------------------------------------------------------------ render
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True)
    ap.add_argument('--slow', type=float, default=1.0, help='2 = half speed')
    ap.add_argument('--height', type=int, default=1080)
    ap.add_argument('--still', type=float, default=None, help='only write one picture at this video time (s)')
    a = ap.parse_args()

    ball = Ball()
    d = ae.load(DET); d = dict(d, frames=[f for f in d['frames'] if 920 < f['t'] < 945])
    tr = dac.Track(d)
    t_start = ball.ts[0]
    mm = MiniMap('B', [(r['t'], r['h']) for r in ball.rows])
    full = (VW + PW, VH)
    size = (int(round(full[0] * a.height / VH / 2)) * 2, a.height)

    def frame(img720, t):
        img = cv2.resize(img720, (VW, VH), interpolation=cv2.INTER_CUBIC)
        st = state(tr, ball, t)
        out = np.hstack([draw_video(img, st, t), mm.draw(st, t)])
        return cv2.resize(out, size, interpolation=cv2.INTER_AREA)

    if a.still is not None:
        r = subprocess.run(['ffmpeg', '-loglevel', 'error', '-ss', f'{a.still - t_start:.3f}', '-i', RAW, '-frames:v', '1',
                            '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'], capture_output=True)
        cv2.imwrite(a.out, frame(np.frombuffer(r.stdout, np.uint8).reshape(720, 1280, 3).copy(), a.still))
        return

    rd = subprocess.Popen(['ffmpeg', '-loglevel', 'error', '-i', RAW, '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'],
                          stdout=subprocess.PIPE)
    wr = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
                           '-s', f'{size[0]}x{size[1]}', '-r', f'{FPS / a.slow:.5f}', '-i', '-', '-c:v', 'libx264',
                           '-preset', 'slow', '-crf', '21', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', a.out],
                          stdin=subprocess.PIPE)
    k = 0
    while True:
        buf = rd.stdout.read(1280 * 720 * 3)
        if len(buf) < 1280 * 720 * 3:
            break
        img = np.frombuffer(buf, np.uint8).reshape(720, 1280, 3).copy()
        wr.stdin.write(frame(img, t_start + k / FPS).tobytes()); k += 1
    rd.wait(); wr.stdin.close(); wr.wait()
    print(a.out, k, 'frames')


if __name__ == '__main__':
    main()
