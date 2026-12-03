"""Top-down tactical view of one goal's half: where every detected player stands, the ball, the assist zones.

Coordinates are the goal's own metres (assist_zone_events): u along the goal line (0 = goal centre, + = camera side),
d from the goal line into the field.  The panel is drawn as the camera sees the pitch: camera side at the bottom,
goal B on the left, goal A on the right.  Only players the camera sees can be drawn: the part of the half outside
the camera view is shaded.
"""
import cv2, numpy as np
from assist_zone_events import TEAM_BGR, zone_of

U0, U1 = -36.0, 36.0          # touchline to touchline (+ margin)
D0, D1 = -2.0, 44.0           # behind the goal line .. ~ 44 m out
FONT = cv2.FONT_HERSHEY_SIMPLEX
GRASS, GRASS_DARK, LINE = (60, 120, 50), (35, 60, 30), (235, 235, 235)
BOX = (20.16, 16.5); SIX = (9.16, 5.5); GOAL = 3.66


class Panel:
    def __init__(self, width=600, height=1080, top=80, bottom=230):
        self.W, self.H = width, height
        self.s = min((height - top - bottom) / (U1 - U0), (width - 40) / (D1 - D0))
        self.top = top + ((height - top - bottom) - (U1 - U0) * self.s) / 2
        self.left = (width - (D1 - D0) * self.s) / 2
        # map pixel grid (for the camera-view shading), in world metres per goal side
        ys, xs = np.mgrid[0:height:6, 0:width:6]
        self.grid = (xs.ravel(), ys.ravel())

    def px(self, u, d, goal):
        y = self.top + (u - U0) * self.s
        x = self.left + ((d - D0) if goal == 'B' else (D1 - d)) * self.s
        return int(round(x)), int(round(y))

    def world(self, x, y, goal):
        u = (y - self.top) / self.s + U0
        k = (x - self.left) / self.s
        d = k + D0 if goal == 'B' else D1 - k
        return u, d

    def pitch(self, img, goal, zones, inside):
        def ln(a, b, th=2):
            cv2.line(img, self.px(*a, goal), self.px(*b, goal), LINE, th, cv2.LINE_AA)
        p0, p1 = self.px(U0, D0, goal), self.px(U1, D1, goal)
        cv2.rectangle(img, (min(p0[0], p1[0]), p0[1]), (max(p0[0], p1[0]), p1[1]), GRASS, -1)
        for name, (u0, u1, d0, d1) in zones.items():
            pts = np.array([self.px(u0, d0, goal), self.px(u1, d0, goal), self.px(u1, d1, goal), self.px(u0, d1, goal)])
            ov = img.copy()
            cv2.fillPoly(ov, [pts], (0, 200, 255) if name in inside else (40, 80, 200))
            cv2.addWeighted(ov, .35, img, .65, 0, img)
            cv2.polylines(img, [pts], True, (0, 220, 255) if name in inside else (40, 90, 230), 2, cv2.LINE_AA)
        ln((-34, 0), (34, 0)); ln((-34, 0), (-34, D1)); ln((34, 0), (34, D1))
        for hw, dep in (BOX, SIX):
            ln((-hw, 0), (-hw, dep)); ln((-hw, dep), (hw, dep)); ln((hw, dep), (hw, 0))
        cv2.circle(img, self.px(0, 11, goal), 3, LINE, -1)
        arc = [(9.15 * np.sin(a), 11 + 9.15 * np.cos(a)) for a in np.linspace(-0.93, 0.93, 30)]
        for a, b in zip(arc, arc[1:]):
            ln(a, b)
        ln((-GOAL, 0), (-GOAL, -1.5), 4); ln((-GOAL, -1.5), (GOAL, -1.5), 4); ln((GOAL, -1.5), (GOAL, 0), 4)

    def shade(self, img, goal, W2I, size=(1920, 1080)):
        """Darken the part of the half the camera does not see."""
        xs, ys = self.grid
        u, d = self.world(xs.astype(float), ys.astype(float), goal)
        p = W2I @ np.vstack([u, d, np.ones_like(u)])
        ok = p[2] > 1e-6
        ix, iy = p[0] / np.where(ok, p[2], 1), p[1] / np.where(ok, p[2], 1)
        vis = ok & (ix >= 0) & (ix < size[0]) & (iy >= 0) & (iy < size[1])
        mask = np.zeros((self.H, self.W), np.uint8)
        for x, y, v in zip(xs, ys, vis):
            if not v:
                mask[y:y + 6, x:x + 6] = 1
        on_pitch = np.zeros_like(mask)
        p0, p1 = self.px(U0, D0, goal), self.px(U1, D1, goal)
        on_pitch[p0[1]:p1[1], min(p0[0], p1[0]):max(p0[0], p1[0])] = 1
        m = (mask & on_pitch).astype(bool)
        img[m] = (img[m] * 0.35).astype(np.uint8)

    def draw(self, st, title=''):
        img = np.full((self.H, self.W, 3), 25, np.uint8)
        cv2.putText(img, 'TACTICAL VIEW (top-down)', (16, 36), FONT, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
        if title:
            cv2.putText(img, title, (16, 66), FONT, 0.65, (200, 200, 200), 1, cv2.LINE_AA)
        if st is None:
            cv2.putText(img, 'no camera calibration here', (16, 120), FONT, 0.7, (180, 180, 180), 2, cv2.LINE_AA)
            return img
        g, zones = st['goal'], st['zones']
        inside = {z for z in (zone_of(p[2], p[3], zones) for p in st['players'] if p[1] != 'other') if z}
        self.pitch(img, g, zones, inside)
        self.shade(img, g, st['W2I'])
        trail = [self.px(u, d, g) for u, d in st['trail_w']]
        for a, b in zip(trail, trail[1:]):
            cv2.line(img, a, b, (255, 255, 255), 2, cv2.LINE_AA)
        for tid, tm, u, d, _ in sorted(st['players'], key=lambda p: p[1] == 'red'):
            if not (U0 <= u <= U1 and D0 <= d <= D1):
                continue
            c = self.px(u, d, g)
            cv2.circle(img, c, 10, TEAM_BGR[tm], -1, cv2.LINE_AA)
            cv2.circle(img, c, 10, (0, 0, 0), 1, cv2.LINE_AA)
            if tid == st['holder']:
                cv2.circle(img, c, 15, (0, 255, 255), 3, cv2.LINE_AA)
        if st['ball'] and U0 <= st['ball'][0] <= U1 and D0 <= st['ball'][1] <= D1:
            c = self.px(st['ball'][0], st['ball'][1], g)
            cv2.circle(img, c, 6, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(img, c, 6, (0, 0, 0), 1, cv2.LINE_AA)
        # numbers
        y = self.H - 200
        for line in counts_text(counts(st)):
            cv2.putText(img, line, (16, y), FONT, 0.68, (255, 255, 255), 2, cv2.LINE_AA); y += 32
        cv2.putText(img, 'shaded = outside the camera view (players there are not seen)', (16, self.H - 18), FONT, 0.5,
                    (170, 170, 170), 1, cv2.LINE_AA)
        return img


def counts(st):
    """How many visible red / green players are where (goalkeepers / referee = 'other' are not counted)."""
    zones = st['zones']; ball = st['ball']
    c = {}
    for tm in ('red', 'green'):
        ps = [p for p in st['players'] if p[1] == tm]
        c[f'{tm}_visible'] = len(ps)
        c[f'{tm}_in_box'] = sum(abs(p[2]) <= BOX[0] and 0 <= p[3] <= BOX[1] for p in ps)
        c[f'{tm}_in_zones'] = sum(bool(zone_of(p[2], p[3], zones)) for p in ps)
        c[f'{tm}_goal_side_of_ball'] = sum(p[3] < ball[1] for p in ps) if ball else ''
    c['ball_u'], c['ball_d'] = (round(ball[0], 1), round(ball[1], 1)) if ball else ('', '')
    return c


def counts_text(c):
    out = [f"seen:          red {c['red_visible']:2d}   green {c['green_visible']:2d}",
           f"in the box:    red {c['red_in_box']:2d}   green {c['green_in_box']:2d}",
           f"in the zones:  red {c['red_in_zones']:2d}   green {c['green_in_zones']:2d}"]
    if c['ball_d'] != '':
        out.append(f"nearer goal than ball: red {c['red_goal_side_of_ball']}  green {c['green_goal_side_of_ball']}")
    return out
