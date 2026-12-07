"""Ball tracker v2 for the assist-zone analysis: follow the ball in the IMAGE, not on the ground.

Why: analyze_events.build() turns every ball detection into metres on the pitch as if the ball lay on the grass,
then drops everything that lands outside the pitch.  A ball in the air lands far outside, so good detections of
high balls are thrown away and the gap is filled with a line along the ground.

What changes (everything else is the repo's own code and settings):
  1. Continuity is measured in pixels of the goal's calibration frame.  The Veo camera is fixed and only pans
     digitally, so  ref_pixel = H_ref(world->image) * I2W_frame(image->world) * pixel  holds for every point in
     the picture, on the ground or in the air.
  2. A detection whose ground projection is outside the pitch is no longer dropped; it only gets a smaller
     reward, so a ball on the pitch still wins when both exist.
  3. Objects that stay at the same place in the calibration frame (spare balls, signs) are removed there.
  4. Gaps are filled in calibration-frame pixels and mapped back to the frame.

Same Viterbi (ball_track.track), same gap length, same jump cost.  Speeds are in px/s instead of m/s.
"""
import bisect
import math

import cv2
import numpy as np

import analyze_events as ae
import ball_track
from assist_zone_events import project

PX_PER_M = 30.0                      # rough scale of the calibration frames near the box
MAX_SPEED_PX = 50.0 * PX_PER_M       # px/s in the calibration frame
SPEED_COST_PX = ball_track.SPEED_COST / PX_PER_M
OUT_PENALTY = 0.3                    # reward taken from a detection whose ground projection is off the pitch
STATIC_PX = 12.0                     # 'same place' in the calibration frame
PITCH = (-36.0, 34.8, -0.8, 60.0)


def _reward(c):
    """c = (rx, ry, conf, cx, cy, near_m, inside)."""
    return 0.6 + 2.0 * c[2] + (0.4 if c[5] <= ball_track.NEAR_M else 0.0) - (0.0 if c[6] else OUT_PENALTY)


def build(st, goal, Href):
    """Per frame of the stretch: None or (px, py, detected) in that frame's own pixels."""
    ts = [f['t'] for f in st]
    Ms, all_c, feet = [], [], []
    for f in st:
        I2W = f['views'].get(goal)
        if I2W is None:
            Ms.append(None); all_c.append([]); feet.append([]); continue
        M = Href @ I2W; Ms.append(M)
        pl = []
        if f['persons']:
            w = project(I2W, [((p[0] + p[2]) / 2, p[3]) for p in f['persons']])
            pl = [(float(u), float(d)) for p, (u, d) in zip(f['persons'], w) if p[4] >= 0]
        feet.append(pl)
        cs = []
        if f['balls']:
            g = project(I2W, [((b[0] + b[2]) / 2, b[3]) for b in f['balls']])
            r = project(M, [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for b in f['balls']])
            for b, (u, d), (rx, ry) in zip(f['balls'], g, r):
                cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
                inside = PITCH[0] <= u <= PITCH[1] and PITCH[2] <= d <= PITCH[3]
                on_body = any(p[0] <= cx <= p[2] and p[1] <= cy <= p[1] + 0.75 * (p[3] - p[1]) for p in f['persons'])
                spot = inside and math.hypot(u, d - 11.0) <= 0.8 and b[4] < ae.BODY_CONF
                if (on_body and b[4] < ae.BODY_CONF) or spot or not np.isfinite(rx):
                    continue
                near = min([math.hypot(u - p[0], d - p[1]) for p in pl] or [99]) if inside else 99
                cs.append((float(rx), float(ry), float(b[4]), float(cx), float(cy), near, inside))
        all_c.append(cs)

    def is_static(k, c):
        j0 = bisect.bisect_left(ts, ts[k] - ae.STATIC_S); j1 = bisect.bisect_right(ts, ts[k] + ae.STATIC_S)
        if ts[j1 - 1] - ts[j0] < 1.5 * ae.STATIC_S:
            return False
        hit = sum(1 for j in range(j0, j1)
                  if any(abs(o[0] - c[0]) <= STATIC_PX and abs(o[1] - c[1]) <= STATIC_PX for o in all_c[j]))
        return hit >= ae.STATIC_FRAC * (j1 - j0)

    cands = [[c for c in cs if not is_static(k, c)] for k, cs in enumerate(all_c)]
    old = ball_track.MAX_SPEED, ball_track.SPEED_COST, ball_track.reward
    ball_track.MAX_SPEED, ball_track.SPEED_COST, ball_track.reward = MAX_SPEED_PX, SPEED_COST_PX, _reward
    try:
        res = ball_track.track(ts, cands)
    finally:
        ball_track.MAX_SPEED, ball_track.SPEED_COST, ball_track.reward = old
    out = []; last = None
    for k, b in enumerate(res):
        if Ms[k] is None:
            out.append(None); continue
        if b:
            if b[4]:
                px, py = b[2], b[3]
            else:                                    # filled in calibration pixels -> this frame's pixels
                (px, py), = project(np.linalg.inv(Ms[k]), [(b[0], b[1])])
            last = (b[0], b[1], ts[k]); out.append((float(px), float(py), bool(b[4])))
        elif last and ts[k] - last[2] <= ae.BALL_HOLD_S:
            (px, py), = project(np.linalg.inv(Ms[k]), [(last[0], last[1])])
            out.append((float(px), float(py), False))
        else:
            out.append(None)
    return out
