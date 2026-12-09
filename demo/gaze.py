"""Where each player is looking, estimated from body pose (not face recognition: a face here is ~8 pixels).

A pose model (YOLO11 pose, 17 COCO keypoints) runs on an enlarged crop of every tracked player on every
frame (at full frame the players are too small for it). From the keypoints we build a direction in the camera's terms:
  front  : towards the camera (+) or away (-), from the order of the shoulders and how visible the face is;
  side   : towards image right (+) or left (-), from the nose against the ears, or which ear shows.
That direction is turned into a direction on the pitch at the player's feet (via the frame's homography),
then smoothed per player over time. A player with no usable keypoints keeps the last direction briefly.
"""
import math

import numpy as np

KP = 0.3            # keypoint confidence needed
HOLD = 12           # frames a direction is kept without a new reading
ALPHA = 0.3         # smoothing (exponential, on unit vectors)
WATCH_DEG = 35      # within this of the ball direction counts as "looking at the ball"


def camera_dir(kp, box):
    """(side, front) from 17 keypoints (x, y, conf) in image pixels, or None."""
    bw = max(box[2] - box[0], 1.0)
    c = kp[:, 2]; x = kp[:, 0]
    fronts = []
    if c[5] > KP and c[6] > KP:                                  # person's left shoulder on image right: facing us
        fronts.append(float(np.clip((x[5] - x[6]) / (0.25 * bw), -1, 1)))
    face = (c[0] + 0.5 * (c[1] + c[2])) / 2
    fronts.append(float(np.clip(2 * face - 1, -1, 1)))
    front = 0.6 * fronts[0] + 0.4 * fronts[1] if len(fronts) == 2 else fronts[0]
    ears = [i for i in (3, 4) if c[i] > KP]
    if c[0] > 0.4:
        if ears:
            mid = float(np.mean([x[i] for i in ears])) if len(ears) == 2 else None
        else:
            mid = None
        if mid is None and c[5] > KP and c[6] > KP:
            mid = (x[5] + x[6]) / 2
        side = float(np.clip((x[0] - mid) / (0.15 * bw), -1, 1)) if mid is not None else 0.0
    else:
        side = float(np.clip((c[4] - c[3]) * 1.5, -1, 1))       # the visible ear is the side turned to us
    if math.hypot(side, front) < 0.3:
        return None
    return side, front


def to_pitch(W2I, foot, side, front):
    """A camera-terms direction at the feet as a unit vector on the pitch (du, dd)."""
    I2W = np.linalg.inv(W2I)
    g = lambda p: (I2W @ np.array([p[0], p[1], 1.0]))[:2] / (I2W @ np.array([p[0], p[1], 1.0]))[2]
    f0 = g(foot)
    r = g((foot[0] + 12, foot[1])) - f0; r /= max(np.linalg.norm(r), 1e-9)       # image right, on the ground
    cdir = g((foot[0], foot[1] + 12)) - f0; cdir /= max(np.linalg.norm(cdir), 1e-9)   # towards the camera
    v = side * r + front * cdir
    n = np.linalg.norm(v)
    return None if n < 1e-6 else v / n


def build(pose, per, state_at, t_start, fps, place):
    """pose: per frame {tid: (box, keypoints)} in 1920 coordinates (pose run on a crop of each tracked player).
    Returns per frame {tid: (du, dd)}: smoothed directions on the pitch."""
    out, sm, last = [], {}, {}
    for k, per_k in enumerate(per):
        st = state_at(t_start + k / fps)
        pk = pose[k] if k < len(pose) else {}
        if st is not None:
            for tid, tm, u, d, box, seen in place(per_k, st['W2I'], True):
                if not seen or tid not in pk:
                    continue
                pbox, kp = pk[tid]
                cd = camera_dir(kp, pbox)
                if cd is None:
                    continue
                v = to_pitch(st['W2I'], ((box[0] + box[2]) / 2, box[3]), *cd)
                if v is None:
                    continue
                p = sm.get(tid)
                if p is not None and k - last[tid] <= HOLD:
                    v = (1 - ALPHA) * p + ALPHA * v; v /= max(np.linalg.norm(v), 1e-9)
                sm[tid] = v; last[tid] = k
        out.append({tid: (float(v[0]), float(v[1])) for tid, v in sm.items() if k - last[tid] <= HOLD})
    return out


def watching(players, gaze_k, ball):
    """Per team: (players looking at the ball, players with a known direction)."""
    res = {'red': [0, 0], 'green': [0, 0]}
    if ball is None:
        return res
    for tid, tm, u, d, *_ in players:
        if tm not in res or tid not in gaze_k:
            continue
        bu, bd = ball[0] - u, ball[1] - d
        if math.hypot(bu, bd) < 1.0:
            continue
        gu, gd = gaze_k[tid]
        ang = abs(math.degrees(math.atan2(gu * bd - gd * bu, gu * bu + gd * bd)))
        res[tm][1] += 1
        res[tm][0] += ang < WATCH_DEG
    return res


TARGETS = ['ball', 'rival', 'mate', 'goal', 'away']
TARGET_HE = {'ball': 'הכדור', 'rival': 'יריב', 'mate': 'חבר לקבוצה', 'goal': 'השער', 'away': 'שטח ריק'}
NEAR_DEG, NEAR_M = 20, 20.0


def _ang(g, v):
    return abs(math.degrees(math.atan2(g[0] * v[1] - g[1] * v[0], g[0] * v[0] + g[1] * v[1])))


def targets(players, gaze_k, ball, goal=(0.0, 0.0)):
    """What each player looks at: {tid: 'ball' | 'rival' | 'mate' | 'goal' | 'away'}.
    The ball first (within WATCH_DEG), then the nearest player in the cone, then the goal, else empty space."""
    out = {}
    for tid, tm, u, d, *_ in players:
        if tm not in ('red', 'green') or tid not in gaze_k:
            continue
        g = gaze_k[tid]
        if ball is not None and math.hypot(ball[0] - u, ball[1] - d) > 1.0 and _ang(g, (ball[0] - u, ball[1] - d)) < WATCH_DEG:
            out[tid] = 'ball'; continue
        best = None
        for tid2, tm2, u2, d2, *_ in players:
            if tid2 == tid or tm2 not in ('red', 'green'):
                continue
            dist = math.hypot(u2 - u, d2 - d)
            if 0.5 < dist < NEAR_M and _ang(g, (u2 - u, d2 - d)) < NEAR_DEG and (best is None or dist < best[0]):
                best = (dist, 'mate' if tm2 == tm else 'rival')
        if best:
            out[tid] = best[1]
        elif _ang(g, (goal[0] - u, goal[1] - d)) < 25:
            out[tid] = 'goal'
        else:
            out[tid] = 'away'
    return out
