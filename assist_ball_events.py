#!/usr/bin/env python3
"""Find every moment a player has the BALL inside an ASSIST ZONE (moving Veo camera).

Stage 1 (fast, no GPU needed): follow the camera at a few fps and keep only the stretches where
         an assist zone of goal A or goal B is in the picture  ->  segments.csv
Stage 2 (GPU recommended):    inside those stretches detect players + ball; an event is a ball that
         lies inside an assist zone with a player of a team within POSSESS_M metres of it
         ->  events.csv, events/<n>.jpg (snapshot), clips/<n>.mp4 (annotated clip: 2 s before ... 3 s after)

Re-uses the calibration and camera tracker of assist_zone_events.py.
"""
import argparse, collections, csv, math, os, time
import cv2, numpy as np
from assist_zone_events import (PitchMapper, zone_of, project, draw_zones, draw_pitch,
                                fmt_t, team_of, TEAM_BGR)

POSSESS_M = 1.8          # ball within this distance (m) of a player's feet = that player has it
MIN_HITS = 3             # analysed frames with player+ball in zone to confirm an event
END_GAP_S = 2.0          # event ends after this long without player+ball in zone (also merges short losses)
BALL_MAX_SPEED = 45      # m/s, to link ball detections over time
BALL_HOLD_S = 0.6        # keep the last ball position this long when the ball is not detected
PRE_S, POST_S, MAX_CLIP_S = 2.0, 3.0, 15.0


def pitch_box():
    """u / d range of the playing field in a goal's coordinates (+~0.5 m), to drop spare balls / people off the pitch."""
    return (-36.0, 34.8, -0.8, 60.0)


def on_pitch(u, d, pb):
    return pb[0] <= u <= pb[1] and pb[2] <= d <= pb[3]


def zone_visible(W2I, zones, w, h):
    """Fraction of each zone (sampled on a grid) that is inside the image."""
    out = {}
    for z, (u0, u1, d0, d1) in zones.items():
        g = np.array([(u, d) for u in np.linspace(u0, u1, 7) for d in np.linspace(d0, d1, 6)], np.float32)
        p = project(W2I, g)
        ok = np.isfinite(p).all(1) & (p[:, 0] >= 0) & (p[:, 0] < w) & (p[:, 1] >= 0) & (p[:, 1] < h)
        out[z] = ok.mean()
    return out


FOCUS_MAX_D = 32.0       # m: the centre of the picture (Veo follows the ball) must be this close to the goal line


def goal_in_view(views, mapper, w, h, min_visible, max_focus=FOCUS_MAX_D):
    """Goal whose assist zone is on screen AND where the camera is aimed (picture centre near that goal)."""
    best, bv = None, 0
    for g, (I2W, W2I) in views.items():
        vis = max(zone_visible(W2I, mapper.zones_of(g), w, h).values())
        u, d = project(I2W, [(w / 2, h * 0.55)])[0]
        if vis >= min_visible and np.isfinite(d) and -3 <= d <= max_focus and abs(u) <= 42 and vis > bv:
            best, bv = g, vis
    return best


# ------------------------------------------------------------------ stage 1
def find_segments(video, mapper, start, end, fps, min_visible, pad):
    cap = cv2.VideoCapture(video); vfps = cap.get(cv2.CAP_PROP_FPS) or 30
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); f0 = int(start * vfps); f1 = min(n, int(end * vfps)) if end else n
    step = max(1, round(vfps / fps)); cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    for v in mapper.goals.values():
        v['cam'].reanchor_every = 4
    mapper.reset()
    hits = []; fi = f0; t0 = time.time()
    while fi < f1:
        if not cap.grab():
            break
        if (fi - f0) % step:
            fi += 1; continue
        _, img = cap.retrieve(); t = fi / vfps; fi += 1
        goal = goal_in_view(mapper.update(img, []), mapper, img.shape[1], img.shape[0], min_visible)
        hits.append((t, goal))
        if len(hits) % 600 == 0:
            done = (fi - f0) / max(1, f1 - f0); el = time.time() - t0
            print(f"  stage1 [{fmt_t(t)}] {done:5.1%}  ETA {el / done * (1 - done) / 60:.0f} min", flush=True)
    # hits -> segments
    segs = []
    for t, g in hits:
        if g is None:
            continue
        if segs and segs[-1][2] == g and t - segs[-1][1] <= 2 * pad:
            segs[-1][1] = t
        else:
            segs.append([t, t, g])
    last = hits[-1][0] if hits else start
    return [(max(start, a - pad), min(last, b + pad), g) for a, b, g in segs if b - a >= 1.0]


# ------------------------------------------------------------------ stage 2
class BallTracker:
    def __init__(self):
        self.pos = None; self.t = None; self.px = None

    def update(self, t, cands):
        """cands: list of (u, d, conf, px, py). Returns (u, d, px, py, detected) or None."""
        best = None
        if cands:
            if self.pos is not None:
                dt = max(t - self.t, 1e-3)
                ok = [c for c in cands if math.hypot(c[0] - self.pos[0], c[1] - self.pos[1]) <= BALL_MAX_SPEED * dt + 2]
                if ok:
                    best = min(ok, key=lambda c: math.hypot(c[0] - self.pos[0], c[1] - self.pos[1]) - 3 * c[2])
            if best is None and (self.pos is None or t - self.t > BALL_HOLD_S):
                best = max(cands, key=lambda c: c[2])
        if best is not None:
            self.pos = (best[0], best[1]); self.t = t; self.px = (best[3], best[4])
            return (*self.pos, *self.px, True)
        if self.pos is not None and t - self.t <= BALL_HOLD_S:
            return (*self.pos, *self.px, False)
        self.pos = None
        return None


def annotate(img, W2I, zones, players, ball, trail, holder):
    vis = draw_zones(img.copy(), W2I, zones, {holder[1]: [1]} if holder else {})
    for (x1, y1, x2, y2), tid, team in players:
        if holder and tid == holder[0]:
            cv2.rectangle(vis, (x1 - 4, y1 - 4), (x2 + 4, y2 + 4), (0, 255, 255), 3)
        elif team != 'other':
            cv2.ellipse(vis, ((x1 + x2) // 2, y2), ((x2 - x1) // 2 + 4, 6), 0, 0, 360, TEAM_BGR[team], 2)
    pts = [p for p in trail if p is not None]
    for a, b in zip(pts, pts[1:]):
        cv2.line(vis, a, b, (255, 255, 255), 2, cv2.LINE_AA)
    if ball:
        cv2.circle(vis, (int(ball[2]), int(ball[3])), 14, (255, 255, 255) if ball[4] else (160, 160, 160), 3)
    return vis


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('video')
    ap.add_argument('--out', default='ball_out')
    ap.add_argument('--start', type=float, default=0); ap.add_argument('--end', type=float, default=None)
    ap.add_argument('--scan-fps', type=float, default=3, help='stage 1 fps')
    ap.add_argument('--min-visible', type=float, default=0.35, help='part of a zone that must be on screen')
    ap.add_argument('--fps', type=float, default=10, help='stage 2 fps')
    ap.add_argument('--model', default='yolo11m.pt'); ap.add_argument('--imgsz', type=int, default=1920)
    ap.add_argument('--skip-stage1', action='store_true', help='analyse the whole range in stage 2')
    a = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    mapper = PitchMapper(here); pb = pitch_box()
    print('calibrated goals:', ', '.join(mapper.goals), flush=True)
    for d in ('events', 'clips'):
        os.makedirs(os.path.join(a.out, d), exist_ok=True)
    cap = cv2.VideoCapture(a.video); vfps = cap.get(cv2.CAP_PROP_FPS) or 30
    dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / vfps
    end = min(a.end or dur, dur)

    # ---------------- stage 1
    if a.skip_stage1:
        segs = [(a.start, end, g) for g in mapper.goals]
    else:
        print('STAGE 1: finding the stretches where the camera shows an assist zone ...', flush=True)
        segs = find_segments(a.video, mapper, a.start, end, a.scan_fps, a.min_visible, pad=PRE_S + 1)
    with open(os.path.join(a.out, 'segments.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['start', 'end', 'goal', 'start_s', 'end_s'])
        for s0, s1, g in segs:
            w.writerow([fmt_t(s0), fmt_t(s1), g, round(s0, 1), round(s1, 1)])
    tot = sum(s1 - s0 for s0, s1, _ in segs)
    print(f'  {len(segs)} segments, {tot / 60:.1f} of {(end - a.start) / 60:.1f} min to analyse', flush=True)

    # ---------------- stage 2
    import torch
    from ultralytics import YOLO
    print('STAGE 2: players + ball.  GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE (slow)', flush=True)
    model = YOLO(a.model)
    events = []; t_run = time.time(); done_s = 0
    evf = open(os.path.join(a.out, 'events.csv'), 'w', newline='', encoding='utf-8')
    ew = csv.writer(evf)
    ew.writerow(['n', 'start', 'end', 'start_s', 'end_s', 'zone', 'team', 'track_id', 'ball_u_m', 'ball_d_m', 'snapshot', 'clip'])
    step = max(1, round(vfps / a.fps)); afps = vfps / step

    for s0, s1, g in segs:
        model.predictor = None                         # fresh tracker per segment
        mapper.reset(); ball_tr = BallTracker(); zones = mapper.zones_of(g)
        for v in mapper.goals.values():
            v['cam'].reanchor_every = 10
        team_votes = collections.defaultdict(collections.Counter)
        buf = collections.deque(maxlen=int(PRE_S * afps) + 1)
        trail = collections.deque(maxlen=int(1.5 * afps))
        cur = None                                     # running event
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(s0 * vfps)); fi = int(s0 * vfps); f_end = int(s1 * vfps)
        while fi < f_end:
            if not cap.grab():
                break
            if fi % step:
                fi += 1; continue
            _, img = cap.retrieve(); t = fi / vfps; fi += 1
            r = model.track(img, classes=[0, 32], imgsz=a.imgsz, conf=0.08, iou=0.5, tracker='bytetrack.yaml',
                            persist=True, verbose=False)[0]
            bx = r.boxes.xyxy.cpu().numpy(); cl = r.boxes.cls.cpu().numpy().astype(int); cf = r.boxes.conf.cpu().numpy()
            ids = r.boxes.id.cpu().numpy().astype(int) if r.boxes.id is not None else np.full(len(bx), -1)
            pmask = (cl == 0) & (cf >= 0.15)
            views = mapper.update(img, bx[pmask])
            if g not in views:
                buf.append(None); continue
            I2W, W2I = views[g]
            players = []; feet = []
            for b, tid in zip(bx[pmask], ids[pmask]):
                u, d = project(I2W, [((b[0] + b[2]) / 2, b[3])])[0]
                if tid < 0 or not on_pitch(u, d, pb):
                    continue
                if sum(team_votes[tid].values()) < 15:
                    team_votes[tid][team_of(img, b)] += 1
                team = team_votes[tid].most_common(1)[0][0]
                players.append((tuple(b.astype(int)), tid, team)); feet.append((u, d, tid, team))
            cands = []
            for b, c in zip(bx[cl == 32], cf[cl == 32]):
                px, py = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
                u, d = project(I2W, [(px, b[3])])[0]
                if on_pitch(u, d, pb):
                    cands.append((u, d, float(c), px, py))
            ball = ball_tr.update(t, cands)
            trail.append((int(ball[2]), int(ball[3])) if ball and ball[4] else None)
            holder = None
            if ball:
                bz = zone_of(ball[0], ball[1], zones, -0.5)
                if bz:
                    near = [(math.hypot(u - ball[0], d - ball[1]), tid, team) for u, d, tid, team in feet if team != 'other']
                    if near:
                        dist, tid, team = min(near)
                        if dist <= POSSESS_M:
                            holder = (tid, bz, team)
            vis = annotate(img, W2I, zones, players, ball, trail, holder)
            cv2.putText(vis, fmt_t(t), (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 5)
            cv2.putText(vis, fmt_t(t), (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)

            # ---- event state machine
            if holder:
                tid, z, team = holder
                if cur and cur['zone'] == z and cur['team'] == team and t - cur['last'] <= END_GAP_S:
                    cur['last'] = t; cur['hits'] += 1
                elif cur is None or not cur['confirmed']:
                    if True:
                        cur = dict(start=t, last=t, zone=z, team=team, tid=tid, hits=1, ball=ball[:2],
                                   snap=vis.copy(), writer=None, pre=list(buf), confirmed=False)
                if not cur['confirmed'] and cur['hits'] >= MIN_HITS:
                    cur['confirmed'] = True; n = len(events) + 1
                    name = f"{n:04d}_{fmt_t(cur['start']).replace(':', '-')}_{z}_{team}"
                    cur['name'] = name
                    cv2.imwrite(os.path.join(a.out, 'events', name + '.jpg'), cur['snap'], [cv2.IMWRITE_JPEG_QUALITY, 85])
                    h, w_ = img.shape[:2]
                    cur['writer'] = cv2.VideoWriter(os.path.join(a.out, 'clips', name + '.mp4'),
                                                    cv2.VideoWriter_fourcc(*'mp4v'), afps, (w_, h))
                    for fr in cur['pre']:
                        if fr is not None:
                            cur['writer'].write(fr)
                    events.append(dict(n=n, _cur=cur, end_s=t))
                    print(f"EVENT #{n}: {fmt_t(cur['start'])}  {team:5s} with ball in {z}", flush=True)
            if cur and cur.get('writer'):
                cur['writer'].write(vis)
                ev = [e for e in events if e['_cur'] is cur][0]; ev['end_s'] = cur['last']
                if t - cur['last'] > POST_S or t - cur['start'] > MAX_CLIP_S:
                    cur['writer'].release(); cur['writer'] = None; cur = None
            elif cur and not cur['confirmed'] and t - cur['last'] > END_GAP_S:
                cur = None
            buf.append(vis)
        if cur and cur.get('writer'):
            cur['writer'].release()
        done_s += s1 - s0; el = time.time() - t_run
        print(f"  segment {fmt_t(s0)}-{fmt_t(s1)} done  ({done_s / tot:5.1%}, ETA {el / max(done_s, 1e-6) * (tot - done_s) / 60:.0f} min)", flush=True)

    for e in events:
        c = e['_cur']
        ew.writerow([e['n'], fmt_t(c['start']), fmt_t(e['end_s']), round(c['start'], 2), round(e['end_s'], 2), c['zone'],
                     c['team'], int(c['tid']), round(float(c['ball'][0]), 1), round(float(c['ball'][1]), 1),
                     f"events/{c['name']}.jpg", f"clips/{c['name']}.mp4"])
    evf.close()
    print(f"\nDone. {len(events)} events -> {os.path.join(a.out, 'events.csv')}")
    print(collections.Counter((e['_cur']['zone'], e['_cur']['team']) for e in events))


if __name__ == '__main__':
    main()
