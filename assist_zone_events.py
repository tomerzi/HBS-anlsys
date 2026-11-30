#!/usr/bin/env python3
"""Detect the moment players enter the ASSIST ZONES in a moving-camera (Veo) football video.

Pipeline per processed frame:
  1. Camera tracking  – the Veo camera stands still and only pans/zooms virtually, so every frame is
     related to a calibrated reference frame by a homography.  Frame-to-frame optical flow on the
     static background + regular re-anchoring (SIFT) to a growing bank of keyframes keeps the
     pitch mapping exact while the camera moves, without drift.
  2. Players          – YOLO person detection + ByteTrack IDs, team from shirt colour.
  3. Zones            – each player's feet are mapped to pitch metres; an entry is reported the
     first frame a player is inside a zone (confirmed after MIN_FRAMES consecutive frames).

Outputs (in --out):  events.csv, events/<n>_<time>.jpg (snapshot of each entry), optional
annotated video (--video-out), calib_check/*.jpg (pitch drawn over frames for a visual check).

Pitch coordinates (metres): u = along goal line, 0 = centre of goal A, + toward the camera side;
d = distance from goal line A into the field.  Goal A = the goal in calib/ref_frame.png.
"""
import argparse, csv, collections, math, os, time
import cv2, numpy as np

# ------------------------------------------------------------------ configuration
X_IN, X_OUT, DEPTH = 9.16, 29.0, 21.5          # zone: from 6-yd box edge to 5 m from touchline, 21.5 m deep
MIN_FRAMES = 3                                  # consecutive processed frames inside to confirm an entry
MARGIN = 0.75                                   # m: enter = 0.75 m inside the line, exit = 0.75 m outside (no jitter)
REENTRY_S = 3.0                                 # same player leaving and re-entering within 3 s = same entry
MEMORY_S = 4.0                                  # new track ID where a teammate just vanished = same player
REANCHOR_EVERY = 10                             # processed frames between SIFT re-anchoring
SMALL = 0.5                                     # scale for camera tracking
TEAMS = {  # HSV ranges of the shirts (OpenCV H 0-179).  Adjust per match.
    'red':   [((0, 90, 60), (10, 255, 255)), ((165, 90, 60), (179, 255, 255))],
    'green': [((35, 70, 60), (90, 255, 255))],
}
TEAM_BGR = {'red': (60, 60, 235), 'green': (80, 200, 60), 'other': (200, 200, 200)}


def make_zones(goal):
    """Zones of one goal in that goal's own pitch coordinates (u along its goal line, + = camera side;
    d = metres from its goal line into the field)."""
    return {f'{goal}-far': (-X_OUT, -X_IN, 0, DEPTH), f'{goal}-near': (X_IN, X_OUT, 0, DEPTH)}


def zone_of(u, d, zones, margin=0.0):
    """margin > 0: must be that far inside; margin < 0: zone grown by |margin|."""
    for name, (u0, u1, d0, d1) in zones.items():
        if u0 + margin <= u <= u1 - margin and d0 + margin <= d <= d1 - margin:
            return name
    return None


# ------------------------------------------------------------------ camera tracking
S = np.diag([SMALL, SMALL, 1.0]); Si = np.linalg.inv(S)


class CameraTracker:
    """Keeps M = (full-res pixel of current frame) -> (full-res pixel of reference frame)."""

    def __init__(self, ref_img, reanchor_every=REANCHOR_EVERY, lost_retry=3):
        self.reanchor_every = reanchor_every; self.lost_retry = lost_retry
        self.sift = cv2.SIFT_create(2500)
        self.bf = cv2.BFMatcher()
        self.bank = []                     # keyframes: dict(kp, des, M, centre)
        self._add_key(self._small(ref_img), np.eye(3))
        self.M = None; self.prev = None; self.since = 0; self.lost = 0

    def _small(self, img):
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return cv2.resize(g, None, fx=SMALL, fy=SMALL, interpolation=cv2.INTER_AREA)

    def _mask(self, g, boxes):
        m = np.full(g.shape, 255, np.uint8)
        h, w = g.shape
        m[int(h * .8):, int(w * .82):] = 0                     # Veo logo
        for x1, y1, x2, y2 in boxes:                           # players move -> not background
            cv2.rectangle(m, (int(x1 * SMALL) - 4, int(y1 * SMALL) - 4), (int(x2 * SMALL) + 4, int(y2 * SMALL) + 4), 0, -1)
        return m

    def _centre(self, M, shape):
        h, w = shape
        return cv2.perspectiveTransform(np.float32([[[w / SMALL / 2, h / SMALL / 2]]]), M)[0, 0]

    def _add_key(self, g, M, mask=None):
        kp, des = self.sift.detectAndCompute(g, mask)
        if des is not None and len(kp) > 100:
            self.bank.append(dict(kp=kp, des=des, M=M.copy(), centre=self._centre(M, g.shape)))

    def _match(self, kp, des, key):
        mt = [m for m, n in self.bf.knnMatch(des, key['des'], k=2) if m.distance < 0.75 * n.distance]
        if len(mt) < 25:
            return None, 0
        a = np.float32([kp[m.queryIdx].pt for m in mt]); b = np.float32([key['kp'][m.trainIdx].pt for m in mt])
        H, inl = cv2.findHomography(a, b, cv2.RANSAC, 2.0)
        if H is None:
            return None, 0
        return Si @ H @ S, int(inl.sum())          # full-res cur -> full-res key

    def _reanchor(self, g, mask):
        kp, des = self.sift.detectAndCompute(g, mask)
        if des is None or len(kp) < 50:
            return False
        if self.M is not None:              # try nearest keyframes first
            c = self._centre(self.M, g.shape)
            order = sorted(self.bank, key=lambda k: np.hypot(*(k['centre'] - c)))[:4]
        else:                               # lost: try everything
            order = self.bank
        best = (None, 0, None)
        for key in order:
            H, n = self._match(kp, des, key)
            if n > best[1]:
                best = (H, n, key)
            if n >= 300:
                break
        H, n, key = best
        if n < 60:
            return False
        self.M = key['M'] @ H
        c = self._centre(self.M, g.shape)
        if min(np.hypot(*(k['centre'] - c)) for k in self.bank) > 250 or n < 150:
            self._add_key(g, self.M, mask)                     # extend coverage / adapt to light
        return True

    def update(self, img, boxes):
        """Returns M (frame -> ref pixels) or None if the camera position is unknown."""
        g = self._small(img); mask = self._mask(g, boxes)
        if self.M is None and self.lost % self.lost_retry:      # lost: only retry every few frames (cheap)
            self.lost += 1; self.prev = (g, mask); return None
        ok = False
        if self.M is not None and self.prev is not None:
            p0 = cv2.goodFeaturesToTrack(self.prev[0], 400, 0.01, 8, mask=self.prev[1])
            if p0 is not None and len(p0) > 40:
                p1, st, _ = cv2.calcOpticalFlowPyrLK(self.prev[0], g, p0, None, winSize=(21, 21), maxLevel=4)
                good = st.ravel() == 1
                if good.sum() > 40:
                    Hpc, inl = cv2.findHomography(p0[good], p1[good], cv2.RANSAC, 1.5)
                    if Hpc is not None and inl.sum() > 30:
                        self.M = self.M @ np.linalg.inv(Si @ Hpc @ S); ok = True
        self.since += 1
        if not ok or self.since >= self.reanchor_every:
            if self._reanchor(g, mask):
                ok = True; self.since = 0
        if not ok:
            self.M = None; self.lost += 1
        self.prev = (g, mask)
        return self.M


class PitchMapper:
    """One CameraTracker per calibrated goal (calib/ref_frame.png = goal A, calib/refB_frame.png = goal B).
    update() returns the goals whose calibration is valid for this frame: {goal: (I2W, W2I)}."""

    def __init__(self, here, reanchor_every=REANCHOR_EVERY):
        self.goals = {}
        for g, img_name, h_name in (('A', 'ref_frame.png', 'ref_H.npy'), ('B', 'refB_frame.png', 'refB_H.npy')):
            fi, fh = os.path.join(here, 'calib', img_name), os.path.join(here, 'calib', h_name)
            if os.path.exists(fi) and os.path.exists(fh):
                self.goals[g] = dict(cam=CameraTracker(cv2.imread(fi), reanchor_every), H=np.load(fh))
        self.zones = {}
        for g in self.goals:
            self.zones.update(make_zones(g))

    def update(self, img, boxes):
        out = {}
        for g, v in self.goals.items():
            M = v['cam'].update(img, boxes)
            if M is not None:
                I2W = np.linalg.inv(v['H']) @ M
                out[g] = (I2W, np.linalg.inv(I2W))
        return out

    def reset(self):
        for v in self.goals.values():
            v['cam'].M = None; v['cam'].prev = None; v['cam'].lost = 0

    def stats(self):
        return ' '.join(f"{g}:keys={v['cam'].bank.__len__()},lost={v['cam'].lost}" for g, v in self.goals.items())

    def zones_of(self, g):
        return {k: v for k, v in self.zones.items() if k.startswith(g + '-')}


def locate(views, mapper, pts, margin=0.0):
    """For image points -> list of (zone or None, goal, u, d). u, d in the coordinates of the goal used."""
    res = [(None, None, np.nan, np.nan)] * len(pts)
    for g, (I2W, _) in views.items():
        w = project(I2W, pts) if len(pts) else np.zeros((0, 2))
        zs = mapper.zones_of(g)
        for i, (u, d) in enumerate(w):
            z = zone_of(u, d, zs, margin)
            if res[i][0] is None and (z or res[i][1] is None):
                res[i] = (z, g, float(u), float(d))
    return res


def draw_views(img, views, mapper, occupied, pitch=False):
    for g, (_, W2I) in views.items():
        if pitch:
            draw_pitch(img, W2I)
        img = draw_zones(img, W2I, mapper.zones_of(g), occupied)
    return img


# ------------------------------------------------------------------ helpers
def team_of(img, box):
    x1, y1, x2, y2 = box.astype(int); h = y2 - y1; w = x2 - x1
    c = img[max(0, y1 + int(.15 * h)):y1 + int(.5 * h), max(0, x1 + int(.2 * w)):x2 - int(.2 * w)]
    if c.size == 0:
        return 'other'
    hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
    frac = {t: sum(cv2.inRange(hsv, lo, hi).astype(bool) for lo, hi in rs).astype(bool).mean() for t, rs in TEAMS.items()}
    t = max(frac, key=frac.get)
    return t if frac[t] >= 0.12 else 'other'


def project(Hw, pts):
    return cv2.perspectiveTransform(np.float32(pts).reshape(-1, 1, 2), Hw).reshape(-1, 2)


def zone_outline(name, zones, n=30):
    u0, u1, d0, d1 = zones[name]; poly = [(u0, d0), (u1, d0), (u1, d1), (u0, d1), (u0, d0)]
    out = []
    for p, q in zip(poly, poly[1:]):
        out += [(p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t) for t in np.linspace(0, 1, n, endpoint=False)]
    return np.float32(out)


def draw_zones(img, W2I, zones, occupied):
    h, w = img.shape[:2]; ov = img.copy()
    for z in zones:
        pts = project(W2I, zone_outline(z, zones))
        if not np.isfinite(pts).all() or np.abs(pts).max() > 20000:
            continue
        pts = pts.astype(np.int32)
        cv2.fillPoly(ov, [pts], (0, 170, 255) if occupied.get(z) else (40, 70, 200))
        cv2.polylines(img, [pts], True, (0, 220, 255) if occupied.get(z) else (40, 70, 220), 3, cv2.LINE_AA)
    return cv2.addWeighted(ov, .35, img, .65, 0)


def draw_pitch(img, W2I, length=0):
    lines = [((-40, 0), (40, 0)), ((-20.16, 0), (-20.16, 16.5)), ((-20.16, 16.5), (20.16, 16.5)), ((20.16, 16.5), (20.16, 0)),
             ((-9.16, 0), (-9.16, 5.5)), ((-9.16, 5.5), (9.16, 5.5)), ((9.16, 5.5), (9.16, 0))]
    for p, q in lines:
        pts = project(W2I, [(p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t) for t in np.linspace(0, 1, 50)])
        if np.isfinite(pts).all() and np.abs(pts).max() < 20000:
            cv2.polylines(img, [pts.astype(np.int32)], False, (0, 255, 255), 2, cv2.LINE_AA)


def fmt_t(s):
    return f"{int(s // 3600)}:{int(s // 60 % 60):02d}:{s % 60:05.2f}"


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('video')
    ap.add_argument('--out', default='assist_out')
    ap.add_argument('--fps', type=float, default=10, help='frames per second to analyse')
    ap.add_argument('--start', type=float, default=0, help='start time (s)')
    ap.add_argument('--end', type=float, default=None, help='end time (s)')
    ap.add_argument('--model', default='yolo11m.pt')
    ap.add_argument('--imgsz', type=int, default=1600)
    ap.add_argument('--video-out', action='store_true', help='also write an annotated video')
    ap.add_argument('--check-every', type=float, default=60, help='save a calibration check image every N s')
    a = ap.parse_args()

    from ultralytics import YOLO
    here = os.path.dirname(os.path.abspath(__file__))
    mapper = PitchMapper(here); zones = mapper.zones
    print('calibrated goals:', ', '.join(mapper.goals), flush=True)
    os.makedirs(os.path.join(a.out, 'events'), exist_ok=True); os.makedirs(os.path.join(a.out, 'calib_check'), exist_ok=True)

    cap = cv2.VideoCapture(a.video)
    vfps = cap.get(cv2.CAP_PROP_FPS) or 30
    nframes = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, round(vfps / a.fps))
    f0 = int(a.start * vfps); f1 = min(nframes, int(a.end * vfps)) if a.end else nframes
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)

    import torch
    print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else
          'NONE - running on CPU (very slow). In Kaggle: Settings -> Accelerator -> GPU T4', flush=True)
    model = YOLO(a.model)
    writer = None
    team_votes = collections.defaultdict(collections.Counter)
    state = {}                               # track -> dict(zone, cand, cnt, first, left)
    memory = {}                              # track -> (zone, team, u, d, t) of confirmed occupants
    events = []
    last_check = -1e9; t_start = time.time(); fi = f0

    csvf = open(os.path.join(a.out, 'events.csv'), 'w', newline='', encoding='utf-8')
    cw = csv.writer(csvf); cw.writerow(['n', 'time', 'seconds', 'zone', 'team', 'track_id', 'u_m', 'd_m', 'snapshot'])

    while fi < f1:
        ok = cap.grab()
        if not ok:
            break
        if (fi - f0) % step:
            fi += 1; continue
        ok, img = cap.retrieve(); t = fi / vfps; fi += 1
        r = model.track(img, classes=[0], imgsz=a.imgsz, conf=0.15, iou=0.5, tracker='bytetrack.yaml', persist=True, verbose=False)[0]
        boxes = r.boxes.xyxy.cpu().numpy()
        ids = r.boxes.id.cpu().numpy().astype(int) if r.boxes.id is not None else np.full(len(boxes), -1)

        views = mapper.update(img, boxes)
        occupied = collections.defaultdict(list); now = {}
        if views:
            cur_ids = set(ids.tolist())
            fpts = [((b[0] + b[2]) / 2, b[3]) for b in boxes]
            loc_in, loc_hold = locate(views, mapper, fpts, MARGIN), locate(views, mapper, fpts, -MARGIN)
            for b, tid, (z_in, _, u, d), (z_hold, _, _, _) in zip(boxes, ids, loc_in, loc_hold):
                if tid < 0:
                    continue
                if len(team_votes[tid]) == 0 or sum(team_votes[tid].values()) < 15:
                    team_votes[tid][team_of(img, b)] += 1
                team = team_votes[tid].most_common(1)[0][0]
                st = state.setdefault(tid, dict(zone=None, cand=None, cnt=0, first=None, left={}))
                if st['zone']:                                     # confirmed inside: leave only when clearly out
                    if z_hold == st['zone'] and team != 'other':
                        occupied[st['zone']].append(tid); now[tid] = st['zone']
                        memory[tid] = (st['zone'], team, u, d, t)
                    else:
                        st['left'][st['zone']] = t; st['zone'] = None; st['cand'] = None; st['cnt'] = 0
                    continue
                z = z_in                                           # must be clearly inside to start an entry
                if z is None or team == 'other':
                    st['cand'] = None; st['cnt'] = 0; continue
                if st['cand'] != z:
                    st['cand'] = z; st['cnt'] = 0; st['first'] = (t, u, d, img.copy(), b, views)
                st['cnt'] += 1
                if st['cnt'] < MIN_FRAMES:
                    continue
                st['zone'] = z; occupied[z].append(tid); now[tid] = z
                t_in, u_in, d_in, snap, bsnap, w2i = st['first']
                memory[tid] = (z, team, u, d, t)
                # not a new entry if: the same track left this zone moments ago (boundary jitter), or a
                # same-team occupant whose track just vanished was standing here (tracker gave a new ID)
                if t_in - st['left'].get(z, -1e9) < REENTRY_S:
                    continue
                ghost = [k for k, (mz, mt, mu, md, mtime) in memory.items()
                         if k != tid and k not in cur_ids and mz == z and mt == team and t - mtime < MEMORY_S
                         and math.hypot(mu - u_in, md - d_in) < 5]
                if ghost:
                    for k in ghost: memory.pop(k, None)
                    continue
                n = len(events) + 1
                snap = draw_views(snap, w2i, mapper, {z: [tid]})
                x1, y1, x2, y2 = bsnap.astype(int)
                cv2.rectangle(snap, (x1 - 4, y1 - 4), (x2 + 4, y2 + 4), (0, 255, 255), 3)
                lab = f"#{n} {team.upper()} -> {z}  {fmt_t(t_in)}"
                cv2.putText(snap, lab, (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 6)
                cv2.putText(snap, lab, (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 255), 2)
                fn = f"events/{n:04d}_{fmt_t(t_in).replace(':', '-')}_{z}_{team}.jpg"
                cv2.imwrite(os.path.join(a.out, fn), snap, [cv2.IMWRITE_JPEG_QUALITY, 85])
                ev = dict(n=n, time=fmt_t(t_in), seconds=round(t_in, 2), zone=z, team=team, track_id=int(tid),
                          u_m=round(float(u_in), 1), d_m=round(float(d_in), 1), snapshot=fn)
                events.append(ev); cw.writerow(ev.values()); csvf.flush()
                print(f"ENTRY #{n}: {ev['time']}  {team:5s} -> {z}  (track {tid})", flush=True)
            memory ={k: v for k, v in memory.items() if t - v[4] < MEMORY_S}
            if t - last_check >= a.check_every:
                chk = draw_views(img.copy(), views, mapper, {}, pitch=True)
                cv2.imwrite(os.path.join(a.out, 'calib_check', f"{fmt_t(t).replace(':', '-')}.jpg"), cv2.resize(chk, (960, 540)))
                last_check = t

        if a.video_out:
            vis = img
            if views:
                vis = draw_views(img.copy(), views, mapper, occupied)
                for b, tid in zip(boxes, ids):
                    if tid in now:
                        x1, y1, x2, y2 = b.astype(int)
                        cv2.rectangle(vis, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3), (0, 255, 255), 3)
                    elif tid >= 0 and team_votes[tid]:
                        tm = team_votes[tid].most_common(1)[0][0]
                        if tm != 'other':
                            x1, y1, x2, y2 = b.astype(int)
                            cv2.ellipse(vis, ((x1 + x2) // 2, y2), ((x2 - x1) // 2 + 4, 6), 0, 0, 360, TEAM_BGR[tm], 2)
            else:
                cv2.putText(vis, 'CAMERA LOST', (30, 120), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
            cnt = collections.Counter((e['zone'], e['team']) for e in events)
            y = 50
            cv2.rectangle(vis, (15, 15), (430, 30 + 34 * len(zones) + 20), (20, 20, 20), -1)
            for z in zones:
                txt = f"{z}: green {cnt[(z, 'green')]}  red {cnt[(z, 'red')]}"
                cv2.putText(vis, txt, (30, y), cv2.FONT_HERSHEY_SIMPLEX, .8, (255, 255, 255), 2); y += 34
            cv2.putText(vis, fmt_t(t), (30, y), cv2.FONT_HERSHEY_SIMPLEX, .7, (180, 180, 180), 1)
            if writer is None:
                writer = cv2.VideoWriter(os.path.join(a.out, 'annotated.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), vfps / step, (img.shape[1], img.shape[0]))
            writer.write(vis)

        done = (fi - f0) / max(1, f1 - f0)
        if (fi - f0) // step % 300 == 0:
            el = time.time() - t_start
            print(f"[{fmt_t(t)}] {done:5.1%}  events={len(events)}  {mapper.stats()}  "
                  f"ETA {el / max(done, 1e-6) * (1 - done) / 60:.0f} min", flush=True)

    csvf.close()
    if writer:
        writer.release()
    print(f"\nDone. {len(events)} entries -> {os.path.join(a.out, 'events.csv')}")
    print(collections.Counter((e['zone'], e['team']) for e in events))


if __name__ == '__main__':
    main()
