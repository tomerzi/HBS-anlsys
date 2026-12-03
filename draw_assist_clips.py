#!/usr/bin/env python3
"""Annotated clips of assist-zone moments: the zones, every player (team colour; thick box = inside a zone),
the ball (+ its last second) and the player who has it (yellow).  Captions: clip number, action, original time.

Input: a moments CSV from assist_zone_clips.py (columns clip_start, clip_end in h:mm:ss.ss, original video times;
optional action, team, zones) and the full match video.

  python draw_assist_clips.py results/full_match/detections_players.pkl.gz moments.csv game.mp4 --out drawn
  -> drawn/clips/NN_<time>.mp4 + drawn/reel.mp4   (720p, with sound)

Players and ball come from the detections (10 per second) and are interpolated in between.
"""
import argparse, bisect, csv, math, os, subprocess

import cv2, numpy as np
import analyze_events as ae
from assist_zone_events import make_zones, zone_of, draw_zones, TEAM_BGR

W, H = 1920, 1080
FPS = 30000 / 1001
BALL_BGR, HOLDER_BGR = (255, 255, 255), (0, 255, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def to_s(t):
    h, m, s = t.split(':')
    return int(h) * 3600 + int(m) * 60 + float(s)


class Track:
    """Analysed frames (all stretches) with goal, camera, players and ball, for lookup by video time."""

    def __init__(self, data):
        self.ts, self.fr = [], []
        for st in ae.stretches([f for f in data['frames'] if f['t'] < ae.MATCH_END]):
            g = ae.stretch_goal(st)
            if g is None:
                continue
            for f, b in zip(st, ae.build(st, g)):
                if b is None or g not in f['views']:
                    continue
                self.ts.append(f['t'])
                self.fr.append(dict(t=f['t'], goal=g, W2I=np.linalg.inv(f['views'][g]), players=b['players'],
                                    ball=b['ball']))
        self.zones = {g: make_zones(g) for g in 'AB'}

    def at(self, t, max_gap=0.35):
        """(frame before, frame after, weight of after) around t, or None."""
        i = bisect.bisect_left(self.ts, t)
        a = self.fr[i - 1] if i > 0 else None
        b = self.fr[i] if i < len(self.fr) else None
        if a and b and b['t'] - a['t'] <= max_gap and a['goal'] == b['goal']:
            return a, b, (t - a['t']) / max(b['t'] - a['t'], 1e-6)
        near = min([x for x in (a, b) if x], key=lambda x: abs(x['t'] - t), default=None)
        if near and abs(near['t'] - t) <= 0.15:
            return near, near, 0.0
        return None

    def trail(self, t, goal, back=1.0):
        j0, j1 = bisect.bisect_left(self.ts, t - back), bisect.bisect_right(self.ts, t)
        return [(f['ball'][2], f['ball'][3]) for f in self.fr[j0:j1] if f['goal'] == goal and f['ball'] and f['ball'][4]]


def lerp(p, q, w):
    return [a + (b - a) * w for a, b in zip(p, q)]


def draw(img, tr, t):
    hit = tr.at(t)
    if not hit:
        return img
    a, b, w = hit
    g = a['goal']; zones = tr.zones[g]
    W2I = a['W2I'] * (1 - w) + b['W2I'] * w
    pb = {p[0]: p for p in b['players']}
    players = []                                   # (tid, team, u, d, box) interpolated by track id
    for p in a['players']:
        q = pb.get(p[0], p)
        players.append((p[0], p[1], *lerp(p[2:4], q[2:4], w), lerp(p[4], q[4], w)))
    inside = {z for z in (zone_of(u, d, zones) for _, tm, u, d, _ in players if tm != 'other') if z}
    img = draw_zones(img, W2I / W2I[2, 2], zones, {z: [1] for z in inside})
    ball = a['ball']
    if ball and b['ball']:
        ball = (*lerp(ball[:4], b['ball'][:4], w), ball[4] or b['ball'][4])
    holder = None
    if ball:
        near = [(math.hypot(u - ball[0], d - ball[1]), tid) for tid, tm, u, d, _ in players if tm != 'other']
        if near and min(near)[0] <= ae.POSSESS_M:
            holder = min(near)[1]
    for tid, tm, u, d, box in players:
        x1, y1, x2, y2 = map(int, box)
        z = tm != 'other' and zone_of(u, d, zones)
        cv2.rectangle(img, (x1, y1), (x2, y2), TEAM_BGR[tm], 4 if z else 1, cv2.LINE_AA)
        if tid == holder:
            cv2.rectangle(img, (x1 - 5, y1 - 5), (x2 + 5, y2 + 5), HOLDER_BGR, 3, cv2.LINE_AA)
    tr_pts = [tuple(map(int, p)) for p in tr.trail(t, g)]
    for p, q in zip(tr_pts, tr_pts[1:]):
        cv2.line(img, p, q, BALL_BGR, 2, cv2.LINE_AA)
    if ball:
        c = (int(ball[2]), int(ball[3]))
        cv2.circle(img, c, 16, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.circle(img, c, 16, BALL_BGR if ball[4] else (170, 170, 170), 3, cv2.LINE_AA)
    return img


def caption(img, left, right, colour):
    cv2.rectangle(img, (0, 0), (W, 62), (0, 0, 0), -1)
    cv2.putText(img, left, (16, 44), FONT, 1.3, colour, 3, cv2.LINE_AA)
    (tw, _), _ = cv2.getTextSize(right, FONT, 1.3, 3)
    cv2.putText(img, right, (W - tw - 16, 44), FONT, 1.3, (255, 255, 255), 3, cv2.LINE_AA)
    # legend
    x = 16; y = H - 22
    for lab, col, th in [('red', TEAM_BGR['red'], 2), ('green', TEAM_BGR['green'], 2), ('in zone = thick box', (255, 255, 255), 4),
                         ('has the ball', HOLDER_BGR, 3), ('ball', BALL_BGR, 3)]:
        if lab == 'ball':
            cv2.circle(img, (x + 11, y - 13), 12, col, th, cv2.LINE_AA)
        else:
            cv2.rectangle(img, (x, y - 26), (x + 22, y), col, th)
        cv2.putText(img, lab, (x + 32, y - 4), FONT, 0.8, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(img, lab, (x + 32, y - 4), FONT, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        x += 60 + cv2.getTextSize(lab, FONT, 0.8, 2)[0][0]
    return img


def fmt(t):
    return f"{int(t // 3600)}:{int(t // 60 % 60):02d}:{t % 60:04.1f}"


def render(video, tr, t0, t1, path, left, colour, size):
    dur = t1 - t0
    rd = subprocess.Popen(['ffmpeg', '-loglevel', 'error', '-ss', f'{t0:.3f}', '-i', video, '-t', f'{dur:.3f}',
                           '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'], stdout=subprocess.PIPE)
    wr = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{size[0]}x{size[1]}',
                           '-r', '30000/1001', '-i', '-', '-ss', f'{t0:.3f}', '-t', f'{dur:.3f}', '-i', video,
                           '-map', '0:v', '-map', '1:a?', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '24',
                           '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '96k', '-ar', '48000', '-ac', '2', '-shortest',
                           '-movflags', '+faststart', path], stdin=subprocess.PIPE)
    k = 0
    while True:
        buf = rd.stdout.read(W * H * 3)
        if len(buf) < W * H * 3:
            break
        img = np.frombuffer(buf, np.uint8).reshape(H, W, 3).copy()
        t = t0 + k / FPS
        img = caption(draw(img, tr, t), left, fmt(t), colour)
        wr.stdin.write(cv2.resize(img, size, interpolation=cv2.INTER_AREA).tobytes())
        k += 1
    rd.wait(); wr.stdin.close(); wr.wait()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('detections'); ap.add_argument('moments'); ap.add_argument('video')
    ap.add_argument('--out', default='drawn')
    ap.add_argument('--title', default='', help='text before the clip number, e.g. RED')
    ap.add_argument('--height', type=int, default=720)
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.moments, encoding='utf-8')))
    tr = Track(ae.load(a.detections))
    cdir = os.path.join(a.out, 'clips'); os.makedirs(cdir, exist_ok=True)
    size = (int(round(W * a.height / H / 2)) * 2, a.height)
    outs = []
    for k, r in enumerate(rows, 1):
        t0, t1 = to_s(r['clip_start']), to_s(r['clip_end'])
        team = r.get('team', '')
        colour = {'red': (80, 80, 255), 'green': (80, 220, 80)}.get(team, (0, 255, 255))
        if a.title.lower() in ('red', 'green'):
            colour = {'red': (80, 80, 255), 'green': (80, 220, 80)}[a.title.lower()]
        left = f"{a.title} #{k}/{len(rows)}  {r.get('action', '')}  ({r.get('zones', '')})".strip()
        path = os.path.join(cdir, f"{k:02d}_{r['clip_start'][:-3].replace(':', '-')}_{r.get('action', '').replace(' ', '-')}.mp4")
        print(f'  {k}/{len(rows)}  {r["clip_start"]} - {r["clip_end"]}  {left}')
        render(a.video, tr, t0, t1, path, left, colour, size)
        outs.append(path)
    lst = os.path.join(a.out, 'list.txt')
    with open(lst, 'w') as f:
        f.writelines(f"file '{os.path.abspath(p)}'\n" for p in outs)
    reel = os.path.join(a.out, 'reel.mp4')
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'concat', '-safe', '0', '-i', lst, '-c', 'copy',
                    '-movflags', '+faststart', reel], check=True)
    os.remove(lst)
    print('reel ->', reel)


if __name__ == '__main__':
    main()
