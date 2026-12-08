#!/usr/bin/env python3
"""Review clips of the interesting actions in the assist zone only: pass, pass into box, cross, shot.

  python review_actions.py game.mp4 results/full_match/detections_ballA.pkl.gz --out review/assist_zone_actions

Every clip is its own file, named by number, original video time and what happens, e.g.
  023_0h41m12s_shot_goalA_red.mp4
so a review can stop and continue from any clip.  Also writes assist_zone_actions_all.mp4 (all clips in order,
same numbers) and assist_zone_actions_index.csv (one row per clip; fill in `correct` / `note`).
Clip = PRE_S before the play starts to POST_S after it ends, sped up (--speed, default x4).
Drawing as the ball stage: green ring = tracked ball, yellow = filled in, grey = every detection, white = holder.
Every frame also shows its video frame number (bottom left) and, on the frames a person labelled, a blue ring
on the labelled game ball.  The ball is tracked with the human labels as anchors (ball_truth.py); --no-truth
turns that off.  --team red keeps only plays where red attacks; file names then start from the --out folder name:
  python review_actions.py game.mp4 results/full_match/detections_ballA.pkl.gz --team red --speed 2 --out review/red_assist_zone_actions
"""
import argparse, bisect, csv, math, os, subprocess
import cv2, numpy as np
import analyze_events as ae
from assist_zone_events import fmt_t
from review_stage import draw_frame, put
from ball_truth import load_truth, load_heights, load_net_anchors

KEEP = ('shot', 'cross', 'pass into box', 'pass')      # 'kick' (no clear result) and 'dribble' are left out
PRE_S, POST_S = 3.0, 1.5
MAX_AFTER_S = 10.0       # a clip follows the attack after its last action for at most this long
CLEARED_M = 40.0         # ball further than this from the goal line = attack over
W, H = 1920, 1080        # full video resolution (was 854x480)
K = H / 480              # text and box sizes were laid out for 480 lines
CRF = 20


class Writer:
    """Frames piped straight into ffmpeg/x264 (no low-quality intermediate file)."""
    def __init__(self, path, fps):
        self.p = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}',
                                   '-r', f'{fps:.5f}', '-i', '-', '-c:v', 'libx264', '-crf', str(CRF), '-preset', 'faster',
                                   '-pix_fmt', 'yuv420p', path], stdin=subprocess.PIPE)

    def write(self, im):
        self.p.stdin.write(im.tobytes())

    def release(self):
        self.p.stdin.close(); self.p.wait()


def hms(t):
    t = int(t); return f'{t // 3600}h{t % 3600 // 60:02d}m{t % 60:02d}s'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('video'); ap.add_argument('detections')
    ap.add_argument('--out', default='review/assist_zone_actions'); ap.add_argument('--speed', type=float, default=4.0)
    ap.add_argument('--index-only', action='store_true')
    ap.add_argument('--team', choices=('red', 'green'), help='only plays where this team attacks')
    ap.add_argument('--no-truth', action='store_true', help='do not anchor the ball on the human labels')
    ap.add_argument('--ballnet', nargs='*', help='ball network csv files (ballnet/predict.py): confident points anchor the ball')
    ap.add_argument('--ballnet-thr', type=float, default=0.9)
    a = ap.parse_args()
    base = 'assist_zone_actions' if not a.team else os.path.basename(os.path.normpath(a.out))
    truth = {} if a.no_truth else load_truth()
    ae.ANCHORS = (load_net_anchors(a.ballnet, a.ballnet_thr, truth) if a.ballnet else truth) or None
    ae.HEIGHTS = {} if a.no_truth else load_heights()
    tkeys = sorted(truth)
    os.makedirs(a.out, exist_ok=True)
    data = ae.load(a.detections)
    data['frames'] = [f for f in data['frames'] if f['t'] < ae.MATCH_END]; frames = data['frames']
    s2, s3, s4, att = ae.analyze(data, 3300)
    sig = [e for e in s4 if e['action'] in ae.SIGNIFICANT and e['attacking']]
    moms = [m for m in ae.moments(sig) if m['action'] in KEEP and (not a.team or m['team'] == a.team)]
    rej = os.path.join('results/review', 'rejected_plays.csv')     # plays a person marked as not interesting
    if os.path.exists(rej):
        tsec = lambda x: sum(float(v) * m for v, m in zip(x.split(':'), (3600, 60, 1)))
        bad = [tsec(r['start']) for r in csv.DictReader(open(rej))]
        moms = [m for m in moms if not any(abs(m['start'] - b) < 0.5 for b in bad)]

    built = {}
    for st in ae.stretches(frames):
        g = ae.stretch_goal(st)
        if g:
            for f, b in zip(st, ae.build(st, g)):
                if b:
                    built[f['t']] = (f, b, g)
    keys = sorted(built)

    def attack_end(m):
        """The attack goes on after the last action until the other team holds the ball (0.5 s), the ball is
        cleared far from the goal, or the goal leaves the picture - at most MAX_AFTER_S."""
        t = end = m['end']; lost = None; j = bisect.bisect_left(keys, t)
        while j < len(keys) and keys[j] <= m['end'] + MAX_AFTER_S:
            t = keys[j]; f, b, g = built[t]; j += 1
            if g != m['goal'] or t - end > 1.0:
                break
            ball = b['ball']
            if ball is None:
                continue
            if ball[1] > CLEARED_M:
                break
            near = [(math.hypot(p[2] - ball[0], p[3] - ball[1]), p) for p in b['players'] if p[1] != 'other']
            dm, p = min(near, key=lambda x: x[0]) if near else (99, None)
            if p is not None and dm <= ae.POSSESS_M and p[1] != m['team']:
                lost = lost or t
                if t - lost >= 0.5:
                    return lost
            else:
                lost = None
            end = t
        return end

    hk = sorted(ae.HEIGHTS or {})

    def height_of(c):
        """Ball height in the play, from the person's sequence labels: from the first action to 1.5 s after the last.
        air if the ball was marked in the air for at least 0.2 s, ground if labelled but never in the air."""
        t0, t1 = c['moms'][0]['start'], c['moms'][-1]['end'] + 1.5
        hs = [ae.HEIGHTS[t] for t in hk[bisect.bisect_left(hk, t0):bisect.bisect_right(hk, t1)]]
        air = sum(h == 'air' for h in hs) * 0.1
        if not hs:
            return 'not labelled', '', 0
        return ('air' if air >= 0.2 else 'ground'), round(air, 1), len(hs)

    clips = []                                   # merge plays whose clips overlap
    for m in moms:
        s, e = m['start'] - PRE_S, attack_end(m) + POST_S
        if clips and s <= clips[-1]['end']:
            c = clips[-1]; c['end'] = max(c['end'], e); c['moms'].append(m)
        else:
            clips.append(dict(start=s, end=e, moms=[m]))
    for n, c in enumerate(clips, 1):
        best = min((m['action'] for m in c['moms']), key=ae.RANK.index)
        if best == 'pass into box' and height_of(c)[0] == 'air':     # a ball lifted into the box is a cross
            best = 'cross'
        m0 = c['moms'][0]
        c['n'] = n; c['action'] = best
        c['name'] = f"{n:03d}_{hms(m0['start'])}_{best.replace(' ', '-')}_goal{m0['goal']}_{m0['team']}"
        c['plays'] = ' | '.join(', '.join(f"{fmt_t(x['start'])[:-3]} {x['action']}" for x in m['parts']) for m in c['moms'])

    vfps = cv2.VideoCapture(a.video).get(5) or 30000 / 1001
    for idx in (os.path.join(a.out, base + '_index.csv'), os.path.join('results/review', base + '_index.csv')):
        os.makedirs(os.path.dirname(idx), exist_ok=True)
        with open(idx, 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            w.writerow(['n', 'clip_file', 'clip_start', 'clip_end', 'start', 'end', 'start_frame', 'end_frame', 'action', 'goal', 'team',
                        'zone', 'ball_height', 'air_s', 'labelled_frames', 'actions_in_play', 'correct', 'note'])
            for c in clips:
                m0 = c['moms'][0]
                w.writerow([c['n'], c['name'] + '.mp4', fmt_t(c['start']), fmt_t(c['end']), fmt_t(m0['start']), fmt_t(c['moms'][-1]['end']),
                            round(m0['start'] * vfps), round(c['moms'][-1]['end'] * vfps), c['action'],
                            m0['goal'], m0['team'], m0['zone'], *height_of(c), c['plays'], '', ''])
    from collections import Counter
    print(f"{len(moms)} plays with {'/'.join(KEEP)} -> {len(clips)} clips {dict(Counter(c['action'] for c in clips))}")
    print('->', idx, flush=True)
    if a.index_only:
        return

    cap = cv2.VideoCapture(a.video); vfps = cap.get(5)
    step = max(1, round(a.speed / 2)); ofps = vfps * a.speed / step
    allp = os.path.join(a.out, base + '_all')
    wall = Writer(allp + '.mp4', ofps)
    for c in clips:
        wr = Writer(os.path.join(a.out, c['name'] + '.mp4'), ofps)
        card = np.zeros((H, W, 3), np.uint8)
        put(card, f"#{c['n']}  {c['action']}", (int(30 * K), int(200 * K)), 1.6 * K, (0, 220, 255))
        put(card, f"{fmt_t(c['moms'][0]['start'])}   goal {c['moms'][0]['goal']}   {c['moms'][0]['team']} attacking",
            (int(30 * K), int(270 * K)), 0.8 * K, (255, 255, 255))
        put(card, c['name'], (int(30 * K), int(330 * K)), 0.6 * K, (200, 200, 200))
        for _ in range(int(ofps * 0.8)):
            wr.write(card); wall.write(card)
        fi = int(c['start'] * vfps); cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        while fi < c['end'] * vfps:
            if fi % step:
                cap.grab(); fi += 1; continue
            ok, img = cap.read(); fi += 1
            if not ok:
                break
            t = (fi - 1) / vfps
            j = bisect.bisect_left(keys, t - 0.15)
            info = built[keys[j]] if j < len(keys) and abs(keys[j] - t) <= 0.15 else None
            lab = bisect.bisect_left(tkeys, t - 0.02)
            if lab < len(tkeys) and abs(tkeys[lab] - t) <= 0.02 and truth[tkeys[lab]]:
                x, y = truth[tkeys[lab]]
                cv2.circle(img, (int(x), int(y)), 34, (255, 140, 40), 5)
            im = cv2.resize(draw_frame(img, info, 3), (W, H))
            cv2.rectangle(im, (0, H - int(44 * K)), (int(250 * K), H), (0, 0, 0), -1)
            put(im, f"frame {fi - 1}", (int(8 * K), H - int(12 * K)), K, (255, 255, 255))
            act = [m for m in c['moms'] if m['start'] - 0.5 <= t <= m['end'] + 0.5]
            col = (0, 140, 230) if act else (60, 60, 60)
            cv2.rectangle(im, (0, 0), (W, int(34 * K)), col, -1)
            put(im, f"#{c['n']} {c['action']}   {fmt_t(t)}   goal {c['moms'][0]['goal']}  {c['moms'][0]['team']}",
                (int(8 * K), int(24 * K)), 0.6 * K, (255, 255, 255))
            wr.write(im); wall.write(im)
        wr.release(); print(' ', c['name'], flush=True)
    wall.release(); print('->', allp + '.mp4')


if __name__ == '__main__':
    main()
