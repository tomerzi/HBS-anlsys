#!/usr/bin/env python3
"""Review reels for one stage of the funnel: what we said YES to and what we said NO to, to check both by eye.

  python review_stage.py game.mp4 detections.pkl.gz --stage 1 --out review/

writes e.g. review/players_in_assist_zone_yes.mp4, ..._no.mp4 and ..._index.csv (stage 1 goal_in_view,
2 players_in_assist_zone, 3 ball_in_assist_zone).  Every clip has a number (#n) on
screen and a line in the index; report wrong ones by number.  Reels are sped up (--speed, default x4).

  stage 1  YES: the camera shows a goal (frames the analysis runs on)   NO: the rest of the match
           (half time and after the final whistle are left out of NO; zones drawn whenever known)
  stage 2  YES: a player is in an assist zone (stage2 stretches)         NO: goal view, nobody in a zone
           (yellow box = player inside a zone, thin box = other players)
  stage 3  YES: a player has the ball in an assist zone (stage3), from 3 s before   NO: stage-2 time without that
           (green ring = tracked ball, yellow = filled in, grey = every ball detection, white box = holder)
"""
import argparse, bisect, csv, os, subprocess
import cv2, numpy as np
import analyze_events as ae
from assist_zone_events import make_zones, zone_of, draw_zones, fmt_t, TEAM_BGR

HALF_TIME = (2910, 3690)
MATCH_END = 6880
PRE_S3 = 3.0
NAME = {1: 'goal_in_view', 2: 'players_in_assist_zone', 3: 'ball_in_assist_zone'}       # file names
TITLE = {1: 'goal in view', 2: 'players in assist zone', 3: 'ball in assist zone'}       # on screen


def merge(iv, gap=0.0):
    out = []
    for s, e, *rest in sorted(iv):
        if out and s <= out[-1][1] + gap:
            out[-1][1] = max(out[-1][1], e); out[-1][2] += rest[0] if rest else []
        else:
            out.append([s, e, list(rest[0]) if rest else []])
    return out


def subtract(base, cut):
    """base, cut: [(s, e, ...)] -> parts of base not covered by cut."""
    out = []
    for s, e, *rest in base:
        cur = s
        for cs, ce, *_ in sorted(cut):
            if ce <= cur or cs >= e:
                continue
            if cs > cur:
                out.append([cur, cs, *rest])
            cur = max(cur, ce)
        if cur < e:
            out.append([cur, e, *rest])
    return [x for x in out if x[1] - x[0] >= 0.5]


def goal_runs(frames, gap=1.0):
    """Intervals where the analysis says a goal is on screen (frame['goal'] set)."""
    out = []
    for f in frames:
        if not f['goal']:
            continue
        if out and f['t'] - out[-1][1] <= gap and out[-1][2] == f['goal']:
            out[-1][1] = f['t']
        else:
            out.append([f['t'], f['t'], f['goal']])
    return [x for x in out if x[1] - x[0] >= 0.5]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('video'); ap.add_argument('detections')
    ap.add_argument('--stage', type=int, choices=[1, 2, 3], required=True)
    ap.add_argument('--out', default='review'); ap.add_argument('--speed', type=float, default=4.0)
    ap.add_argument('--index-only', action='store_true', help='write the index CSV only, no video')
    ap.add_argument('--t0', type=float, default=0); ap.add_argument('--t1', type=float, default=None, help='only this part (testing)')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    data = ae.load(a.detections)
    data['frames'] = [f for f in data['frames'] if f['t'] < ae.MATCH_END]; frames = data['frames']
    cap = cv2.VideoCapture(a.video); vfps = cap.get(5); n_fr = cap.get(7)
    t_end = min(a.t1 or n_fr / vfps, n_fr / vfps)

    # per analysed frame: what the analysis built (players with zones, tracked ball)
    built = {}
    for st in ae.stretches(frames):
        g = ae.stretch_goal(st)
        if not g:
            continue
        for f, b in zip(st, ae.build(st, g)):
            if b:
                built[f['t']] = (f, b, g)
    keys = sorted(built)

    gv = [[r['start_s'], r['end_s'], [r['goal']]] for r in ae.goal_views(frames, t_end) if r['reel'] == 'YES']
    if a.stage == 1:
        yes = gv
        no = subtract([[a.t0, t_end, []]], [[s - 0.5, e + 0.5] for s, e, _ in gv] + [[*HALF_TIME], [MATCH_END, 1e9]])
    else:
        s2, s3, s4, att = ae.analyze(data, 3300)
        p2 = [[r['start'], r['end'] + 0.1, [r['goal']]] for r in s2]
        if a.stage == 2:
            yes, no = p2, subtract(gv, [x[:2] for x in p2])
        else:
            yes = merge([[r['start'] - PRE_S3, r['end'] + 0.5, [r['goal']]] for r in s3])
            no = subtract(p2, [x[:2] for x in yes])
    yes = [x for x in yes if x[1] > a.t0 and x[0] < t_end]; no = [x for x in no if x[1] > a.t0 and x[0] < t_end]
    clips = {'yes': [(i + 1, s, e, sorted(set(g))) for i, (s, e, g) in enumerate(yes)],
             'no': [(i + 1, s, e, sorted(set(g))) for i, (s, e, g) in enumerate(no)]}
    with open(os.path.join(a.out, f'{NAME[a.stage]}_index.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['reel', 'n', 'start', 'end', 'seconds', 'goal', 'correct'])
        for k in ('yes', 'no'):
            for n, s, e, g in clips[k]:
                w.writerow([k, n, fmt_t(s), fmt_t(e), round(e - s, 1), '+'.join(g), ''])
    for k in ('yes', 'no'):
        print(f'{NAME[a.stage]} {k}: {len(clips[k])} clips, {sum(e - s for _, s, e, _ in clips[k]) / 60:.1f} min', flush=True)

    if a.index_only:
        return
    step = max(1, round(a.speed / 2))            # keep every 2nd frame at x4 and play at 30 fps*speed/step
    ofps = vfps * a.speed / step
    W, H = 1280, 720
    tmp = {k: os.path.join(a.out, f'{NAME[a.stage]}_{k}.raw.mp4') for k in clips}
    wr = {k: cv2.VideoWriter(tmp[k], cv2.VideoWriter_fourcc(*'mp4v'), ofps, (W, H)) for k in clips}
    idx = {k: 0 for k in clips}; shown = {k: None for k in clips}
    first = min([c[1] for k in clips for c in clips[k]] or [t_end])
    fi = int(max(a.t0, first - 1) * vfps); cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
    import time; t_start = time.time(); next_report = 0
    while fi < t_end * vfps:
        t = fi / vfps
        if t >= next_report:
            print(f'  video {fmt_t(t)} of {fmt_t(t_end)}  ({time.time() - t_start:.0f} s so far)', flush=True)
            next_report = t + 300
        cur = {}
        for k in clips:
            while idx[k] < len(clips[k]) and clips[k][idx[k]][2] < t:
                idx[k] += 1
            if idx[k] < len(clips[k]) and clips[k][idx[k]][1] <= t:
                cur[k] = clips[k][idx[k]]
        if not cur or fi % step:
            ok = cap.grab(); fi += 1
            if not ok: break
            if not cur:      # jump to the next clip start when far away
                nxt = min([clips[k][idx[k]][1] for k in clips if idx[k] < len(clips[k])] or [1e9])
                if nxt > t + 5 and nxt < t_end:
                    fi = int((nxt - 0.2) * vfps); cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
                elif nxt >= t_end:
                    break
            continue
        ok, img = cap.read(); fi += 1
        if not ok: break
        j = bisect.bisect_left(keys, t - 0.15)
        info = built[keys[j]] if j < len(keys) and abs(keys[j] - t) <= 0.15 else None
        base = draw_frame(img, info, a.stage)
        for k, (n, s, e, g) in cur.items():
            if shown[k] != n:          # title card between clips
                card = np.zeros((H, W, 3), np.uint8)
                put(card, f'{TITLE[a.stage]}  {k.upper()}  #{n}', (60, 300), 2.2, (0, 200, 0) if k == 'yes' else (0, 0, 230))
                put(card, f'{fmt_t(s)} - {fmt_t(e)}   ({e - s:.0f} s)   goal {"+".join(g) or "-"}', (60, 400), 1.3, (255, 255, 255))
                for _ in range(int(ofps * 0.5)):
                    wr[k].write(card)
                shown[k] = n
            im = cv2.resize(base, (W, H))
            col = (0, 160, 0) if k == 'yes' else (0, 0, 200)
            cv2.rectangle(im, (0, 0), (W, 46), col, -1)
            label = {1: 'goal in view', 2: 'player in assist zone', 3: 'ball in assist zone'}[a.stage]
            put(im, f'#{n}  {"YES" if k == "yes" else "NO"}: {label}   {fmt_t(t)}   goal {"+".join(g) or "-"}', (12, 33), 0.9, (255, 255, 255))
            wr[k].write(im)
    for k in clips:
        wr[k].release()
        out = os.path.join(a.out, f'{NAME[a.stage]}_{k}.mp4')
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', tmp[k], '-c:v', 'libx264', '-crf', '28', '-preset', 'veryfast',
                        '-pix_fmt', 'yuv420p', out])
        os.remove(tmp[k]); print('->', out, flush=True)


def put(img, s, org, scale, col):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), int(4 * scale) + 2, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, col, max(1, int(2 * scale)), cv2.LINE_AA)


def draw_frame(img, info, stage):
    if info is None:
        return img
    f, b, g = info
    zones = make_zones(g)
    I2W = f['views'].get(g)
    occupied = {}
    inside = []
    for p in b['players']:
        z = zone_of(p[2], p[3], zones) if p[1] != 'other' else None
        if z:
            occupied[z] = True; inside.append(p[0])
    if I2W is not None:
        try:
            img = draw_zones(img, np.linalg.inv(I2W), zones, occupied if stage >= 2 else {})
        except np.linalg.LinAlgError:
            pass
    if stage >= 2:
        for p in b['players']:
            x1, y1, x2, y2 = (int(v) for v in p[4])
            if p[0] in inside:
                cv2.rectangle(img, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3), (0, 255, 255), 4)
            elif stage == 2:
                cv2.rectangle(img, (x1, y1), (x2, y2), TEAM_BGR.get(p[1], (200, 200, 200)), 1)
    if stage == 3:
        for bb in f['balls']:
            cv2.circle(img, (int((bb[0] + bb[2]) / 2), int((bb[1] + bb[3]) / 2)), 14, (170, 170, 170), 2)
        ball = b['ball']
        if ball:
            cv2.circle(img, (int(ball[2]), int(ball[3])), 24, (0, 220, 0) if ball[4] else (0, 230, 255), 4)
            near = [(np.hypot(p[2] - ball[0], p[3] - ball[1]), p) for p in b['players'] if p[1] != 'other']
            if near:
                dm, p = min(near, key=lambda x: x[0])
                if dm <= ae.POSSESS_M:
                    x1, y1, x2, y2 = (int(v) for v in p[4])
                    cv2.rectangle(img, (x1 - 6, y1 - 6), (x2 + 6, y2 + 6), (255, 255, 255), 3)
    return img


if __name__ == '__main__':
    main()
