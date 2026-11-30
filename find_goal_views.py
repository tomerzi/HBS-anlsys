#!/usr/bin/env python3
"""Find every stretch of a match where the (moving) Veo camera shows a goal area, and cut each one out.

Follows the camera only (no player detection, no GPU) at a few frames per second:
  goal A / goal B = an assist zone of that goal is on screen AND the camera is aimed near that goal
                    (Veo follows the ball, so midfield play with a zone at the edge of the picture is skipped).  Each goal has its own calibration
  (calib/ref_frame.png = goal A, calib/refB_frame.png = goal B), so both are checked exactly.

Outputs in --out:
  segments.csv          start / end / goal of every stretch
  clips/NNN_<time>_<goal>.mp4   the stretch itself (stream copy: fast, original quality)
  thumbs/NNN_....jpg    a frame from the middle of the stretch with the pitch and zones drawn
  timeline.png          the whole match: when the camera was on goal A / goal B
"""
import argparse, csv, os, subprocess, time
import cv2, numpy as np
from assist_zone_events import PitchMapper, draw_views, fmt_t
from assist_ball_events import goal_in_view, FOCUS_MAX_D


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('video')
    ap.add_argument('--out', default='goal_views')
    ap.add_argument('--start', type=float, default=0); ap.add_argument('--end', type=float, default=None)
    ap.add_argument('--fps', type=float, default=3, help='frames per second to look at')
    ap.add_argument('--min-visible', type=float, default=0.35, help='part of a goal-A zone that must be on screen')
    ap.add_argument('--max-focus', type=float, default=FOCUS_MAX_D,
                    help='m: picture centre (where Veo aims = the ball) at most this far from the goal line')
    ap.add_argument('--pad', type=float, default=2.0, help='seconds added before/after each stretch')
    ap.add_argument('--min-len', type=float, default=3.0, help='drop stretches shorter than this (s)')
    ap.add_argument('--no-clips', action='store_true')
    a = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    mapper = PitchMapper(here, reanchor_every=4)
    print('calibrated goals:', ', '.join(mapper.goals), flush=True)
    for d in ('clips', 'thumbs'):
        os.makedirs(os.path.join(a.out, d), exist_ok=True)

    cap = cv2.VideoCapture(a.video); vfps = cap.get(cv2.CAP_PROP_FPS) or 30
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); dur = n / vfps
    f0 = int(a.start * vfps); f1 = int(min(a.end or dur, dur) * vfps)
    step = max(1, round(vfps / a.fps)); cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    samples = []; seen = {}; fi = f0; t0 = time.time()
    while fi < f1:
        if not cap.grab():
            break
        if (fi - f0) % step:
            fi += 1; continue
        _, img = cap.retrieve(); t = fi / vfps; fi += 1
        views = mapper.update(img, [])
        goal = goal_in_view(views, mapper, img.shape[1], img.shape[0], a.min_visible, a.max_focus)
        samples.append((t, goal if views else '?'))
        if views:
            seen[round(t, 1)] = {g: W2I for g, (_, W2I) in views.items()}   # for thumbnails
        if len(samples) % 900 == 0:
            done = (fi - f0) / max(1, f1 - f0); el = time.time() - t0
            print(f"[{fmt_t(t)}] {done:5.1%}  {mapper.stats()}  ETA {el / done * (1 - done) / 60:.0f} min", flush=True)

    # ---- samples -> stretches (bridge gaps shorter than 2*pad, drop very short ones)
    segs = []
    for t, g in samples:
        if g not in ('A', 'B'):
            continue
        if segs and segs[-1][2] == g and t - segs[-1][1] <= 2 * a.pad:
            segs[-1][1] = t
        else:
            segs.append([t, t, g])
    t_last = samples[-1][0] if samples else a.start
    segs = [(max(a.start, s - a.pad), min(t_last, e + a.pad), g) for s, e, g in segs if e - s >= a.min_len]

    # ---- outputs
    rows = []
    print(f"scan done - cutting {len(segs)} clips ...", flush=True)
    for i, (s, e, g) in enumerate(segs, 1):
        name = f"{i:03d}_{fmt_t(s).replace(':', '-')[:-3]}_{g}"
        if not a.no_clips:
            subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-ss', f'{s:.2f}', '-i', a.video, '-t', f'{e - s:.2f}',
                            '-c', 'copy', '-avoid_negative_ts', 'make_zero', os.path.join(a.out, 'clips', name + '.mp4')])
        rows.append([i, fmt_t(s), fmt_t(e), round(e - s, 1), g, round(s, 2), round(e, 2), f'clips/{name}.mp4', f'thumbs/{name}.jpg'])
    with open(os.path.join(a.out, 'segments.csv'), 'w', newline='') as f:   # saved before thumbnails
        w = csv.writer(f); w.writerow(['n', 'start', 'end', 'seconds', 'goal', 'start_s', 'end_s', 'clip', 'thumb']); w.writerows(rows)
    print(f"making {len(rows)} thumbnails ...", flush=True)
    for r in rows:   # thumbnails use the camera position measured while scanning (no new search)
        tm = (r[5] + r[6]) / 2; cap.set(cv2.CAP_PROP_POS_FRAMES, int(tm * vfps)); ok, img = cap.read()
        if not ok:
            continue
        near = [k for k in seen if abs(k - tm) <= 0.4]
        if near:
            k = min(near, key=lambda k: abs(k - tm)); views = {g: (None, W) for g, W in seen[k].items()}
            img = draw_views(img, views, mapper, {}, pitch=True)
        lab = f"#{r[0]}  goal {r[4]}  {r[1][:-3]} - {r[2][:-3]}"
        cv2.putText(img, lab, (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 7)
        cv2.putText(img, lab, (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 255), 3)
        cv2.imwrite(os.path.join(a.out, r[8]), cv2.resize(img, (960, 540)), [cv2.IMWRITE_JPEG_QUALITY, 80])

    # ---- timeline image
    T0, T1 = a.start, max(t_last, a.start + 1); W, Hh = 1600, 120
    tl = np.full((Hh, W, 3), 245, np.uint8)
    col = {'A': (60, 140, 240), 'B': (80, 180, 60), '?': (190, 190, 190)}
    for t, g in samples:
        x = int((t - T0) / (T1 - T0) * (W - 1))
        if g in col:
            cv2.line(tl, (x, 30), (x, 90), col[g], 1)
    for m in range(int(T0 // 600) * 10, int(T1 // 60) + 1, 10):
        x = int((m * 60 - T0) / (T1 - T0) * (W - 1))
        if 0 <= x < W:
            cv2.line(tl, (x, 90), (x, 100), (0, 0, 0), 1); cv2.putText(tl, f"{m}'", (x + 2, 114), 0, .45, (0, 0, 0), 1)
    cv2.putText(tl, 'goal A (orange)   goal B (green)   no goal calibration fits (grey)', (10, 20), 0, .55, (0, 0, 0), 1)
    cv2.imwrite(os.path.join(a.out, 'timeline.png'), tl)

    tot = {g: sum(r[3] for r in rows if r[4] == g) for g in 'AB'}
    print(f"\nDone. {len(rows)} stretches: goal A {tot['A'] / 60:.1f} min, goal B {tot['B'] / 60:.1f} min "
          f"(of {(T1 - T0) / 60:.1f} min).  camera lost in {sum(1 for _, g in samples if g == '?')} of {len(samples)} samples")


if __name__ == '__main__':
    main()
