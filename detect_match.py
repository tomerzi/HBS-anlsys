#!/usr/bin/env python3
"""Heavy pass (GPU recommended): follow the camera through the whole match and, whenever an assist zone of
goal A or B is in view, detect players and the ball.  Everything is saved to one file so the event logic
(analyze_events.py) can be re-run and tuned in seconds without touching the GPU again.

The camera is followed continuously (cheap, a few fps) even while nothing is analysed, so it never has to
"find itself" again in the dark - that is why this is one pass over the match and not one run per clip.

Output: <out>/detections.pkl.gz  (list of frames, see FRAME below) + meta (fps, goals, calibration).
FRAME = dict(t, goal, views={goal: I2W}, persons=[(x1,y1,x2,y2, track_id, conf, red_frac, green_frac)],
             balls=[(x1,y1,x2,y2, conf)])
"""
import argparse, gzip, os, pickle, time
import cv2, numpy as np
from assist_zone_events import PitchMapper, TEAMS, fmt_t
from assist_ball_events import goal_in_view


def shirt_fracs(img, b):
    x1, y1, x2, y2 = [int(v) for v in b]; h = y2 - y1; w = x2 - x1
    c = img[max(0, y1 + int(.15 * h)):y1 + int(.5 * h), max(0, x1 + int(.2 * w)):max(0, x2 - int(.2 * w))]
    if c.size == 0:
        return 0.0, 0.0
    hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
    f = {t: sum(cv2.inRange(hsv, lo, hi).astype(bool) for lo, hi in rs).astype(bool).mean() for t, rs in TEAMS.items()}
    return float(f.get('red', 0)), float(f.get('green', 0))


def parse_ranges(s):
    out = []
    for part in (s or '').split(','):
        if '-' in part:
            a, b = part.split('-')
            out.append((float(a), float(b)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('video')
    ap.add_argument('--out', default='match_det')
    ap.add_argument('--start', type=float, default=0); ap.add_argument('--end', type=float, default=None)
    ap.add_argument('--fps', type=float, default=10, help='analysis fps while a goal area is in view')
    ap.add_argument('--scan-fps', type=float, default=3, help='camera-following fps the rest of the time')
    ap.add_argument('--max-focus', type=float, default=40, help='m: camera aimed at most this far from a goal line')
    ap.add_argument('--min-visible', type=float, default=0.35)
    ap.add_argument('--keep', type=float, default=3.0, help='s: keep analysing this long after the goal area left the view')
    ap.add_argument('--skip', default='2910-3690', help='time ranges (s) not to analyse, e.g. half time: "2910-3690"')
    ap.add_argument('--no-ball-crop', dest='ball_crop', action='store_false', help='skip the zoomed centre pass for the ball')
    ap.add_argument('--model', default='yolo11m.pt'); ap.add_argument('--imgsz', type=int, default=1920)
    ap.add_argument('--ball-model', help='trained one-class ball model (train_ball.py); default: COCO sports ball')
    ap.add_argument('--ball-imgsz', type=int, default=1536); ap.add_argument('--ball-conf', type=float, default=0.1)
    a = ap.parse_args()

    import torch
    from ultralytics import YOLO
    print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE (CPU, slow)', flush=True)
    here = os.path.dirname(os.path.abspath(__file__))
    mapper = PitchMapper(here, reanchor_every=6)
    model = YOLO(a.model)
    bmodel = YOLO(a.ball_model) if a.ball_model else None
    skip = parse_ranges(a.skip)
    os.makedirs(a.out, exist_ok=True)

    cap = cv2.VideoCapture(a.video); vfps = cap.get(cv2.CAP_PROP_FPS) or 30
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); f0 = int(a.start * vfps); f1 = int(min(a.end or n / vfps, n / vfps) * vfps)
    step_a = max(1, round(vfps / a.fps)); step_s = max(1, round(vfps / a.scan_fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    frames = []; active_until = -1; was_active = False; fi = f0; t0 = time.time(); n_det = 0; nproc = 0; w = h = 0
    while fi < f1:
        if not cap.grab():
            break
        t = fi / vfps; rel = fi - f0; fi += 1
        active_now = t <= active_until
        if rel % (step_a if active_now else step_s):
            continue
        _, img = cap.retrieve(); h, w = img.shape[:2]
        in_skip = any(s0 <= t <= s1 for s0, s1 in skip)
        if active_now and not in_skip:
            r = model.track(img, classes=[0] if bmodel else [0, 32], imgsz=a.imgsz, conf=0.05, iou=0.5, tracker='bytetrack.yaml',
                            persist=True, verbose=False)[0]
            bx = r.boxes.xyxy.cpu().numpy(); cl = r.boxes.cls.cpu().numpy().astype(int); cf = r.boxes.conf.cpu().numpy()
            ids = r.boxes.id.cpu().numpy().astype(int) if r.boxes.id is not None else np.full(len(bx), -1)
            pm = (cl == 0) & (cf >= 0.15)
            views = mapper.update(img, bx[pm])
            goal = goal_in_view(views, mapper, w, h, a.min_visible, a.max_focus)
            persons = [(*b, int(i), float(c), *shirt_fracs(img, b)) for b, i, c in zip(bx[pm], ids[pm], cf[pm])]
            balls = [(*b, float(c)) for b, c in zip(bx[cl == 32], cf[cl == 32])]
            if bmodel:        # camera-specific ball model: one full-frame pass replaces COCO ball + centre crop
                rb = bmodel.predict(img, imgsz=a.ball_imgsz, conf=a.ball_conf, verbose=False)[0]
                balls = [(*b, float(c)) for b, c in zip(rb.boxes.xyxy.cpu().numpy(), rb.boxes.conf.cpu().numpy())]
            elif a.ball_crop:   # Veo keeps the ball near the centre: look again there, zoomed in x2 (small balls)
                cx, cy = w // 2, int(h * 0.55); x0, y0 = max(0, cx - w // 4), max(0, min(h - h // 2, cy - h // 4))
                rc = model.predict(img[y0:y0 + h // 2, x0:x0 + w // 2], classes=[32], imgsz=a.imgsz, conf=0.05, verbose=False)[0]
                for b, c in zip(rc.boxes.xyxy.cpu().numpy(), rc.boxes.conf.cpu().numpy()):
                    b = b + np.array([x0, y0, x0, y0]); m = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
                    dup = [i for i, o in enumerate(balls) if abs((o[0] + o[2]) / 2 - m[0]) < 12 and abs((o[1] + o[3]) / 2 - m[1]) < 12]
                    if dup:
                        i = dup[0]; balls[i] = (*balls[i][:4], max(balls[i][4], float(c)))
                    else:
                        balls.append((*b, float(c)))
            frames.append(dict(t=t, goal=goal, views={g: I2W for g, (I2W, _) in views.items()}, persons=persons, balls=balls))
            n_det += 1; was_active = True
        else:
            if was_active:
                model.predictor = None                        # new tracker for the next goal-area stretch
                was_active = False
            views = mapper.update(img, [])
            goal = goal_in_view(views, mapper, w, h, a.min_visible, a.max_focus)
        if goal and not in_skip:
            active_until = t + a.keep
        nproc += 1
        if nproc % 1500 == 0:
            done = (fi - f0) / max(1, f1 - f0); el = time.time() - t0
            print(f"[{fmt_t(t)}] {done:5.1%}  analysed frames={n_det}  {mapper.stats()}  ETA {el / max(done, 1e-6) * (1 - done) / 60:.0f} min", flush=True)

    meta = dict(video=os.path.basename(a.video), fps=vfps, analysis_fps=vfps / step_a, size=(w, h),
                H={g: v['H'] for g, v in mapper.goals.items()}, teams=list(TEAMS), skip=skip, max_focus=a.max_focus)
    with gzip.open(os.path.join(a.out, 'detections.pkl.gz'), 'wb') as f:
        pickle.dump(dict(meta=meta, frames=frames), f)
    print(f"\nDone. {n_det} analysed frames ({n_det / max(1e-6, vfps / step_a) / 60:.1f} min of play near a goal) "
          f"-> {os.path.join(a.out, 'detections.pkl.gz')}", flush=True)


if __name__ == '__main__':
    main()
