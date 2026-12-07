"""
Step 0 check: run the existing ball detector on a few minutes of game.mp4 and
measure it against the manual labels -- before training anything.

What it reports:
  * recall on labeled frames   - labeled ball has a detection within --radius px
  * top-1 hit                  - the highest-confidence detection is the right one
  * false alarms               - detections on frames labeled "no ball"
  * coverage on ALL frames     - share of frames with 0 / 1 / 2+ candidates
  * jumps                      - top-1 moving > --jump px between consecutive frames
                                 (a proxy for identity switches between ball-like objects)
And writes:
  * <out>/detections.csv       - every detection on every frame (frame,x,y,w,h,conf)
  * <out>/labeled_eval.csv     - per labeled frame: label vs nearest detection
  * <out>/overlay.mp4          - green = label, red = detections (top-1 thicker)

Runs on Kaggle/Colab (GPU) or CPU (slow). Needs: ultralytics, opencv-python, numpy.

Example (minutes 40:00-42:00, the densest-labeled window):
  python ball_nn/check_window.py --video /kaggle/input/hbs-analyze/game.mp4 \
      --weights /kaggle/input/fotteballdedector/exp-2.pt \
      --labels labels_merged.csv --start 40:00 --dur 120 --out check_40m
"""
import argparse
import csv
import math
import os
from collections import Counter


def parse_time(s):
    parts = [float(p) for p in str(s).split(":")]
    sec = 0.0
    for p in parts:
        sec = sec * 60 + p
    return sec


def load_labels(path):
    labels = {}
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            labels[int(r["frame"])] = r
    return labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--labels", required=True, help="output of merge_labels.py")
    ap.add_argument("--start", default="40:00", help="mm:ss or seconds")
    ap.add_argument("--dur", type=float, default=120.0, help="seconds")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.05, help="low on purpose: we want to see candidates")
    ap.add_argument("--ball-class", default="auto", help="class id, or 'auto' = any class named *ball*")
    ap.add_argument("--radius", type=float, default=20.0, help="px; match distance to the label")
    ap.add_argument("--jump", type=float, default=150.0, help="px between consecutive frames")
    ap.add_argument("--out", default="check_out")
    ap.add_argument("--no-video", action="store_true")
    a = ap.parse_args()

    import cv2
    from ultralytics import YOLO

    os.makedirs(a.out, exist_ok=True)
    model = YOLO(a.weights)
    names = model.names
    if a.ball_class == "auto":
        ball_ids = [i for i, n in names.items() if "ball" in str(n).lower()] or list(names)
    else:
        ball_ids = [int(a.ball_class)]
    print("model classes:", names, "-> using", ball_ids)

    labels = load_labels(a.labels)
    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    f0 = int(round(parse_time(a.start) * fps))
    f1 = f0 + int(round(a.dur * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    print(f"video {W}x{H} @ {fps:.3f}fps, frames {f0}..{f1}")

    writer = None
    if not a.no_video:
        writer = cv2.VideoWriter(os.path.join(a.out, "overlay.mp4"),
                                 cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

    det_f = open(os.path.join(a.out, "detections.csv"), "w", newline="")
    det_w = csv.writer(det_f)
    det_w.writerow(["frame", "x", "y", "w", "h", "conf", "rank"])

    n_cands = Counter()
    jumps, prev_top = 0, None
    eval_rows = []

    for fr in range(f0, f1):
        ok, img = cap.read()
        if not ok:
            print("video ended at frame", fr)
            break
        res = model.predict(img, imgsz=a.imgsz, conf=a.conf, classes=ball_ids, verbose=False)[0]
        dets = []
        for b, c in zip(res.boxes.xywh.tolist(), res.boxes.conf.tolist()):
            dets.append((b[0], b[1], b[2], b[3], c))
        dets.sort(key=lambda d: -d[4])
        for rank, d in enumerate(dets):
            det_w.writerow([fr, f"{d[0]:.1f}", f"{d[1]:.1f}", f"{d[2]:.1f}", f"{d[3]:.1f}", f"{d[4]:.3f}", rank])

        n_cands[min(len(dets), 2)] += 1
        top = dets[0] if dets else None
        if top and prev_top and math.dist(top[:2], prev_top[:2]) > a.jump:
            jumps += 1
        prev_top = top

        lab = labels.get(fr)
        if lab is not None:
            row = {"frame": fr, "source": lab["source"], "quality": lab["quality"],
                   "visible": int(lab["visible"]), "n_dets": len(dets),
                   "top_conf": f"{top[4]:.3f}" if top else ""}
            if row["visible"]:
                lx, ly = float(lab["x"]), float(lab["y"])
                dists = [math.dist((lx, ly), d[:2]) for d in dets]
                best = min(range(len(dets)), key=lambda i: dists[i]) if dets else None
                row.update(label_x=lx, label_y=ly, height=lab.get("height", ""),
                           nearest_dist=f"{dists[best]:.1f}" if dets else "",
                           nearest_rank=best if dets else "",
                           hit=int(bool(dets) and dists[best] <= a.radius),
                           top1_hit=int(bool(dets) and dists[0] <= a.radius))
            eval_rows.append(row)

        if writer is not None:
            for i, d in enumerate(dets[:5]):
                x0, y0 = int(d[0] - d[2] / 2), int(d[1] - d[3] / 2)
                cv2.rectangle(img, (x0, y0), (int(x0 + d[2]), int(y0 + d[3])), (0, 0, 255), 3 if i == 0 else 1)
                cv2.putText(img, f"{d[4]:.2f}", (x0, y0 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            if lab is not None and int(lab["visible"]):
                cv2.circle(img, (int(float(lab["x"])), int(float(lab["y"]))), int(a.radius), (0, 255, 0), 2)
            cv2.putText(img, f"frame {fr}  t={fr / fps:.1f}s", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            writer.write(img)

    det_f.close()
    if writer is not None:
        writer.release()

    if eval_rows:
        keys = sorted({k for r in eval_rows for k in r})
        with open(os.path.join(a.out, "labeled_eval.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(eval_rows)

    total = sum(n_cands.values())
    vis = [r for r in eval_rows if r["visible"]]
    novis = [r for r in eval_rows if not r["visible"]]
    print("\n=== summary ===")
    print(f"frames processed: {total}")
    if total:
        print(f"frames with 0 / 1 / 2+ candidates: "
              f"{n_cands[0] / total:.1%} / {n_cands[1] / total:.1%} / {n_cands[2] / total:.1%}")
        print(f"top-1 jumps > {a.jump:.0f}px: {jumps}  ({jumps / total * 100:.1f} per 100 frames)")
    if vis:
        print(f"labeled frames with ball: {len(vis)}")
        print(f"  recall (any det within {a.radius:.0f}px): {sum(r['hit'] for r in vis) / len(vis):.1%}")
        print(f"  top-1 hit:                          {sum(r['top1_hit'] for r in vis) / len(vis):.1%}")
        for h in ("ground", "air"):
            sub = [r for r in vis if r.get("height") == h]
            if sub:
                print(f"  recall [{h}]: {sum(r['hit'] for r in sub) / len(sub):.1%}  (n={len(sub)})")
    else:
        print("no labeled frames in this window -- pick another --start")
    if novis:
        print(f"'no ball' frames: {len(novis)}, with a detection: {sum(r['n_dets'] > 0 for r in novis)}")
    print(f"outputs in {a.out}/")


if __name__ == "__main__":
    main()
