"""Builds ball_nn/check_window_kaggle.ipynb (self-contained Kaggle notebook).

Run:  python ball_nn/build_notebook.py
"""
import json
import os

CELLS = []


def md(s):
    CELLS.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s):
    CELLS.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                  "outputs": [], "source": s.strip("\n")})


md("""
# בדיקת גלאי הכדור על כמה דקות – לפני אימון

מריץ מודל זיהוי כדור על חלון קצר מ-`game.mp4` ומשווה לתיוג הידני.

**Inputs (Add Input):**
1. `tomerzi331/hbs-analyze` – הסרטון
2. dataset עם קבצי התיוג `ball_truth_labels.csv` + `ball_seq_labels.csv`
3. dataset עם המודל שלך (`.pt`) – אם אין, הבדיקה רצה על `exp-2.pt` מ-`fotteballdedector` כ-baseline

**Settings:** Accelerator = GPU, Internet = On (בשביל `pip install ultralytics`).
""")

code("""
# ===== הגדרות =====
START   = "40:00"   # תחילת החלון (mm:ss) – 40:00-42:00 הכי צפוף בתיוגים
DUR     = 120       # שניות
WEIGHTS = None      # נתיב ל-.pt; None = חיפוש אוטומטי ב-/kaggle/input (מעדיף מודל שאינו exp-2.pt)
IMGSZ   = 1280      # רזולוציית הסקה; כדור קטן -> עדיף גדול
CONF    = 0.05      # נמוך בכוונה: רוצים לראות גם מועמדים חלשים
BALL_CLASS = "auto" # id של המחלקה, או auto = כל מחלקה ששמה מכיל ball
RADIUS  = 20        # px – מרחק מקסימלי מהתיוג כדי להיחשב פגיעה
JUMP    = 150       # px – קפיצה של המועמד הראשון בין פריימים
BATCH   = 16
SAVE_OVERLAY = True
OUT = "/kaggle/working/check"
""")

code("""
import subprocess, sys, importlib.util
if importlib.util.find_spec("ultralytics") is None:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics"], check=True)
import ultralytics, torch
print("ultralytics", ultralytics.__version__, "| cuda:", torch.cuda.is_available())
""")

code("""
import glob, os
def find(pattern):
    return sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))

videos = find("game.mp4")
truth  = find("ball_truth_labels.csv")
seq    = find("ball_seq_labels.csv")
pts    = find("*.pt")
print("video :", videos); print("truth :", truth); print("seq   :", seq); print("models:", pts)

assert videos, "חסר game.mp4 – הוסף את tomerzi331/hbs-analyze כ-Input"
assert truth or seq, "חסרים קבצי תיוג – הוסף את ה-dataset של התיוגים כ-Input"
VIDEO = videos[0]

if WEIGHTS is None:
    custom = [p for p in pts if os.path.basename(p) != "exp-2.pt"]
    if custom:
        WEIGHTS = custom[0]
    elif pts:
        WEIGHTS = pts[0]
        print("\\n*** לא נמצא מודל חדש – רץ על", WEIGHTS, "כ-baseline. העלה את המודל שלך כ-dataset והוסף כ-Input. ***\\n")
    else:
        raise FileNotFoundError("לא נמצא קובץ .pt – העלה את המודל כ-dataset והוסף כ-Input")
print("WEIGHTS =", WEIGHTS)
""")

md("## 1. איחוד התיוגים")

code("""
import pandas as pd

def read_truth(p):
    d = pd.read_csv(p, dtype=str).fillna("")
    d.columns = [c.replace("\\\\_", "_").strip() for c in d.columns]
    d = d.apply(lambda s: s.str.strip())
    pos = d[d.verdict.isin(["ok", "point"]) & (d.x != "")]
    neg = d[d.verdict == "none"]
    a = pd.DataFrame({"frame": pos.frame.astype(float).astype(int), "x": pos.x.astype(float), "y": pos.y.astype(float),
                      "visible": 1, "quality": pos.verdict, "height": "", "source": "truth", "ref": pos["id"]})
    b = pd.DataFrame({"frame": neg.frame.astype(float).astype(int), "x": float("nan"), "y": float("nan"),
                      "visible": 0, "quality": "ok", "height": "", "source": "truth", "ref": neg["id"]})
    return pd.concat([a, b])

def read_seq(p):
    d = pd.read_csv(p, dtype=str).fillna("")
    d = d.apply(lambda s: s.str.strip())
    d = d[d.verdict.isin(["ok", "point"]) & (d.x != "")]
    return pd.DataFrame({"frame": d.frame.astype(float).astype(int), "x": d.x.astype(float), "y": d.y.astype(float),
                         "visible": 1, "quality": d.verdict, "height": d.height,
                         "source": "seq" + d.seq.astype(int).map("{:02d}".format), "ref": d["id"]})

parts = [read_truth(p) for p in truth[:1]] + [read_seq(p) for p in seq[:1]]
labels = (pd.concat(parts).drop_duplicates("frame", keep="last")  # רצפים גוברים על כפילויות
            .sort_values("frame").set_index("frame"))
print(len(labels), "frames |", int(labels.visible.sum()), "with ball |", int((labels.visible == 0).sum()), "no ball")
""")

md("## 2. חיתוך החלון מהסרטון (ffmpeg, מדויק לפריים)")

code("""
import json, subprocess
from fractions import Fraction

def to_sec(s):
    t = 0.0
    for p in str(s).split(":"):
        t = t * 60 + float(p)
    return t

info = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                  "stream=width,height,r_frame_rate,nb_frames", "-of", "json", VIDEO],
                                 capture_output=True, text=True).stdout)["streams"][0]
FPS = float(Fraction(info["r_frame_rate"]))
W, H = info["width"], info["height"]
F0 = int(round(to_sec(START) * FPS))
NF = int(round(DUR * FPS))
print(f"{W}x{H} @ {FPS:.3f}fps | frames {F0}..{F0 + NF - 1}")

in_win = labels[(labels.index >= F0) & (labels.index < F0 + NF)]
print("labeled frames in window:", len(in_win), "| air:", int((in_win.height == "air").sum()))
if len(in_win) == 0:
    print("*** אין תיוגים בחלון – בחר START אחר ***")

os.makedirs(OUT, exist_ok=True)
CLIP = f"{OUT}/window.mp4"
# -ss לפני -i + קידוד מחדש = חיתוך מדויק לפריים; פריים 0 בקליפ = F0 בסרטון המקורי
subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", f"{F0 / FPS:.6f}", "-i", VIDEO, "-frames:v", str(NF),
                "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "16", CLIP], check=True)
print("clip ->", CLIP, f"({os.path.getsize(CLIP) / 1e6:.0f} MB)")
""")

md("## 3. הרצת הגלאי")

code("""
import cv2, math, numpy as np
from ultralytics import YOLO

model = YOLO(WEIGHTS)
names = model.names
ball_ids = ([i for i, n in names.items() if "ball" in str(n).lower()] or list(names)) if BALL_CLASS == "auto" else [int(BALL_CLASS)]
print("classes:", names, "-> using", ball_ids)

cap = cv2.VideoCapture(CLIP)
rows, n = [], 0
while True:
    frames = []
    for _ in range(BATCH):
        ok, img = cap.read()
        if not ok:
            break
        frames.append(img)
    if not frames:
        break
    for i, r in enumerate(model.predict(frames, imgsz=IMGSZ, conf=CONF, classes=ball_ids, verbose=False)):
        b = r.boxes
        order = np.argsort(-b.conf.cpu().numpy())
        xywh, cf = b.xywh.cpu().numpy()[order], b.conf.cpu().numpy()[order]
        for rank, (bb, c) in enumerate(zip(xywh, cf)):
            rows.append((F0 + n + i, *bb.tolist(), float(c), rank))
    n += len(frames)
    if n % (BATCH * 40) == 0:
        print(f"{n}/{NF}")
cap.release()
dets = pd.DataFrame(rows, columns=["frame", "x", "y", "w", "h", "conf", "rank"]).astype(
    {"frame": int, "x": float, "y": float, "w": float, "h": float, "conf": float, "rank": int})
dets.to_csv(f"{OUT}/detections.csv", index=False)
print(f"{n} frames, {len(dets)} detections")
""")

md("## 4. תוצאות")

code("""
frames = np.arange(F0, F0 + n)
cnt = dets.groupby("frame").size().reindex(frames, fill_value=0)
top = dets[dets["rank"] == 0].set_index("frame").reindex(frames).astype(float)

jumps = np.hypot(top.x.diff(), top.y.diff())
n_jumps = int((jumps > JUMP).sum())

ev = []
for f, lab in in_win.iterrows():
    d = dets[dets.frame == f]
    row = dict(frame=f, source=lab.source, quality=lab.quality, height=lab.height, visible=lab.visible,
               n_dets=len(d), top_conf=d.conf.max() if len(d) else np.nan)
    if lab.visible:
        dist = np.hypot(d.x - lab.x, d.y - lab.y).to_numpy()
        row.update(label_x=lab.x, label_y=lab.y,
                   nearest_dist=dist.min() if len(d) else np.nan,
                   nearest_rank=int(d["rank"].to_numpy()[dist.argmin()]) if len(d) else np.nan,
                   hit=int(len(d) > 0 and dist.min() <= RADIUS),
                   top1_hit=int(len(d) > 0 and dist[d["rank"].to_numpy() == 0][0] <= RADIUS))
    ev.append(row)
ev = pd.DataFrame(ev)
ev.to_csv(f"{OUT}/labeled_eval.csv", index=False)

vis, nov = ev[ev.visible == 1], ev[ev.visible == 0]
print("=" * 50)
print("model:", os.path.basename(WEIGHTS), "| window:", START, f"+{DUR}s | imgsz", IMGSZ, "| conf", CONF)
print(f"frames with 0 / 1 / 2+ candidates: {(cnt == 0).mean():.1%} / {(cnt == 1).mean():.1%} / {(cnt >= 2).mean():.1%}")
print(f"top-1 jumps > {JUMP}px: {n_jumps} ({n_jumps / n * 100:.1f} per 100 frames)")
if len(vis):
    print(f"labeled frames with ball: {len(vis)}")
    print(f"  recall (any det within {RADIUS}px): {vis.hit.mean():.1%}")
    print(f"  top-1 hit:                    {vis.top1_hit.mean():.1%}")
    for h in ["ground", "air"]:
        s = vis[vis.height == h]
        if len(s):
            print(f"  recall [{h}]: {s.hit.mean():.1%} (n={len(s)})")
    s = vis[vis.quality == "ok"]
    print(f"  median error on hits (ok labels): {s[s.hit == 1].nearest_dist.median():.1f}px")
if len(nov):
    print(f"'no ball' frames: {len(nov)}, with a detection: {(nov.n_dets > 0).sum()}")
print("=" * 50)
display(vis.groupby("source")[["hit", "top1_hit"]].agg(["mean", "count"]).round(2) if len(vis) else ev)
""")

code("""
import matplotlib.pyplot as plt
fig, ax = plt.subplots(3, 1, figsize=(14, 9), sharex=True)
t = frames / FPS
ax[0].plot(t, top.x, ".", ms=2, label="top-1 x"); ax[0].plot(in_win.index / FPS, in_win.x, "g+", label="label x"); ax[0].set_ylabel("x"); ax[0].legend()
ax[1].plot(t, top.y, ".", ms=2, label="top-1 y"); ax[1].plot(in_win.index / FPS, in_win.y, "g+", label="label y"); ax[1].set_ylabel("y"); ax[1].invert_yaxis()
ax[2].plot(t, cnt, lw=.7); ax[2].set_ylabel("# candidates"); ax[2].set_xlabel("time in game [s]")
plt.tight_layout(); plt.savefig(f"{OUT}/timeline.png", dpi=100); plt.show()
if len(vis):
    vis.nearest_dist.clip(upper=200).hist(bins=40); plt.axvline(RADIUS, c="r"); plt.xlabel("distance label -> nearest detection [px] (clipped 200)"); plt.show()
""")

md("### פספוסים – איך הם נראים (ירוק = תיוג, אדום = זיהויים)")

code("""
def frame_img(f):
    cap = cv2.VideoCapture(CLIP); cap.set(cv2.CAP_PROP_POS_FRAMES, f - F0); ok, img = cap.read(); cap.release()
    return img

def draw(img, f, crop=True):
    for _, d in dets[dets.frame == f].head(5).iterrows():
        x0, y0 = int(d.x - d.w / 2), int(d.y - d.h / 2)
        cv2.rectangle(img, (x0, y0), (int(x0 + d.w), int(y0 + d.h)), (0, 0, 255), 2 if d["rank"] == 0 else 1)
    lab = labels.loc[f] if f in labels.index else None
    if lab is not None and lab.visible:
        cx, cy = int(lab.x), int(lab.y)
        cv2.circle(img, (cx, cy), RADIUS, (0, 255, 0), 1)
        if crop:
            img = img[max(cy - 150, 0):cy + 150, max(cx - 250, 0):cx + 250]
    return img[:, :, ::-1]

miss = vis[vis.hit == 0].head(8) if len(vis) else []
if len(miss):
    fig, axs = plt.subplots(2, 4, figsize=(18, 6))
    for a_, (_, r) in zip(axs.flat, miss.iterrows()):
        a_.imshow(draw(frame_img(r.frame), r.frame)); a_.set_title(f"{r.frame} {r.source} {r.height}"); a_.axis("off")
    plt.tight_layout(); plt.show()
else:
    print("no misses to show")
""")

code("""
if SAVE_OVERLAY:
    cap = cv2.VideoCapture(CLIP)
    tmp = f"{OUT}/overlay_raw.mp4"
    wr = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    by_f = {f: g for f, g in dets.groupby("frame")}
    for i in range(n):
        ok, img = cap.read()
        if not ok:
            break
        f = F0 + i
        for _, d in by_f.get(f, pd.DataFrame()).head(5).iterrows():
            x0, y0 = int(d.x - d.w / 2), int(d.y - d.h / 2)
            cv2.rectangle(img, (x0, y0), (int(x0 + d.w), int(y0 + d.h)), (0, 0, 255), 3 if d["rank"] == 0 else 1)
            cv2.putText(img, f"{d.conf:.2f}", (x0, y0 - 4), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 255), 1)
        if f in in_win.index and in_win.loc[f].visible:
            cv2.circle(img, (int(in_win.loc[f].x), int(in_win.loc[f].y)), RADIUS, (0, 255, 0), 2)
        cv2.putText(img, f"frame {f}  t={f / FPS:.1f}s", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        wr.write(img)
    wr.release(); cap.release()
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", tmp, "-c:v", "libx264", "-crf", "23", "-pix_fmt", "yuv420p",
                    f"{OUT}/overlay.mp4"], check=True)
    os.remove(tmp)
os.remove(CLIP)  # לא לשמור את הקליפ הגולמי בפלט
print(sorted(os.listdir(OUT)))
""")

md("""
## איך לקרוא את התוצאה
| תוצאה | משמעות | צעד הבא |
|---|---|---|
| recall גבוה (>85%), top-1 נמוך | הגלאי רואה את הכדור אבל גם הרבה זבל | מעקב (Kalman / מסלול) – בלי אימון |
| recall נמוך רק ב-air / כדור מהיר | כדור מטושטש, פריים בודד לא מספיק | רשת זמנית (כמה פריימים רצופים) |
| recall נמוך בכל מקום | הגלאי לא מתאים למצלמה | fine-tune על התיוגים / IMGSZ גדול יותר |
| הרבה זיהויים ב-'no ball' | false positives | להעלות CONF, ואז מעקב |

**בדיקת יישור:** ב-`overlay.mp4` העיגול הירוק צריך לשבת על הכדור. אם הוא מאחר/מקדים בקבוע – יש היסט פריימים בין התיוג לסרטון, וצריך לתקן לפני כל מסקנה.
""")

nb = {"cells": CELLS, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
out = os.path.join(os.path.dirname(__file__), "check_window_kaggle.ipynb")
with open(out, "w", encoding="utf-8") as fh:
    json.dump(nb, fh, ensure_ascii=False, indent=1)
print("wrote", out)
