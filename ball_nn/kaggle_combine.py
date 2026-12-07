# =====================================================================================
#  השוואה + שילוב: YOLO A  מול  ballnet  מול  שילוב  מול  שילוב + מעקב
#  להדביק כתא אחד במחברת Kaggle.
#
#  Inputs (Add Input):
#    1. tomerzi331/hbs-analyze          (Dataset)  - game.mp4
#    2. tomerzi331/hbs-ball-labels      (Dataset)  - ball_truth_labels.csv + ball_seq_labels.csv
#    3. tomerzi331/notebookb6d5f197cb   (Notebook output) - ball_A_ours.pt  (YOLO A)
#    4. tomerzi331/ballnet-train        (Notebook output) - run/best.pt     (ballnet)
#  Settings: Accelerator = GPU T4, Internet = On
# =====================================================================================

# ---------------- הגדרות ----------------
# כל הגדרה אפשר לדרוס מבחוץ: להגדיר משתנה באותו שם במחברת ולהריץ עם  %run -i
def _cfg(name, default):
    return globals().get(name, default)

START   = _cfg("START", "40:00")   # 40:00-42:00: הכי הרבה תיוגים, וזה בלוק שה-ballnet לא ראה באימון
DUR     = _cfg("DUR", 120)         # שניות
VIDEO   = _cfg("VIDEO", None)      # None = חיפוש game.mp4 ב-SEARCH_ROOTS
YOLO_W  = _cfg("YOLO_W", None)     # None = חיפוש ball_A_ours.pt
BALLNET_W = _cfg("BALLNET_W", None)  # None = חיפוש run/best.pt
TRUTH   = _cfg("TRUTH", None)      # None = חיפוש ball_truth_labels.csv
SEQ     = _cfg("SEQ", None)        # None = חיפוש ball_seq_labels.csv
SEARCH_ROOTS = _cfg("SEARCH_ROOTS", ["/kaggle/input"])
YOLO_IMGSZ, YOLO_CONF, MAX_CANDS = _cfg("YOLO_IMGSZ", 1536), _cfg("YOLO_CONF", 0.05), _cfg("MAX_CANDS", 10)
HIT_PX  = _cfg("HIT_PX", 18)       # פגיעה = עד 18px מהתיוג (כמו באימון של ballnet)
# משקלות השילוב: ציון מועמד = W_YOLO * ביטחון YOLO + W_NET * חום ballnet בנקודה
W_YOLO, W_NET = _cfg("W_YOLO", 0.4), _cfg("W_NET", 0.6)
# מעקב (Viterbi): מחיר קפיצה = min((מרחק/JUMP_PX)^2, JUMP_CAP); מחיר "אין כדור" = NO_BALL_COST
JUMP_PX, JUMP_CAP = _cfg("JUMP_PX", 50.0), _cfg("JUMP_CAP", 6.0)
NO_BALL_COST, SWITCH_COST = _cfg("NO_BALL_COST", 1.05), _cfg("SWITCH_COST", 2.0)
OUT = _cfg("OUT", "/kaggle/working/combine")
SAVE_VIDEO = _cfg("SAVE_VIDEO", True)

# ---------------- התקנות + מציאת קבצים ----------------
import subprocess, sys, importlib.util, glob, os, json, math, time, csv
if importlib.util.find_spec("ultralytics") is None:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics"], check=True)
import numpy as np, pandas as pd, cv2, torch, torch.nn as nn, torch.nn.functional as F
from fractions import Fraction
from ultralytics import YOLO

def find(pat):
    return sorted(p for r in SEARCH_ROOTS for p in glob.glob(f"{r}/**/{pat}", recursive=True))

VIDEO = VIDEO or (find("game.mp4") or [None])[0]
YOLO_W = YOLO_W or (find("ball_A_ours.pt") or [None])[0]
BALLNET_W = BALLNET_W or (find("run/best.pt") or [None])[0]
TRUTH = TRUTH or (find("ball_truth_labels.csv") or [None])[0]
SEQ = SEQ or (find("ball_seq_labels.csv") or [None])[0]
print("video  :", VIDEO); print("yolo A :", YOLO_W); print("ballnet:", BALLNET_W); print("labels :", TRUTH, SEQ)
for n, v in (("game.mp4", VIDEO), ("ball_A_ours.pt", YOLO_W), ("ballnet best.pt", BALLNET_W), ("labels", TRUTH or SEQ)):
    assert v, f"חסר {n} - בדוק את ה-Inputs"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", DEV)
os.makedirs(OUT, exist_ok=True)

# ---------------- ballnet (אותה ארכיטקטורה כמו ballnet/model.py) ----------------
def _block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

class TrackNetLite(nn.Module):
    def __init__(self, cin=9, ch=(32, 64, 128, 256)):
        super().__init__()
        self.e1, self.e2, self.e3, self.e4 = _block(cin, ch[0]), _block(ch[0], ch[1]), _block(ch[1], ch[2]), _block(ch[2], ch[3])
        self.d3, self.d2, self.d1 = _block(ch[3] + ch[2], ch[2]), _block(ch[2] + ch[1], ch[1]), _block(ch[1] + ch[0], ch[0])
        self.head = nn.Conv2d(ch[0], 1, 1)

    def forward(self, x):
        e1 = self.e1(x); e2 = self.e2(F.max_pool2d(e1, 2)); e3 = self.e3(F.max_pool2d(e2, 2)); e4 = self.e4(F.max_pool2d(e3, 2))
        up = lambda a, b: torch.cat([F.interpolate(a, size=b.shape[-2:], mode="bilinear", align_corners=False), b], 1)
        return self.head(self.d1(up(self.d2(up(self.d3(up(e4, e3)), e2)), e1)))

NW, NH = 960, 544                       # קלט הרשת; הסרטון 1920x1080
net = TrackNetLite().to(DEV)
net.load_state_dict(torch.load(BALLNET_W, map_location=DEV)); net.eval()
yolo = YOLO(YOLO_W)
print("YOLO classes:", yolo.names)

def net_input(img):
    """בדיוק כמו באימון: הקטנה ל-960x544 (INTER_AREA) + JPEG איכות 92."""
    s = cv2.resize(img, (NW, NH), interpolation=cv2.INTER_AREA)
    return cv2.imdecode(cv2.imencode(".jpg", s, [cv2.IMWRITE_JPEG_QUALITY, 92])[1], cv2.IMREAD_COLOR)

# ---------------- חיתוך החלון (מדויק לפריים) ----------------
def to_sec(s):
    t = 0.0
    for p in str(s).split(":"):
        t = t * 60 + float(p)
    return t

info = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                  "stream=width,height,r_frame_rate", "-of", "json", VIDEO],
                                 capture_output=True, text=True).stdout)["streams"][0]
FPS = float(Fraction(info["r_frame_rate"])); W, H = info["width"], info["height"]
SX, SY = W / NW, H / NH
F0, NF = int(round(to_sec(START) * FPS)), int(round(DUR * FPS))
CLIP = f"{OUT}/window.mp4"
# 2 פריימים לפני ו-2 אחרי: ballnet צריך את t-2 ואת t+2
subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", f"{(F0 - 2) / FPS:.6f}", "-i", VIDEO, "-frames:v", str(NF + 4),
                "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "14", CLIP], check=True)
print(f"{W}x{H} @ {FPS:.3f} | frames {F0}..{F0 + NF - 1}")

# ---------------- הרצה: לכל פריים מועמדי YOLO + מפת חום של ballnet ----------------
cap = cv2.VideoCapture(CLIP)
full, small = [], []                     # חלון מתגלגל של 5 פריימים
cands = {}                               # frame -> list of dict(x, y, yolo, net, src)
net_peak = {}                            # frame -> (x, y, score)
t0 = time.time()
for k in range(NF + 4):
    ok, img = cap.read()
    if not ok:
        break
    full.append(img); small.append(net_input(img))
    full, small = full[-5:], small[-5:]
    if len(full) < 5:
        continue
    f = F0 + k - 4                       # הפריים האמצעי בחלון = t (קליפ מתחיל ב-F0-2, הפריים האמצעי הוא k-2)
    cur = full[2]
    # ballnet: t-2, t, t+2
    x = np.concatenate([small[0], small[2], small[4]], 2).transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    with torch.no_grad():
        hm = torch.sigmoid(net(torch.from_numpy(x).to(DEV))[0, 0].float()).cpu().numpy()
    iy, ix = np.unravel_index(hm.argmax(), hm.shape)
    net_peak[f] = (ix * SX, iy * SY, float(hm[iy, ix]))
    # YOLO A על הפריים המלא
    r = yolo.predict(cur, imgsz=YOLO_IMGSZ, conf=YOLO_CONF, verbose=False)[0]
    xywh, cf = r.boxes.xywh.cpu().numpy(), r.boxes.conf.cpu().numpy()
    L = []
    for (bx, by, bw, bh), c in sorted(zip(xywh, cf), key=lambda z: -z[1])[:MAX_CANDS]:
        hx, hy = int(round(bx / SX)), int(round(by / SY))
        heat = float(hm[max(hy - 2, 0):hy + 3, max(hx - 2, 0):hx + 3].max())     # חום ballnet סביב המועמד
        L.append(dict(x=float(bx), y=float(by), yolo=float(c), net=heat, src="yolo"))
    # הפסגה של ballnet היא גם מועמד (אם YOLO פספס את הכדור). אם היא על מועמד YOLO - לא לשכפל
    px, py, ps = net_peak[f]
    if not any(math.hypot(c["x"] - px, c["y"] - py) < 12 for c in L):
        L.append(dict(x=px, y=py, yolo=0.0, net=ps, src="ballnet"))
    for c in L:
        c["score"] = W_YOLO * c["yolo"] + W_NET * c["net"]
    cands[f] = L
    if (k - 4) % 300 == 0:
        print(f"{k - 4}/{NF}  {time.time() - t0:.0f}s", flush=True)
cap.release()
frames = sorted(cands)
print(f"done: {len(frames)} frames in {time.time() - t0:.0f}s")

# ---------------- מעקב: Viterbi על המועמדים ----------------
# בכל פריים בוחרים מועמד אחד או "אין כדור", כך שהמחיר הכולל מינימלי:
#   מחיר מועמד = -log(score)          (מועמד חזק = זול)
#   מחיר קפיצה = (מרחק / 50px)^2      (קפיצה גדולה בין פריימים = יקרה; כדור לא מתפוצץ ממקום למקום)
#   מחיר "אין כדור" = קבוע; מעבר בין "אין כדור" למועמד = SWITCH_COST
def viterbi(frames, cands):
    prev_cost, back = None, []
    for i, f in enumerate(frames):
        L = cands[f]
        emit = np.array([-math.log(max(c["score"], 1e-3)) for c in L] + [NO_BALL_COST])
        if prev_cost is None:
            cost = emit.copy(); bp = np.full(len(emit), -1)
        else:
            P = cands[frames[i - 1]]
            T = np.zeros((len(P) + 1, len(L) + 1))
            for a, pa in enumerate(P):
                for b, cb in enumerate(L):
                    T[a, b] = min((math.hypot(pa["x"] - cb["x"], pa["y"] - cb["y"]) / JUMP_PX) ** 2, JUMP_CAP)
                T[a, len(L)] = SWITCH_COST
            T[len(P), :len(L)] = SWITCH_COST
            tot = prev_cost[:, None] + T
            bp = tot.argmin(0); cost = tot.min(0) + emit
        back.append(bp); prev_cost = cost
    j, path = int(prev_cost.argmin()), []
    for i in range(len(frames) - 1, -1, -1):
        path.append(j); j = int(back[i][j])
    path = path[::-1]
    return {f: (None if j == len(cands[f]) else cands[f][j]) for f, j in zip(frames, path)}

track = viterbi(frames, cands)

# ---------------- 4 שיטות: מה כל אחת אומרת על כל פריים ----------------
def pick_yolo(f, thr=0.25):
    L = [c for c in cands[f] if c["src"] == "yolo"]
    return (L[0]["x"], L[0]["y"]) if L and L[0]["yolo"] >= thr else None

def pick_net(f, thr=0.5):
    x, y, s = net_peak[f]
    return (x, y) if s >= thr else None

def pick_comb(f, thr=0.35):
    c = max(cands[f], key=lambda c: c["score"])
    return (c["x"], c["y"]) if c["score"] >= thr else None

def pick_track(f):
    c = track[f]
    return (c["x"], c["y"]) if c else None

METHODS = {"1 YOLO A": pick_yolo, "2 ballnet": pick_net, "3 combined": pick_comb, "4 combined+track": pick_track}
rows = []
for f in frames:
    r = dict(frame=f, t=round(f / FPS, 3), n_yolo=sum(c["src"] == "yolo" for c in cands[f]))
    for m, fn in METHODS.items():
        p = fn(f); r[m + " x"], r[m + " y"] = (round(p[0], 1), round(p[1], 1)) if p else ("", "")
    rows.append(r)
pd.DataFrame(rows).to_csv(f"{OUT}/positions.csv", index=False)

# ---------------- השוואה לתיוג הידני ----------------
def load_labels():
    out = {}
    if TRUTH:
        d = pd.read_csv(TRUTH, dtype=str).fillna("")
        d.columns = [c.replace("\\_", "_").strip() for c in d.columns]
        for _, r in d.iterrows():
            v = r["verdict"].strip()
            if v in ("ok", "point") and r["x"].strip():
                out[int(float(r["frame"]))] = (float(r["x"]), float(r["y"]), v, "")
            elif v == "none":
                out[int(float(r["frame"]))] = (None, None, "none", "")
    if SEQ:
        d = pd.read_csv(SEQ, dtype=str).fillna("")
        for _, r in d.iterrows():
            v = r["verdict"].strip()
            if v in ("ok", "point") and r["x"].strip():
                out[int(float(r["frame"]))] = (float(r["x"]), float(r["y"]), v, r["height"].strip())
    return out

labels = {f: v for f, v in load_labels().items() if f in cands}
ev = []
for f, (lx, ly, q, h) in labels.items():
    r = dict(frame=f, quality=q, height=h)
    if lx is not None:   # האם בכלל היה ל-YOLO מועמד נכון? (אם כן - הבעיה היא בחירה, לא זיהוי)
        r["yolo_has_right_cand"] = int(any(math.hypot(c["x"] - lx, c["y"] - ly) <= HIT_PX for c in cands[f] if c["src"] == "yolo"))
    for m, fn in METHODS.items():
        p = fn(f)
        r[m] = int(p is None) if lx is None else int(p is not None and math.hypot(p[0] - lx, p[1] - ly) <= HIT_PX)
    ev.append(r)
ev = pd.DataFrame(ev)
ev.to_csv(f"{OUT}/labeled_eval.csv", index=False)

print("=" * 66)
print(f"window {START} +{DUR}s | labeled frames: {len(ev)}  (ball: {(ev.quality != 'none').sum()}, no ball: {(ev.quality == 'none').sum()})")
if len(ev):
    b = ev[ev.quality != "none"]
    print(f"\nYOLO A had a correct candidate (any rank) on {b.yolo_has_right_cand.mean():.1%} of ball frames")
    print("  -> if this is much higher than method 1, the problem is CHOOSING the ball, not seeing it\n")
    tab = pd.DataFrame({m: {"all": ev[m].mean(), "ball 'ok'": b[b.quality == "ok"][m].mean(),
                            "ball 'point'": b[b.quality == "point"][m].mean(),
                            "ground": b[b.height == "ground"][m].mean(), "air": b[b.height == "air"][m].mean(),
                            "no-ball frames": ev[ev.quality == "none"][m].mean()} for m in METHODS}).T
    print((tab * 100).round(1).to_string())
else:
    print("*** אין תיוגים בחלון - בחר START אחר ***")
# יציבות: קפיצות > 150px בין פריימים רצופים (בלי תיוג - על כל החלון)
for m, fn in METHODS.items():
    P = [fn(f) for f in frames]
    j = sum(1 for a, b in zip(P, P[1:]) if a and b and math.hypot(a[0] - b[0], a[1] - b[1]) > 150)
    print(f"{m:18s} ball found in {np.mean([p is not None for p in P]):6.1%} of frames | jumps >150px: {j}")
print("=" * 66)

# ---------------- וידאו לצפייה ----------------
if SAVE_VIDEO:
    cap = cv2.VideoCapture(CLIP); cap.read(); cap.read()          # דילוג על 2 פריימי השוליים
    tmp = f"{OUT}/raw.mp4"
    wr = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W // 2, H // 2))
    trail = []
    for f in frames:
        ok, img = cap.read()
        if not ok:
            break
        for c in cands[f]:
            if c["src"] == "yolo":
                cv2.circle(img, (int(c["x"]), int(c["y"])), 14, (0, 0, 255), 2)              # אדום: מועמדי YOLO
        bx, by, bs = net_peak[f]
        cv2.drawMarker(img, (int(bx), int(by)), (255, 160, 0), cv2.MARKER_CROSS, 26, 3)     # כחול: פסגת ballnet
        if f in labels and labels[f][0] is not None:
            cv2.circle(img, (int(labels[f][0]), int(labels[f][1])), 24, (0, 255, 0), 3)    # ירוק: תיוג
        p = pick_track(f); trail = (trail + [p])[-25:]
        for a, b in zip(trail, trail[1:]):
            if a and b:
                cv2.line(img, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), (0, 200, 255), 3)
        if p:
            cv2.circle(img, (int(p[0]), int(p[1])), 20, (0, 200, 255), 4)                  # כתום: תוצאה סופית
        img = cv2.resize(img, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
        cv2.rectangle(img, (0, 0), (W // 2, 30), (0, 0, 0), -1)
        mm, ss = divmod(f / FPS, 60)
        cv2.putText(img, f"{int(mm)}:{ss:05.2f}  red=YOLO  blue=ballnet  orange=combined+track  green=label",
                    (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        wr.write(img)
    wr.release(); cap.release()
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", tmp, "-c:v", "libx264", "-crf", "25", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", f"{OUT}/overlay.mp4"], check=True)
    os.remove(tmp)
os.remove(CLIP)
print("outputs:", sorted(os.listdir(OUT)))
