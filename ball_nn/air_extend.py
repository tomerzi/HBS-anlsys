"""CPU: continue the track into gaps where the detectors lose the ball - mostly a ball in the air.

A high ball is seen against trees / wall / sky; YOLO and ballnet hardly fire there (trained on balls on
the grass), but the ball itself is clearly visible: a small bright blob that moves relative to the
background. For each gap in track.csv (status none):
  1. decode the gap (+ a little context), estimate camera motion (scene.CameraMotion)
  2. per frame: blobs = white top-hat (small, bright, low saturation) AND moving relative to the
     camera-compensated frames t-2 / t+2
  3. walk forward from the last tracked point and backward from the next one: predict with the current
     velocity, take the nearest blob (gated), allow a few missed frames
  4. accept: if forward and backward walks MEET -> the whole gap is filled ("air");
     otherwise only a short, smooth one-sided piece (--one-side frames)
Starting from a known ball position is what makes the noisy blob detector safe to use.

Frames that may be filled: no ball, or a tracked point outside the pitch (a ball in the air is drawn
above the touchline, a spare ball lies there too - the walk from the pitch decides). Short chains of
medium candidates inside the pitch that the tracker rejected become extra anchors ("seed").
Unfilled frames keep their original value.

    python air_extend.py --video game.mp4 --track pp/track.csv --cands pp/cands_annotated.csv --out pp/track_air.csv
"""
import argparse, json, os, subprocess, sys, time
from fractions import Fraction

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scene import CameraMotion  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--video", required=True); ap.add_argument("--track", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--max-gap", type=int, default=300, help="longer gaps (ball out of play / off camera) are skipped")
ap.add_argument("--gate", type=float, default=22, help="px around the prediction")
ap.add_argument("--max-miss", type=int, default=4)
ap.add_argument("--meet-px", type=float, default=15)
ap.add_argument("--one-side", type=int, default=20, help="max frames accepted from a walk that does not meet the other one")
ap.add_argument("--smooth-px", type=float, default=6, help="one-sided: max |acceleration| px/frame^2")
ap.add_argument("--cands", required=True, help="cands_annotated.csv from postprocess.py (score, inside, penalty)")
ap.add_argument("--seed-score", type=float, default=0.4); ap.add_argument("--seed-len", type=int, default=3)
ap.add_argument("--bridge", type=int, default=8, help="max frames between the two walks to still join them")
ap.add_argument("--bridge-speed", type=float, default=40, help="px/frame allowed across that bridge")
ap.add_argument("--frames", default="", help="only gaps overlapping this frame range a-b (testing)")
args = ap.parse_args()

info = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                  "stream=width,height,r_frame_rate", "-of", "json", args.video],
                                 capture_output=True, text=True, check=True).stdout)["streams"][0]
FPS = float(Fraction(info["r_frame_rate"])); W, H = info["width"], info["height"]
KER = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))


def decode(f0, n):
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-ss", f"{f0 / FPS:.6f}", "-i", args.video, "-frames:v", str(n),
                          "-an", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
    out = []
    for _ in range(n):
        b = p.stdout.read(W * H * 3)
        if len(b) < W * H * 3:
            break
        out.append(np.frombuffer(b, np.uint8).reshape(H, W, 3))
    p.kill()
    return out


def blobs_window(imgs):
    """returns (A, blobs): A[k] 3x3 frame k-1 -> k, blobs[k] = array of (x, y)"""
    cm = CameraMotion(); A = []
    for im in imgs:
        M, _ = cm.update(im); A.append(np.vstack([M, [0, 0, 1]]))
    grays = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in imgs]

    def T(a, b):                                    # frame a -> frame b
        M = np.eye(3)
        for k in range(min(a, b) + 1, max(a, b) + 1):
            M = A[k] @ M
        return M if a < b else np.linalg.inv(M)
    B = [np.zeros((0, 2))] * len(imgs)
    for k in range(2, len(imgs) - 2):
        g = grays[k].astype(np.int16)
        th = cv2.morphologyEx(grays[k], cv2.MORPH_TOPHAT, KER).astype(np.int16)
        mot = None
        for j in (k - 2, k + 2):
            w = cv2.warpAffine(grays[j], T(j, k)[:2], (W, H)).astype(np.int16)
            d = np.abs(g - w); mot = d if mot is None else np.minimum(mot, d)
        sat = cv2.cvtColor(imgs[k], cv2.COLOR_BGR2HSV)[..., 1]
        m = ((th > 30) & (mot > 25) & (sat < 90) & (g > 120)).astype(np.uint8)
        n, _, st, cen = cv2.connectedComponentsWithStats(m, 8)
        ok = [i for i in range(1, n) if 4 <= st[i, 4] <= 150 and st[i, 2] <= 16 and st[i, 3] <= 16
              and max(st[i, 2], st[i, 3]) <= 2.5 * min(st[i, 2], st[i, 3])]
        B[k] = cen[ok] if ok else np.zeros((0, 2))
    return A, B


def walk(A, B, k, p, v, step, k_end):
    """from window index k (position p, velocity v px/frame in walk direction) towards k_end"""
    path, miss = {}, 0
    while (k + step - k_end) * step <= 0:
        k2 = k + step
        if not (2 <= k2 < len(B) - 2):
            break
        M = A[k2] if step > 0 else np.linalg.inv(A[k])           # camera move k -> k2
        p = M[:2, :2] @ p + M[:2, 2]
        pred = p + v
        c = B[k2]
        d = np.hypot(c[:, 0] - pred[0], c[:, 1] - pred[1]) if len(c) else np.array([])
        i = int(np.argmin(d)) if len(d) else -1
        if i >= 0 and d[i] < args.gate * (1 + 0.5 * miss):
            q = c[i]; v = 0.3 * v + 0.7 * (q - p); p = q; miss = 0; path[k2] = (q[0], q[1], True)
        else:
            p = pred; miss += 1; path[k2] = (p[0], p[1], False)
            if miss > args.max_miss:
                break
        k = k2
    while path and not path[max(path) if step > 0 else min(path)][2]:     # drop trailing misses
        del path[max(path) if step > 0 else min(path)]
    return path


def smooth_prefix(path, step):
    ks = sorted(path, reverse=step < 0)
    pts = np.array([path[k][:2] for k in ks])
    n = len(ks)
    for i in range(2, len(ks)):
        if np.hypot(*(pts[i] - 2 * pts[i - 1] + pts[i - 2])) > args.smooth_px:
            n = i - 1; break
    return {k: path[k] for k in ks[:min(n, args.one_side)]}


tr = pd.read_csv(args.track)
fr = tr.frame.values; X = tr.x.values.copy(); Y = tr.y.values.copy(); st = tr.status.values.astype(object).copy()
pos = {f: i for i, f in enumerate(fr)}
orig_st = st.copy()
# --- which frames may be (re)filled: no ball, or a tracked point OUTSIDE the pitch (spare ball / wall) ---
ca = pd.read_csv(args.cands)
cg = {f: g for f, g in ca.groupby("frame")}
repl = np.zeros(len(tr), bool)
for i, f in enumerate(fr):
    if st[i] == "none":
        repl[i] = True
    elif f in cg:
        g = cg[f]; d = np.hypot(g.x.values - X[i], g.y.values - Y[i]); k = int(np.argmin(d))
        repl[i] = d[k] < 3 and g.inside.values[k] == 0
# --- seeds: short chains of medium candidates inside the pitch in those frames (the tracker found them too weak) ---
good = ca[(ca.score >= args.seed_score) & (ca.inside == 1) & (ca.penalty == 0)]
gg = {f: g[["x", "y", "score"]].values for f, g in good.groupby("frame")}
i = 0
while i < len(tr):
    if not repl[i] or fr[i] not in gg:
        i += 1; continue
    # greedy chain from the best candidate of this frame
    c = gg[fr[i]][np.argmax(gg[fr[i]][:, 2])]; chain = [(i, c)]
    j = i + 1
    while j < len(tr) and repl[j] and fr[j] == fr[j - 1] + 1 and fr[j] in gg:
        cand = gg[fr[j]]; d = np.hypot(cand[:, 0] - chain[-1][1][0], cand[:, 1] - chain[-1][1][1])
        if d.min() > 40:
            break
        chain.append((j, cand[int(np.argmin(d))])); j += 1
    if len(chain) >= args.seed_len:
        for k, c in chain:
            X[k], Y[k], st[k] = c[0], c[1], "seed"; repl[k] = False
    i = j if len(chain) > 1 else i + 1
gaps, i = [], 0
while i < len(tr):
    if repl[i]:
        j = i
        while j + 1 < len(tr) and repl[j + 1] and fr[j + 1] == fr[j] + 1:
            j += 1
        gaps.append((i, j)); i = j + 1
    else:
        i += 1
if args.frames:
    a, b = map(int, args.frames.split("-"))
    gaps = [g for g in gaps if fr[g[1]] >= a and fr[g[0]] <= b]
gaps = [g for g in gaps if g[1] - g[0] + 1 <= args.max_gap]
print(f"{len(gaps)} gaps, {sum(b - a + 1 for a, b in gaps)} frames, {(st == 'seed').sum()} seed frames", flush=True)
anch = lambda i: not repl[i]                                              # noqa: E731

new_st, newx, newy = st.copy(), X.copy(), Y.copy()
t0 = time.time(); stats = dict(meet=0, one_side=0, frames=0)
for gi, (i, j) in enumerate(gaps):
    has_a = i >= 2 and anch(i - 1) and anch(i - 2) and fr[i - 1] == fr[i] - 1
    has_b = j + 2 < len(tr) and anch(j + 1) and anch(j + 2) and fr[j + 1] == fr[j] + 1
    if not (has_a or has_b):
        continue
    f0 = fr[i] - 4; imgs = decode(f0, fr[j] - fr[i] + 9)                 # window index k <-> frame f0 + k
    if len(imgs) < 6:
        continue
    A, B = blobs_window(imgs)
    K = lambda f: f - f0                                                   # noqa: E731
    fw = walk(A, B, K(fr[i - 1]), np.array([X[i - 1], Y[i - 1]]), np.array([X[i - 1] - X[i - 2], Y[i - 1] - Y[i - 2]]),
              1, K(fr[j])) if has_a else {}
    bw = walk(A, B, K(fr[j + 1]), np.array([X[j + 1], Y[j + 1]]), np.array([X[j + 1] - X[j + 2], Y[j + 1] - Y[j + 2]]),
              -1, K(fr[i])) if has_b else {}
    if os.environ.get("DBG"): print("FW", {f0+k: (round(v[0]), round(v[1]), v[2]) for k, v in sorted(fw.items())}); print("BW", {f0+k: (round(v[0]), round(v[1]), v[2]) for k, v in sorted(bw.items())})
    meet = None
    for k in sorted(set(fw) & set(bw)):
        if fw[k][2] and bw[k][2] and np.hypot(fw[k][0] - bw[k][0], fw[k][1] - bw[k][1]) < args.meet_px:
            meet = k; break
    if meet is None and fw and bw:                       # short hole between the two walks -> bridge it
        ke, kb = max(fw), min(bw)
        if 0 < kb - ke <= args.bridge and np.hypot(fw[ke][0] - bw[kb][0], fw[ke][1] - bw[kb][1]) <= args.bridge_speed * (kb - ke):
            for k in range(ke + 1, kb):
                a_ = (k - ke) / (kb - ke)
                fw[k] = (fw[ke][0] + a_ * (bw[kb][0] - fw[ke][0]), fw[ke][1] + a_ * (bw[kb][1] - fw[ke][1]), False)
            meet = kb - 1
    if meet is not None and min(fw) == K(fr[i]) and max(bw) == K(fr[j]):
        fill = {k: v for k, v in fw.items() if k <= meet}; fill.update({k: v for k, v in bw.items() if k > meet})
        stats["meet"] += 1
    else:
        fill = {}
        if fw: fill.update(smooth_prefix(fw, 1))
        if bw: fill.update(smooth_prefix(bw, -1))
        stats["one_side"] += bool(fill)
    for k, (x, y, hit) in fill.items():
        f = f0 + k
        if f in pos and repl[pos[f]]:
            new_st[pos[f]] = "air"; newx[pos[f]] = x; newy[pos[f]] = y; stats["frames"] += 1
    if gi % 20 == 0:
        print(f"gap {gi + 1}/{len(gaps)}  {stats}  {time.time() - t0:.0f}s", flush=True)
out = tr.copy(); out["status"] = new_st; out["x"] = np.round(newx, 1); out["y"] = np.round(newy, 1)
out.to_csv(args.out, index=False)
print("done", stats, f"{time.time() - t0:.0f}s")
