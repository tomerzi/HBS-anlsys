"""CPU stage: candidates (cands.csv from detect_all.py) -> one ball position per frame (track.csv)

  1. score      = W_YOLO * yolo + W_NET * net                         (as in kaggle_combine.py)
  2. rules (need `inside` from scene_features.py / detect_all.py, and camera.csv):
       a. a ball outside the pitch loses to a ball inside the pitch
       b. a ball that does not move (relative to the pitch - camera motion removed) loses to a
          moving ball inside the pitch
     Each rule only applies when such a competing ball really exists: score >= GOOD within
     +-WIN frames. Otherwise (throw-in: the game ball is on the running track; set piece: the
     ball is resting) nothing changes.
  3. tracking   : Viterbi over the candidates + "no ball" (jumps are expensive)
  4. gap fill   : a short "no ball" gap between two detections is filled with a curve
                  (cubic Hermite: the speed on both sides is kept, so both ground passes and
                  lofted balls look right); inside the gap, a weak candidate close to the curve
                  is taken ("snap") instead of the curve point.

No GPU, runs on the whole match in about a minute; tune and re-run freely.

    python postprocess.py --cands out/cands.csv --out out/  [--truth ball_truth_labels.csv --seq ball_seq_labels.csv]
"""
import argparse, json, math, os

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--cands", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--truth"); ap.add_argument("--seq")
ap.add_argument("--fps", type=float, default=30000 / 1001)
ap.add_argument("--w-yolo", type=float, default=0.4); ap.add_argument("--w-net", type=float, default=0.6)
ap.add_argument("--jump-px", type=float, default=50.0); ap.add_argument("--jump-cap", type=float, default=6.0)
ap.add_argument("--no-ball", type=float, default=1.05); ap.add_argument("--switch", type=float, default=2.0)
ap.add_argument("--camera", help="camera.csv (for rule b)")
ap.add_argument("--good", type=float, default=0.5, help="a competing ball must have at least this score")
ap.add_argument("--win", type=int, default=20, help="... somewhere within +- this many frames")
ap.add_argument("--sep", type=float, default=80.0, help="the competitor must be this far away (another object)")
ap.add_argument("--min-chain", type=int, default=5, help="... and be part of a track at least this many frames long")
ap.add_argument("--out-cost", type=float, default=3.0); ap.add_argument("--static-cost", type=float, default=3.0)
ap.add_argument("--static-n", type=int, default=20, help="frames without moving (relative to the pitch) = static")
ap.add_argument("--link-px", type=float, default=6.0)
ap.add_argument("--drift-px", type=float, default=8.0, help="static = stays within this distance (relative to the pitch)")
ap.add_argument("--max-gap", type=int, default=45, help="frames (1.5 s)")
ap.add_argument("--max-speed", type=float, default=60.0, help="px per frame")
ap.add_argument("--snap-px", type=float, default=30.0); ap.add_argument("--snap-min", type=float, default=0.1)
ap.add_argument("--hit-px", type=float, default=18.0)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

# ---------------- candidates ----------------
d = pd.read_csv(args.cands)
d["score"] = args.w_yolo * d.yolo + args.w_net * d.net
d = d.sort_values(["frame", "score"], ascending=[True, False])
frames = d.frame.unique()
starts = np.searchsorted(d.frame.values, frames)
ends = np.append(starts[1:], len(d))
XY, SC = d[["x", "y"]].values, d.score.values
INS = d.inside.values if "inside" in d else np.full(len(d), -1)
C = {f: slice(s, e) for f, s, e in zip(frames, starts, ends)}
print(f"{len(frames)} frames, {len(d)} candidates ({len(d) / len(frames):.1f}/frame)")

# ---- static: link each candidate to one in the previous frame after removing the camera motion
RUN = np.zeros(len(d), int)                       # frames in a row this candidate has not moved
ANC = XY.copy().astype(float)                     # position where that run started (current frame coords)
CH = np.zeros(len(d), int)                        # frames in a row this candidate continues a track
if args.camera and os.path.exists(args.camera):
    cam = pd.read_csv(args.camera).set_index("frame")
    CAM = {f: r[["m00", "m01", "m02", "m10", "m11", "m12"]].values.reshape(2, 3) for f, r in cam.iterrows()}
    for f in frames:
        if f - 1 not in C or f not in CAM:
            continue
        p, c = C[f - 1], C[f]
        if p.stop == p.start or c.stop == c.start:
            continue
        P = XY[p] @ CAM[f][:, :2].T + CAM[f][:, 2]    # previous candidates, in this frame's coordinates
        dist = np.hypot(XY[c, None, 0] - P[None, :, 0], XY[c, None, 1] - P[None, :, 1])
        j = dist.argmin(1); dm = dist[np.arange(len(j)), j]
        linked = dm <= args.link_px
        anc = ANC[p.start + j] @ CAM[f][:, :2].T + CAM[f][:, 2]       # where the run started, moved with the camera
        drift = np.hypot(XY[c, 0] - anc[:, 0], XY[c, 1] - anc[:, 1])
        keep = linked & (drift <= args.drift_px)
        RUN[c] = np.where(keep, RUN[p.start + j] + 1, 0)
        ANC[c] = np.where(keep[:, None], anc, XY[c])
        # chain: linked to something in the previous frame (moving balls too: up to MAX_SPEED px)
        CH[c] = np.where(dm <= args.max_speed, CH[p.start + j] + 1, 0)
    print("camera motion: yes")
STATIC = RUN >= args.static_n

# ---- does a competing good ball (a different object: > SEP px away) exist within +-WIN frames?
fi = {f: k for k, f in enumerate(frames)}
comp_in, comp_mov = [], []                       # per frame: positions of good inside balls / of those that move
for f in frames:
    sl = C[f]
    g = (SC[sl] >= args.good) & (INS[sl] == 1) & (CH[sl] >= args.min_chain)    # a real ball track, not a flash
    comp_in.append(XY[sl][g]); comp_mov.append(XY[sl][g & ~STATIC[sl]])
PEN = np.zeros(len(d))
nf = len(frames)
for k, f in enumerate(frames):
    sl = C[f]
    cand_out = INS[sl] == 0; cand_st = STATIC[sl]
    if not (cand_out.any() or cand_st.any()):
        continue
    lo, hi = max(0, k - args.win), min(nf, k + args.win + 1)
    for comp, mask, cost in ((comp_in, cand_out, args.out_cost), (comp_mov, cand_st, args.static_cost)):
        if not mask.any():
            continue
        P = np.concatenate(comp[lo:hi])
        if not len(P):
            continue
        dist = np.hypot(XY[sl, None, 0] - P[None, :, 0], XY[sl, None, 1] - P[None, :, 1]).min(1)
        PEN[sl] += cost * (mask & (dist > args.sep))
d.assign(static_run=RUN, chain=CH, penalty=PEN).to_csv(os.path.join(args.out, "cands_annotated.csv"), index=False)
print(f"rule a (outside) applies to {((INS == 0) & (PEN > 0)).mean():.1%} of candidates, "
      f"rule b (static) to {(STATIC & (PEN > 0)).mean():.1%}; static candidates overall {STATIC.mean():.1%}")


def emission(sl, rules):
    e = -np.log(np.maximum(SC[sl], 1e-3))
    return e + PEN[sl] if rules else e


def viterbi(pitch):
    """returns {frame: candidate row index or -1}"""
    out = {}
    seg = []                                            # contiguous runs of frames
    for f in frames:
        if seg and f != seg[-1][-1] + 1:
            seg.append([f])
        elif seg:
            seg[-1].append(f)
        else:
            seg.append([f])
    for fs in seg:
        prev_cost, prev_xy, back = None, None, []
        for f in fs:
            sl = C[f]
            emit = np.append(emission(sl, pitch), args.no_ball)
            xy = XY[sl]
            if prev_cost is None:
                cost, bp = emit.copy(), np.full(len(emit), -1)
            else:
                n_p, n_c = len(prev_xy), len(xy)
                T = np.full((n_p + 1, n_c + 1), args.switch)
                if n_p and n_c:
                    dist = np.hypot(prev_xy[:, None, 0] - xy[None, :, 0], prev_xy[:, None, 1] - xy[None, :, 1])
                    T[:n_p, :n_c] = np.minimum((dist / args.jump_px) ** 2, args.jump_cap)
                T[n_p, n_c] = 0.0
                tot = prev_cost[:, None] + T
                bp = tot.argmin(0); cost = tot.min(0) + emit
            back.append(bp); prev_cost, prev_xy = cost, xy
        j = int(prev_cost.argmin())
        for i in range(len(fs) - 1, -1, -1):
            sl = C[fs[i]]
            out[fs[i]] = -1 if j == sl.stop - sl.start else sl.start + j
            j = int(back[i][j])
    return out


def to_track(choice):
    return {f: (tuple(XY[i]), "det", float(SC[i])) if i >= 0 else (None, "none", 0.0) for f, i in choice.items()}


def fill_gaps(tr, pitch):
    """Hermite curve through short gaps; snap to a nearby weak candidate when there is one"""
    tr = dict(tr)
    fs = sorted(tr)
    fset = set(fs)
    i = 0
    while i < len(fs):
        if tr[fs[i]][0] is not None:
            i += 1; continue
        j = i
        while j < len(fs) and tr[fs[j]][0] is None and fs[j] == fs[i] + (j - i):
            j += 1
        fa, fb = fs[i] - 1, fs[i] + (j - i)              # frames just before / after the gap
        n = fb - fa
        if fa in fset and fb in fset and tr[fa][0] is not None and tr[fb][0] is not None and n - 1 <= args.max_gap:
            A, B = np.array(tr[fa][0]), np.array(tr[fb][0])
            if np.hypot(*(B - A)) <= args.max_speed * n:
                def vel(f0, f1):                         # velocity from 2 frames earlier/later, if detected
                    if f1 in tr and tr[f1][0] is not None and tr[f1][1] == "det":
                        v = (np.array(tr[f0][0]) - np.array(tr[f1][0])) / (f0 - f1)
                        s = np.hypot(*v)
                        return v * min(1.0, args.max_speed / s) if s > 0 else v
                    return (B - A) / n
                vA, vB = vel(fa, fa - 2), vel(fb, fb + 2)
                for k in range(1, n):
                    s = k / n
                    h00, h10, h01, h11 = 2 * s**3 - 3 * s**2 + 1, s**3 - 2 * s**2 + s, -2 * s**3 + 3 * s**2, s**3 - s**2
                    p = h00 * A + h10 * n * vA + h01 * B + h11 * n * vB
                    f = fa + k
                    best = None
                    if f in C:
                        sl = C[f]
                        dd = np.hypot(XY[sl, 0] - p[0], XY[sl, 1] - p[1])
                        ok = (dd <= args.snap_px) & (SC[sl] >= args.snap_min)
                        if pitch:
                            ok &= PEN[sl] == 0
                        if ok.any():
                            m = sl.start + int(np.argmin(np.where(ok, dd, np.inf)))
                            best = (tuple(XY[m]), "snap", float(SC[m]))
                    tr[f] = best or ((float(p[0]), float(p[1])), "interp", 0.0)
        i = j
    return tr


# ---------------- variants ----------------
V = {}
base = viterbi(pitch=False)
pit = viterbi(pitch=True)
V["track (as before)"] = to_track(base)
V["+ gap fill"] = fill_gaps(to_track(base), pitch=False)
V["+ rules"] = to_track(pit)
V["+ rules + gap fill"] = fill_gaps(to_track(pit), pitch=True)
FINAL = "+ rules + gap fill"

rows = [dict(frame=f, t=round(f / args.fps, 3), x=round(p[0], 1) if p else "", y=round(p[1], 1) if p else "",
             status=s, score=round(sc, 3)) for f, (p, s, sc) in sorted(V[FINAL].items())]
pd.DataFrame(rows).to_csv(os.path.join(args.out, "track.csv"), index=False)
# all variants side by side, plus the grass value of the chosen candidate (for checking the off-pitch rule)
gr_of = {f: (INS[i] if i >= 0 else np.nan) for f, i in base.items()}
vrows = []
for f in frames:
    r = dict(frame=f, t=round(f / args.fps, 2), base_inside=gr_of[f])
    for k, (name, tr) in enumerate(V.items()):
        p = tr[f][0]
        r[f"v{k}_x"], r[f"v{k}_y"] = (round(p[0], 1), round(p[1], 1)) if p else (np.nan, np.nan)
    vrows.append(r)
pd.DataFrame(vrows).to_csv(os.path.join(args.out, "variants.csv"), index=False)


# ---------------- evaluation ----------------
def load_labels():
    out = {}
    if args.truth and os.path.exists(args.truth):
        t = pd.read_csv(args.truth, dtype=str).fillna("")
        t.columns = [c.replace("\\_", "_").strip() for c in t.columns]
        for _, r in t.iterrows():
            v = r["verdict"].strip()
            if v in ("ok", "point") and r["x"].strip():
                out[int(float(r["frame"]))] = (float(r["x"]), float(r["y"]), v, "")
            elif v == "none":
                out[int(float(r["frame"]))] = (None, None, "none", "")
    if args.seq and os.path.exists(args.seq):
        t = pd.read_csv(args.seq, dtype=str).fillna("")
        for _, r in t.iterrows():
            v = r["verdict"].strip()
            if v in ("ok", "point") and r["x"].strip():
                out[int(float(r["frame"]))] = (float(r["x"]), float(r["y"]), v, r["height"].strip())
    return out


report = []
labels = {f: v for f, v in load_labels().items() if f in C}
fps = args.fps
if labels:
    ev = []
    for f, (lx, ly, q, h) in sorted(labels.items()):
        r = dict(frame=f, t=round(f / fps, 2), quality=q, height=h or "?")
        if lx is not None:
            sl = C[f]
            r["any_cand"] = int((np.hypot(XY[sl, 0] - lx, XY[sl, 1] - ly) <= args.hit_px).any())
        for name, tr in V.items():
            p = tr[f][0]
            r[name] = int(p is None) if lx is None else int(p is not None and math.hypot(p[0] - lx, p[1] - ly) <= args.hit_px)
        ev.append(r)
    ev = pd.DataFrame(ev)
    ev.to_csv(os.path.join(args.out, "labeled_eval.csv"), index=False)
    b = ev[ev.quality != "none"]
    report.append(f"labeled frames: {len(ev)} (ball {len(b)}, no ball {len(ev) - len(b)})")
    report.append(f"some candidate (YOLO or ballnet) within {args.hit_px:.0f}px of the label: {b.any_cand.mean():.1%}")
    tab = pd.DataFrame({n: {"ball frames": b[n].mean(), "ground": b[b.height == "ground"][n].mean(),
                            "air": b[b.height == "air"][n].mean(), "'point'": b[b.quality == "point"][n].mean(),
                            "no-ball frames": ev[ev.quality == "none"][n].mean()} for n in V}).T
    report.append((tab * 100).round(1).to_string())
for name, tr in V.items():
    fs = sorted(tr); P = [tr[f][0] for f in fs]
    jumps = sum(1 for f0, f1, a, b_ in zip(fs, fs[1:], P, P[1:]) if f1 == f0 + 1 and a and b_ and math.hypot(a[0] - b_[0], a[1] - b_[1]) > 150)
    st = pd.Series([tr[f][1] for f in fs]).value_counts(normalize=True)
    report.append(f"{name:24s} ball in {np.mean([p is not None for p in P]):6.1%} of frames "
                  f"(det {st.get('det', 0):.1%}, snap {st.get('snap', 0):.1%}, interp {st.get('interp', 0):.1%}) | jumps >150px: {jumps}")
txt = "\n".join(report)
print(txt)
open(os.path.join(args.out, "report.txt"), "w").write(txt + "\n")
json.dump(vars(args), open(os.path.join(args.out, "params.json"), "w"), indent=1)
