import sys, json, gzip, pickle, bisect, time
REPO = "/home/claude/tomerzi/hbs-anlsys"
sys.path.insert(0, REPO)
import analyze_events as ae
d = ae.load(REPO + "/results/full_match/detections_ballA_red_attacks.pkl.gz")
frames = d["frames"]; W, H = d["meta"]["size"]
funnel = json.load(open("/home/claude/aztool/data.json"))
red = funnel["checks"][1]["yes"]              # the 65 stretches with a red player in the greens' assist zone
PAD = 2.0
t0 = time.time()
ball_at = {}                                    # frame time -> (px, py, detected)
for st in ae.stretches(frames):
    goal = ae.stretch_goal(st)
    if not goal: continue
    lo, hi = st[0]["t"], st[-1]["t"]
    if not any(r["s"] - PAD <= hi and lo <= r["e"] + PAD for r in red): continue
    for f, o in zip(st, ae.build(st, goal)):
        if o and o["ball"]:
            b = o["ball"]; ball_at[f["t"]] = (b[2], b[3], bool(b[4]))
print("tracked in", round(time.time() - t0, 1), "s")
ts = [f["t"] for f in frames]
out = []; nf = nb = nfill = 0
for i, r in enumerate(red):
    a, b = bisect.bisect_left(ts, r["s"] - PAD), bisect.bisect_right(ts, r["e"] + PAD)
    T, B, C = [], [], []
    for f in frames[a:b]:
        T.append(round(f["t"], 2))
        bl = ball_at.get(f["t"])
        B.append([round(bl[0]), round(bl[1]), 1 if bl[2] else 2] if bl else 0)
        C.append([[round((c[0] + c[2]) / 2), round((c[1] + c[3]) / 2), round(float(c[4]), 2)] for c in f["balls"]])
        nf += 1; nb += bool(bl); nfill += bool(bl and not bl[2])
    out.append(dict(id="s%02d" % (i + 1), s=r["s"], e=r["e"], h=r["h"], zones=r["zones"], redone=sum(1 for f in frames[a:b] if f.get("ball_redone")), t=T, b=B, c=C))
json.dump(dict(w=W, h=H, fps=d["meta"]["fps"], stretches=out), open("ball.json", "w"), separators=(",", ":"))
print("stretches", len(out), "frames", nf, "with ball", nb, "filled", nfill, "no ball", nf - nb)
print("redone(modelA) frames share", sum(o["redone"] for o in out) / nf)
