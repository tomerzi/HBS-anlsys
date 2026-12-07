"""Run tracker v2 on the 65 red-in-zone stretches and compare with v1 on the frames the user marked."""
import bisect, collections, json, math, sys
REPO = "/home/claude/tomerzi/hbs-anlsys"
sys.path.insert(0, REPO); sys.path.insert(0, "/home/claude/balltool")
import analyze_events as ae
import track_px

d = ae.load(REPO + "/results/full_match/detections_ballA_red_attacks.pkl.gz")
frames = d["frames"]; Href = d["meta"]["H"]
B = json.load(open("/home/claude/balltool/ball.json")); S = B["stretches"]
M = json.load(open("/home/claude/balltool/marks.json"))
PAD, SAME = 2.0, 15.0

v2 = {}
for st in ae.stretches(frames):
    goal = ae.stretch_goal(st)
    if not goal: continue
    lo, hi = st[0]["t"], st[-1]["t"]
    if not any(s["s"] - PAD <= hi and lo <= s["e"] + PAD for s in S): continue
    for f, b in zip(st, track_px.build(st, goal, Href[goal])):
        if b: v2[round(f["t"], 2)] = b

tot = collections.Counter(); n2 = collections.Counter()
for s in S:
    s["b2"] = []
    for t in s["t"]:
        b = v2.get(t); s["b2"].append([round(b[0]), round(b[1]), 1 if b[2] else 2] if b else 0)
        n2[s["b2"][-1][2] if s["b2"][-1] else 0] += 1
def same(a, b):
    if not a and not b: return True
    if not a or not b: return False
    return math.hypot(a[0] - b[0], a[1] - b[1]) <= SAME
for sid, runs in M.items():
    s = next(x for x in S if x["id"] == sid)
    for i0, i1, v in runs:
        for i in range(i0, i1 + 1):
            a, b = s["b"][i], s["b2"][i]
            tot[(v, "same" if same(a, b) else ("v2 none" if not b else ("v2 detected" if b[2] == 1 else "v2 filled")))] += 1
ok = sum(c for (v, _), c in tot.items() if v == 1); bad = sum(c for (v, _), c in tot.items() if v == 2)
print("marked frames:", ok + bad, "| v1 correct", ok, "| v1 wrong", bad)
print("on frames v1 got RIGHT (%d):" % ok, {k[1]: c for k, c in tot.items() if k[0] == 1})
print("on frames v1 got WRONG (%d):" % bad, {k[1]: c for k, c in tot.items() if k[0] == 2})
n1 = collections.Counter((b[2] if b else 0) for s in S for b in s["b"])
print("all 65 stretches  v1: detected %d filled %d none %d" % (n1[1], n1[2], n1[0]))
print("all 65 stretches  v2: detected %d filled %d none %d" % (n2[1], n2[2], n2[0]))
json.dump(B, open("/home/claude/balltool/ball_v2.json", "w"), separators=(",", ":"))
