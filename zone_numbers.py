"""Players near the attacked goal at the moment of each approved red action.

For every row of results/review/red_assist_zone_actions_index.csv, takes the player detections of the
frame nearest the action start, projects each player's feet onto that goal's pitch coordinates and counts
red and green players in the attacking area (both Assist Zones plus the box between them: |u| <= 29 m,
d <= 21.5 m) and in the action's own zone. Shirt colour per track is averaged over +-1 s.

    python zone_numbers.py      # writes results/review/red_actions_zone_numbers.csv
"""
import bisect
import gzip
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from assist_zone_events import X_IN, X_OUT, DEPTH, project

ROOT = Path(__file__).parent / "results"
WIN = 1.0


def sec(t):
    h, m, s = str(t).split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def main():
    det = pickle.load(gzip.open(ROOT / "full_match" / "detections_players.pkl.gz"))
    frames = det["frames"]
    ts = [f["t"] for f in frames]
    acts = pd.read_csv(ROOT / "review" / "red_assist_zone_actions_index.csv")
    rows = []
    for a in acts.itertuples():
        t = sec(a.start)
        k = min(max(bisect.bisect_left(ts, t), 0), len(ts) - 1)
        if k > 0 and abs(ts[k - 1] - t) < abs(ts[k] - t):
            k -= 1
        # shirt colour per track id over +-WIN s
        col = defaultdict(lambda: np.zeros(2))
        j0, j1 = bisect.bisect_left(ts, t - WIN), bisect.bisect_right(ts, t + WIN)
        for f in frames[j0:j1]:
            for p in f["persons"]:
                col[p[4]] += (p[6], p[7])
        f = frames[k]
        H = f["views"].get(a.goal)
        cnt = {"red_area": 0, "green_area": 0, "red_zone": 0, "green_zone": 0}
        if H is not None and f["persons"]:
            I2W = H[0] if isinstance(H, (tuple, list)) else H
            w = project(I2W, [((p[0] + p[2]) / 2, p[3]) for p in f["persons"]])
            side = 1 if a.zone.endswith("near") else -1
            for p, (u, d) in zip(f["persons"], w):
                c = col[p[4]]
                if c.sum() == 0 or max(c) < 0.12 * (j1 - j0) * 0.5:
                    continue
                team = "red" if c[0] > c[1] else "green"
                if abs(u) <= X_OUT and 0 <= d <= DEPTH:
                    cnt[f"{team}_area"] += 1
                    if X_IN <= side * u <= X_OUT:
                        cnt[f"{team}_zone"] += 1
        rows.append({"n": a.n, "start": a.start, "action": a.action, "zone": a.zone,
                     "frame_dt_s": round(ts[k] - t, 2), "seen": H is not None, **cnt})
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "review" / "red_actions_zone_numbers.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
