"""CPU: add scene context to an existing cands.csv (no GPU needed - only decodes the video).

  - column `inside` per candidate (scene.PitchMask: 1 inside the pitch, 0 outside, -1 unknown)
  - camera.csv: per frame, the 2x3 transform previous frame -> this frame (scene.CameraMotion)

    python scene_features.py --video game.mp4 --cands cands.csv --out cands_scene.csv --camera camera.csv
"""
import argparse, json, os, subprocess, sys, time
from fractions import Fraction

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scene import PitchMask, CameraMotion  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--video", required=True); ap.add_argument("--cands", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--camera", required=True)
args = ap.parse_args()

info = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                  "stream=width,height,r_frame_rate", "-of", "json", args.video],
                                 capture_output=True, text=True, check=True).stdout)["streams"][0]
FPS = float(Fraction(info["r_frame_rate"])); W, H = info["width"], info["height"]
c = pd.read_csv(args.cands)
c["inside"] = -1
frames = np.sort(c.frame.unique())
idx = c.groupby("frame").indices
# contiguous runs of frames -> one decode each
runs, s = [], frames[0]
for a, b in zip(frames, frames[1:]):
    if b != a + 1:
        runs.append((s, a)); s = b
runs.append((s, frames[-1]))
cam_rows, inside = [], c["inside"].values.copy()
X, Y = c.x.values, c.y.values
t0 = time.time(); n = 0
for f0, f1 in runs:
    cm = CameraMotion()
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-ss", f"{f0 / FPS:.6f}", "-i", args.video, "-frames:v", str(f1 - f0 + 1),
                          "-an", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
    for f in range(f0, f1 + 1):
        buf = p.stdout.read(W * H * 3)
        if len(buf) < W * H * 3:
            break
        img = np.frombuffer(buf, np.uint8).reshape(H, W, 3)
        M, n_in = cm.update(img)
        if f > f0:
            cam_rows.append((f, *np.round(M.ravel(), 5), n_in))
        if f in idx:
            pm = PitchMask(img)
            for i in idx[f]:
                inside[i] = pm.inside(X[i], Y[i])
        n += 1
        if n % 1000 == 0:
            print(f"{n}/{len(frames)} frames {n / (time.time() - t0):.0f} fps", flush=True)
    p.kill()
c["inside"] = inside
c.to_csv(args.out, index=False)
pd.DataFrame(cam_rows, columns=["frame", "m00", "m01", "m02", "m10", "m11", "m12", "inliers"]).to_csv(args.camera, index=False)
print("done", n, "frames;", (c.inside == 1).mean().round(3), "of candidates inside")
