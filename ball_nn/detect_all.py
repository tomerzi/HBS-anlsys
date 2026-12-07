"""GPU stage: every ball candidate in the whole video (or in one window) -> cands.csv

For each frame it stores ALL candidates, not a decision:
    frame, x, y, yolo, net, grass, src
      yolo  = YOLO A confidence (0 if the candidate comes only from ballnet)
      net   = ballnet heat around the point (0..1)
      grass = fraction of grass around the point (pitch_mask.GrassMap); low = running track / wall / sky
      src   = y (YOLO box) | n (ballnet peak that YOLO did not have)
Choosing the ball (tracking, off-pitch penalty, gap filling) is done afterwards on the CPU by
postprocess.py, so it can be tuned and re-run for free.

Resumable: progress is in OUT/progress.txt; re-running continues after the last finished frame.

    python detect_all.py --video game.mp4 --yolo ball_A_ours.pt --ballnet best.pt --out out/  [--ranges 90-2910,3690-6850]
"""
import argparse, json, os, subprocess, sys, time
from fractions import Fraction

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pitch_mask import GrassMap  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--video", required=True)
ap.add_argument("--yolo", required=True)
ap.add_argument("--ballnet", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--ranges", default="90-2910,3690-6850", help="seconds, comma separated (default: both halves of play)")
ap.add_argument("--imgsz", type=int, default=1536)
ap.add_argument("--conf", type=float, default=0.05)
ap.add_argument("--max-cands", type=int, default=10)
ap.add_argument("--net-peaks", type=int, default=3)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--allow-cpu", action="store_true", help="otherwise: exit(2) when CUDA is not available")
ap.add_argument("--min-fps", type=float, default=0, help="exit(3) if slower than this after 2000 frames (protects paid GPU time)")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
if DEV == "cpu" and not args.allow_cpu:
    print("ERROR: CUDA not available (broken GPU host?) - refusing to run on CPU", flush=True); sys.exit(2)
HALF = DEV == "cuda"


# ---------------- ballnet (same architecture as ballnet/model.py) ----------------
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


NW, NH = 960, 544
net = TrackNetLite().to(DEV)
net.load_state_dict(torch.load(args.ballnet, map_location=DEV)); net.eval()
if HALF:
    net.half()
from ultralytics import YOLO  # noqa: E402
yolo = YOLO(args.yolo)


def net_input(img):
    """exactly as in training: INTER_AREA resize to 960x544 + JPEG q92 round trip"""
    s = cv2.resize(img, (NW, NH), interpolation=cv2.INTER_AREA)
    return cv2.imdecode(cv2.imencode(".jpg", s, [cv2.IMWRITE_JPEG_QUALITY, 92])[1], cv2.IMREAD_COLOR)


# ---------------- video ----------------
info = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                  "stream=width,height,r_frame_rate", "-of", "json", args.video],
                                 capture_output=True, text=True, check=True).stdout)["streams"][0]
FPS = float(Fraction(info["r_frame_rate"])); W, H = info["width"], info["height"]
SX, SY = W / NW, H / NH
FRAME_BYTES = W * H * 3


def decode(first, n):
    """frames first .. first+n-1 (exact: -ss before -i decodes up to the frame), as BGR arrays"""
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-ss", f"{first / FPS:.6f}", "-i", args.video, "-frames:v", str(n),
                          "-an", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE, bufsize=FRAME_BYTES * 4)
    for _ in range(n):
        buf = p.stdout.read(FRAME_BYTES)
        if len(buf) < FRAME_BYTES:
            break
        yield np.frombuffer(buf, np.uint8).reshape(H, W, 3)
    p.stdout.close(); p.wait()


# ---------------- per batch ----------------
def process(fids, cur, smalls_prev, smalls_cur, smalls_next, out):
    """fids: frame numbers; cur: full frames; smalls_*: ballnet inputs for t-2, t, t+2"""
    x = np.stack([np.concatenate([a, b, c], 2) for a, b, c in zip(smalls_prev, smalls_cur, smalls_next)])
    xt = torch.from_numpy(x).to(DEV).permute(0, 3, 1, 2)
    xt = (xt.half() if HALF else xt.float()) / 255.0
    with torch.no_grad():
        hm = torch.sigmoid(net(xt)[:, 0].float())                                  # B x NH x NW
        pooled = F.max_pool2d(hm[:, None], 7, 1, 3)[:, 0]
        hm_np = hm.cpu().numpy(); peaks_mask = ((hm == pooled) & (hm >= 0.05)).cpu().numpy()
    res = yolo.predict(list(cur), imgsz=args.imgsz, conf=args.conf, verbose=False, half=HALF)
    lines = []
    for i, f in enumerate(fids):
        g = GrassMap(cur[i]); h = hm_np[i]
        L = []
        xywh, cf = res[i].boxes.xywh.cpu().numpy(), res[i].boxes.conf.cpu().numpy()
        for (bx, by, _, _), c in sorted(zip(xywh, cf), key=lambda z: -z[1])[:args.max_cands]:
            hx, hy = int(round(bx / SX)), int(round(by / SY))
            heat = float(h[max(hy - 2, 0):hy + 3, max(hx - 2, 0):hx + 3].max())
            L.append((float(bx), float(by), float(c), heat, "y"))
        ys, xs = np.nonzero(peaks_mask[i])
        order = np.argsort(-h[ys, xs])[:args.net_peaks]
        for k in order:
            px, py, ps = xs[k] * SX, ys[k] * SY, float(h[ys[k], xs[k]])
            if not any((c[0] - px) ** 2 + (c[1] - py) ** 2 < 144 for c in L):
                L.append((px, py, 0.0, ps, "n"))
        for (cx, cy, cyo, cn, src) in L:
            lines.append(f"{f},{cx:.1f},{cy:.1f},{cyo:.3f},{cn:.3f},{g.frac(cx, cy):.2f},{src}\n")
    out.write("".join(lines))


# ---------------- main loop (resumable) ----------------
CANDS = os.path.join(args.out, "cands.csv"); PROG = os.path.join(args.out, "progress.txt")
done_upto = int(open(PROG).read().strip()) if os.path.exists(PROG) else -1
if done_upto < 0:
    with open(CANDS, "w") as o:
        o.write("frame,x,y,yolo,net,grass,src\n")
ranges = [tuple(int(round(float(v) * FPS)) for v in r.split("-")) for r in args.ranges.split(",")]
total = sum(b - a for a, b in ranges)
print(f"{W}x{H} @ {FPS:.3f} | ranges {args.ranges} = {total} frames | device {DEV} half={HALF} | resume after {done_upto}", flush=True)
t0, n_done = time.time(), 0
B = args.batch
with open(CANDS, "a") as out:
    for a, b in ranges:
        a = max(a, done_upto + 1, 2)
        if a >= b:
            continue
        fulls, smalls, fids = [], [], []                  # rolling buffer; frame k needs k-2 and k+2

        def flush(n):
            global n_done
            js = range(2, 2 + n)
            process([fids[j] for j in js], [fulls[j] for j in js], [smalls[j - 2] for j in js],
                    [smalls[j] for j in js], [smalls[j + 2] for j in js], out)
            out.flush()
            with open(PROG, "w") as pg:
                pg.write(str(fids[1 + n]))
            n_done += n
            if n_done % (B * 100) < n:
                el = time.time() - t0
                print(f"{n_done}/{total} frames  {el / 60:.1f} min  {n_done / el:.1f} fps  "
                      f"ETA {(total - n_done) / max(n_done / el, 1e-6) / 60:.0f} min", flush=True)
            del fulls[:n], smalls[:n], fids[:n]
            if args.min_fps and n_done >= 2000 and n_done / (time.time() - t0) < args.min_fps:
                print(f"ERROR: {n_done / (time.time() - t0):.1f} fps < --min-fps {args.min_fps}", flush=True); sys.exit(3)

        for k, img in enumerate(decode(a - 2, b - a + 4)):
            fulls.append(img); smalls.append(net_input(img)); fids.append(a - 2 + k)
            if len(fulls) == B + 4:
                flush(B)
        if len(fulls) > 4:
            flush(len(fulls) - 4)
print(f"done: {n_done} frames in {(time.time() - t0) / 60:.1f} min", flush=True)
with open(os.path.join(args.out, "meta.json"), "w") as m:
    json.dump(dict(fps=FPS, width=W, height=H, ranges=args.ranges, imgsz=args.imgsz, conf=args.conf), m)
