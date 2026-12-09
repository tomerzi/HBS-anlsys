"""Contact sheets for a visual check (a VLM looks at them): each player near the goal, with the pose-based gaze arrow."""
import os, sys, pickle, subprocess, cv2, numpy as np
sys.argv = [sys.argv[0], '--out', 'x']
import demo_wide as W
dm, dac, ae, ptk = W.dm, W.dac, W.ae, W.ptk
OUT = sys.argv_out = '/tmp/claude-0/s/997614822721/scratchpad/vlm'; os.makedirs(OUT, exist_ok=True)
ball = dm.Ball(); W.load_shot(os.path.join(dm.ROOT, 'demo', 'clip_shot.pkl'))
d = ae.load(dm.DET); d = dict(d, frames=[f for f in d['frames'] if 920 < f['t'] < 945])
tr = dac.Track(d); ev = dm.find_touches(ball, tr); t0 = ball.ts[0]; dm.T_START = t0
dm.PER = pickle.load(open(dm.PLAYERS, 'rb')); W.GAZE = pickle.load(open(W.GAZE_PKL, 'rb'))
def read(t):
    k = int(round((t - t0) * W.FPS))
    r = subprocess.run(['ffmpeg', '-loglevel', 'error', '-i', W.SR_CLIP, '-vf', f'select=eq(n\\,{k})', '-frames:v', '1',
                        '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'], capture_output=True)
    return np.frombuffer(r.stdout, np.uint8).reshape(1080, 1920, 3).copy()
meta = {}
for t in [float(x) for x in os.environ.get('TIMES', '929.5 931 932.5 934 935.5 936.9').split()]:
    st = W.state(tr, ball, ev, t); img = read(t); tiles = []
    for tid, tm, u, dd, box in st['players']:
        if dd > 32: continue
        x1, y1, x2, y2 = [int(v) for v in box[:4]]; h = y2 - y1
        cx = (x1 + x2) // 2; s = int(h * 1.1)
        X1, Y1 = max(cx - s, 0), max(y1 - int(h * 0.5), 0); X2, Y2 = min(cx + s, 1920), min(y2 + int(h * 0.4), 1080)
        c = cv2.resize(img[Y1:Y2, X1:X2], None, fx=240 / (Y2 - Y1), fy=240 / (Y2 - Y1), interpolation=cv2.INTER_CUBIC)
        v = st['gaze'].get(tid)
        if v is not None:
            p0 = dm.to_img(st['W2I'], u, dd); p1 = dm.to_img(st['W2I'], u + 2.5 * v[0], dd + 2.5 * v[1])
            sc = 240 / (Y2 - Y1)
            a = (int((p0[0] - X1) * sc), int((p0[1] - Y1) * sc)); b = (int((p1[0] - X1) * sc), int((p1[1] - Y1) * sc))
            cv2.arrowedLine(c, a, b, (0, 255, 255), 2, cv2.LINE_AA, tipLength=0.2)
        c = c[:, :min(c.shape[1], 300)]; c = cv2.copyMakeBorder(c, 30, 4, 4, 4 + max(0, 300 - c.shape[1]), cv2.BORDER_CONSTANT)
        cv2.putText(c, f'{tid} {tm} {st["looks_at"].get(tid, "-")}', (4, 22), 0, 0.6, (255, 255, 255), 2)
        tiles.append(c[:, :308]); meta[(t, tid)] = dict(tm=tm, u=u, d=dd, gaze=v, looks=st['looks_at'].get(tid))
    rows = [np.hstack(tiles[i:i + 6] + [np.zeros_like(tiles[0])] * (6 - len(tiles[i:i + 6]))) for i in range(0, len(tiles), 6)]
    cv2.imwrite(f'{OUT}/t{t:.1f}.jpg', np.vstack(rows)); print(t, len(tiles))
pickle.dump(meta, open(f'{OUT}/meta.pkl', 'wb'))
