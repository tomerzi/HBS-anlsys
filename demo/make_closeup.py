"""Close-up of the shooter through the kick: a window that follows him (smoothed), cut from the raw 720p
footage and sharpened x4 with Real-ESRGAN (general x4v3, CPU). Writes clip_closeup.mp4 and clip_closeup.pkl
(per frame: the window origin and scale in the 1920x1080 coordinates the pose uses).
usage: python3 make_closeup.py RAW.mp4 WEIGHTS.pth OUT_DIR"""
import os, sys, pickle, subprocess, torch, cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from srvgg import SRVGGNetCompact
K0, K1, WIN, OUT = 205, 300, 132, 720          # frames, window side (1920 px), output side
raw, wts, od = sys.argv[1:4]
POSE = pickle.load(open(os.path.join(od, 'clip_kick_pose.pkl'), 'rb'))
ks = [k for k in sorted(POSE) if k <= 270]; c = np.array([[(POSE[k]['box'][0] + POSE[k]['box'][2]) / 2, POSE[k]["box"][3] - 30] for k in ks])
kk = np.arange(K0, K1 + 1)
cx = np.interp(kk, ks, c[:, 0]); cy = np.interp(kk, ks, c[:, 1])
g = np.exp(-0.5 * (np.arange(-12, 13) / 5.0) ** 2); g /= g.sum()
sm = lambda a: np.convolve(np.pad(a, 12, mode='edge'), g, 'valid')
cx, cy = sm(cx), sm(cy)
torch.set_num_threads(4)
m = SRVGGNetCompact(); sd = torch.load(wts, map_location='cpu'); m.load_state_dict(sd.get('params', sd)); m.eval()
cap = cv2.VideoCapture(raw); cap.set(cv2.CAP_PROP_POS_FRAMES, K0)
wr = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{OUT}x{OUT}', '-r', '29.97',
                       '-i', '-', '-c:v', 'libx264', '-crf', '12', '-pix_fmt', 'yuv444p', os.path.join(od, 'clip_closeup.mp4')], stdin=subprocess.PIPE)
meta = {}; s = 1280 / 1920
for i, k in enumerate(kk):
    ok, f = cap.read()
    x0, y0 = cx[i] - WIN / 2, cy[i] - WIN / 2                    # 1920 coords
    rx, ry, rw = int(round(x0 * s)) - 4, int(round(y0 * s)) - 4, int(round(WIN * s)) + 8
    crop = cv2.copyMakeBorder(f, 20, 20, 20, 20, cv2.BORDER_REFLECT)[ry + 20:ry + 20 + rw, rx + 20:rx + 20 + rw]
    x = torch.from_numpy(crop[:, :, ::-1].copy()).permute(2, 0, 1).float()[None] / 255
    with torch.no_grad():
        y = m(x)
    o = (y[0].clamp(0, 1).permute(1, 2, 0).numpy()[:, :, ::-1] * 255).round().astype(np.uint8)
    sc = OUT / (WIN + 8 / s)
    o = cv2.resize(o, (OUT, OUT), interpolation=cv2.INTER_AREA)
    wr.stdin.write(o.tobytes())
    meta[int(k)] = dict(x0=rx / s, y0=ry / s, sc=sc)
    print(k, flush=True) if k % 20 == 0 else None
wr.stdin.close(); wr.wait()
pickle.dump(dict(K0=K0, K1=K1, meta=meta), open(os.path.join(od, 'clip_closeup.pkl'), 'wb'))
print('done')
