"""Real-ESRGAN (general x4v3) on every frame of the clip, written at 1920x1080, near lossless.

  python sr_frames.py <clip.mp4> <out.mp4> <dir with srvgg.py and realesr-general-x4v3.pth>
  weights: https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth
  then: SR_CLIP=<out.mp4> python demo_wide.py --out ..."""
import sys, subprocess, time, torch, cv2, numpy as np
sys.path.insert(0, sys.argv[3])
from srvgg import SRVGGNetCompact
torch.set_num_threads(4)
m = SRVGGNetCompact(); sd = torch.load(sys.argv[3] + '/realesr-general-x4v3.pth', map_location='cpu'); m.load_state_dict(sd.get('params', sd)); m.eval()
cap = cv2.VideoCapture(sys.argv[1]); fps = cap.get(cv2.CAP_PROP_FPS)
wr = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', '1920x1080', '-r', f'{fps:.5f}',
                       '-i', '-', '-c:v', 'libx264', '-preset', 'medium', '-crf', '10', '-pix_fmt', 'yuv444p', sys.argv[2]], stdin=subprocess.PIPE)
k = 0; t0 = time.time()
while True:
    ok, f = cap.read()
    if not ok: break
    x = torch.from_numpy(f[:, :, ::-1].copy()).permute(2, 0, 1).float()[None] / 255
    with torch.no_grad():
        y = m(x)
    o = (y[0].clamp(0, 1).permute(1, 2, 0).numpy()[:, :, ::-1] * 255).round().astype(np.uint8)
    wr.stdin.write(cv2.resize(o, (1920, 1080), interpolation=cv2.INTER_AREA).tobytes())
    k += 1
    if k % 10 == 0: print(k, f'{time.time() - t0:.0f}s', flush=True)
wr.stdin.close(); wr.wait(); print('done', k)
