"""Kaggle kernel: run the ball network over all played time of the match (ballnet/predict.py), one csv per 5 minutes."""
import csv, glob, os, subprocess, sys
def sh(c):
    print('$', c, flush=True); return subprocess.run(c, shell=True).returncode
os.chdir('/kaggle/working')
sh('rm -rf /kaggle/temp/HBS-anlsys && git clone -q -b claude/gifted-hypatia-1zxelx https://github.com/tomerzi/HBS-anlsys /kaggle/temp/HBS-anlsys')
sh('nvidia-smi -L')
V = glob.glob('/kaggle/input/**/game.mp4', recursive=True); assert V, 'game.mp4 missing'
sys.path.insert(0, '/kaggle/temp/HBS-anlsys/ballnet'); os.chdir('/kaggle/temp/HBS-anlsys/ballnet')
from predict import predict
W = '/kaggle/temp/HBS-anlsys/results/ballnet/run1/best.pt'
os.makedirs('/kaggle/working/net', exist_ok=True)
for a, b in ((90, 2910), (3690, 6850)):
    s = a
    while s < b:
        e = min(s + 300, b)
        res = predict(V[0], W, s, e - 0.01, 1, bs=32, log=lambda *x, **k: None)
        with open(f'/kaggle/working/net/net_{s:05d}.csv', 'w', newline='') as fh:
            w = csv.writer(fh); w.writerow(['frame', 't', 'x', 'y', 'score'])
            w.writerows([f, round(t, 3), round(x, 1), round(y, 1), round(sc, 3)] for f, t, x, y, sc in res)
        print('done', s, e, len(res), flush=True); s = e
sh('cd /kaggle/working && zip -qr ballnet_full_match.zip net && rm -rf net && ls -la')
