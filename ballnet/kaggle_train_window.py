"""Kaggle kernel: fine-tune the EXISTING ball network to look only around the previous ball, on the approved labels.

Video:  game.mp4 from the attached Kaggle dataset tomerzi331/hbs-analyze.
Code, labels and the starting weights: the branch below of github.com/tomerzi/HBS-anlsys (nothing to upload).
Settings: GPU on, Internet on.

SMOKE = True  -> about 5 minutes: a few frames, 1 epoch, 1 stretch.  Checks the GPU, the video, the labels, the
                 weights and the report.  Run this first.
SMOKE = False -> the full run: 30 epochs, then candidates for all 65 stretches (window_cands.json).
Output: /kaggle/working/window_run.zip (best.pt, report.txt, pred.csv, log.csv, window_cands.json).
"""
import glob, os, subprocess, sys
SMOKE = True
EPOCHS = 30
BRANCH = 'claude/ball-search-like-human'


def sh(c):
    print('$', c, flush=True); return subprocess.run(c, shell=True).returncode


os.chdir('/kaggle/working')
sh(f'rm -rf /kaggle/temp/HBS-anlsys && git clone -q --depth 1 -b {BRANCH} https://github.com/tomerzi/HBS-anlsys /kaggle/temp/HBS-anlsys')
sh('nvidia-smi -L; nproc; free -g | head -2')
V = glob.glob('/kaggle/input/**/game.mp4', recursive=True)
assert V, 'game.mp4 not found: attach the dataset tomerzi331/hbs-analyze'
rc = sh(f'cd /kaggle/temp/HBS-anlsys && python ballnet/train_window.py --video {V[0]} --out /kaggle/working/window_run --track '
        + ('--smoke' if SMOKE else f'--epochs {EPOCHS}'))
if os.path.exists('/kaggle/working/window_run/report.txt'):
    print(open('/kaggle/working/window_run/report.txt').read(), flush=True)
sh('cd /kaggle/working && ls -la window_run && zip -qr window_run.zip window_run && ls -la')
sys.exit(rc)
