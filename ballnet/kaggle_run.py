"""Kaggle kernel: train the ball network on the GPU.  The video comes from the Kaggle dataset tomerzi331/hbs-analyze.
SMOKE = True  -> a few minutes, checks the whole path (reading frames, preview, one epoch, report).
"""
import glob, os, subprocess, sys
SMOKE = False
EPOCHS = 30


def sh(c):
    print('$', c, flush=True); return subprocess.run(c, shell=True).returncode


os.chdir('/kaggle/working')
sh('rm -rf /kaggle/temp/HBS-anlsys && git clone -q -b claude/gifted-hypatia-1zxelx https://github.com/tomerzi/HBS-anlsys /kaggle/temp/HBS-anlsys')
sh('nvidia-smi -L; nproc; free -g | head -2')
V = glob.glob('/kaggle/input/**/game.mp4', recursive=True)
assert V, 'game.mp4 not found: attach the dataset tomerzi331/hbs-analyze'
print('VIDEO', V[0], flush=True)
rc = sh(f'cd /kaggle/temp/HBS-anlsys && python ballnet/train.py --video {V[0]} --out /kaggle/working/run '
        + ('--smoke' if SMOKE else f'--epochs {EPOCHS}'))
sh('cd /kaggle/working && ls -la run && zip -qr ballnet_run.zip run && ls -la')
sys.exit(rc)
