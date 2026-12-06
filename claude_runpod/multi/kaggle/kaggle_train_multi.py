"""Kaggle kernel: train the ball network on all the videos (GPU).  Data: dataset tomerzi331/ball-multi-video.
SMOKE = True -> a few minutes, checks the whole path."""
import glob, os, subprocess, sys
SMOKE = False
EPOCHS = 30


def sh(c):
    print('$', c, flush=True); return subprocess.run(c, shell=True).returncode


os.chdir('/kaggle/working')
sh('rm -rf /kaggle/temp/HBS-anlsys && git clone -q --depth 1 -b claude-runpod-neural-net https://github.com/tomerzi/HBS-anlsys /kaggle/temp/HBS-anlsys')
sh('nvidia-smi -L; nproc; free -g | head -2')
L = glob.glob('/kaggle/input/**/ball_labels_all.csv', recursive=True)
assert L, 'ball_labels_all.csv not found: attach the dataset tomerzi331/ball-multi-video'
rc = sh(f'cd /kaggle/temp/HBS-anlsys && python ballnet/train_multi.py --labels {L[0]} --videos /kaggle/input '
        f'--out /kaggle/working/run ' + ('--smoke' if SMOKE else f'--epochs {EPOCHS}'))
sh('cd /kaggle/working && ls -la run && zip -qr ball_multi_run.zip run -x "run/last.pt" && ls -la')
sys.exit(rc)
