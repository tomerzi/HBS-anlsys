"""Kaggle kernel: train the ball network on the HBS match only.  Truth = frames labelled or approved by hand
(--trust human) plus tracker frames approved by watching the video (reviewed); nothing unreviewed is used.

Labels: ball_review/train_hbs_human/ball_labels_all.csv in this branch (not the Kaggle dataset).
Video:  game.mp4 from any attached Kaggle dataset (tomerzi331/hbs-analyze or tomerzi331/ball-multi-video).

SMOKE = True  -> one short epoch on 12 frames: checks GPU, the video, the labels and the report. Run this first.
SMOKE = False -> the full training (EPOCHS epochs).
"""
import glob, os, subprocess, sys
SMOKE = True
EPOCHS = 30
BRANCH = 'claude/ball-train-hbs-human'


def sh(c):
    print('$', c, flush=True); return subprocess.run(c, shell=True).returncode


os.chdir('/kaggle/working')
sh(f'rm -rf /kaggle/temp/HBS-anlsys && git clone -q --depth 1 -b {BRANCH} https://github.com/tomerzi/HBS-anlsys /kaggle/temp/HBS-anlsys')
sh('nvidia-smi -L; nproc; free -g | head -2')
assert glob.glob('/kaggle/input/**/game.mp4', recursive=True), 'game.mp4 not found: attach the dataset tomerzi331/hbs-analyze'
LABELS = '/kaggle/temp/HBS-anlsys/ball_review/train_hbs_human/ball_labels_all.csv'
rc = sh(f'cd /kaggle/temp/HBS-anlsys && python ballnet/train_multi.py --labels {LABELS} --videos /kaggle/input '
        f'--out /kaggle/working/run --trust human,reviewed ' + ('--smoke' if SMOKE else f'--epochs {EPOCHS}'))
if os.path.exists('/kaggle/working/run/report.txt'):
    print(open('/kaggle/working/run/report.txt').read(), flush=True)
sh('cd /kaggle/working && ls -la run && zip -qr ball_hbs_human_run.zip run -x "run/last.pt" && ls -la')
sys.exit(rc)
