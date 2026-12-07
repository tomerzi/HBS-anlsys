#!/bin/bash
# Runs ball_nn/kaggle_combine.py on a RunPod GPU pod.
# Inputs come as env vars with download URLs (no credentials stored in the pod):
#   VIDEO_URL  TRUTH_URL  SEQ_URL  YOLO_URL  BALLNET_URL   (+ optional START, DUR)
# Results: /workspace/out  (STATUS file = RUNNING / DONE / FAILED)
mkdir -p /workspace/in /workspace/out
cd /workspace
exec > >(tee -a /workspace/out/run.log) 2>&1
echo RUNNING > /workspace/out/STATUS
trap 'echo FAILED > /workspace/out/STATUS' ERR
set -eE
date
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
command -v ffmpeg >/dev/null || (apt-get update -qq && apt-get install -y -qq ffmpeg >/dev/null)
pip install -q ultralytics opencv-python-headless pandas 2>&1 | tail -1
dl() { curl -sSfL --retry 3 -o "$1" "$2"; }
dl in/ball_truth_labels.csv "$TRUTH_URL"
dl in/ball_seq_labels.csv "$SEQ_URL"
dl in/ball_A_ours.pt "$YOLO_URL"
dl in/ballnet_best.pt "$BALLNET_URL"
dl kaggle_combine.py "https://raw.githubusercontent.com/tomerzi/HBS-anlsys/${BRANCH:-neural-network}/ball_nn/kaggle_combine.py"
ls -la in
python -u - <<'EOF'
import os, torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0))
g = dict(__name__="__main__",
         START=os.environ.get("START", "40:00"), DUR=float(os.environ.get("DUR", "120")),
         VIDEO=os.environ["VIDEO_URL"], TRUTH="in/ball_truth_labels.csv", SEQ="in/ball_seq_labels.csv",
         YOLO_W="in/ball_A_ours.pt", BALLNET_W="in/ballnet_best.pt", SEARCH_ROOTS=[], OUT="/workspace/out")
exec(compile(open("kaggle_combine.py").read(), "kaggle_combine.py", "exec"), g)
EOF
# small copy of the overlay for download
ffmpeg -y -v error -i out/overlay.mp4 -vf scale=960:-2 -c:v libx264 -crf 30 -preset slow -pix_fmt yuv420p out/overlay_small.mp4
ls -la out
date
echo DONE > /workspace/out/STATUS
sleep infinity
