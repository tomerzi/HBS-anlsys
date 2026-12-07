#!/bin/bash
# Whole match on a RunPod GPU pod: ball_nn/detect_all.py -> /workspace/out/cands.csv(.xz)
# env: VIDEO_URL YOLO_URL BALLNET_URL   optional: RANGES (default both halves), BRANCH, MAX_HOURS, KEEP_HOURS
# Status in /workspace/out/STATUS (RUNNING / DONE / FAILED), log in /workspace/out/run.log
# Safety: the pod terminates itself MAX_HOURS after start, or KEEP_HOURS after DONE (whichever first),
#         so a forgotten pod cannot keep billing.
mkdir -p /workspace/in /workspace/out /workspace/code
cd /workspace
exec > >(tee -a /workspace/out/run.log) 2>&1
echo RUNNING > out/STATUS

self_terminate() {
  echo "self-terminate: $1"; date
  curl -s -X DELETE "https://rest.runpod.io/v1/pods/${RUNPOD_POD_ID}" -H "Authorization: Bearer ${RUNPOD_API_KEY}" || true
}
( sleep $(( ${MAX_HOURS:-6} * 3600 )); self_terminate "MAX_HOURS reached" ) &

date; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "pod id set: ${RUNPOD_POD_ID:+yes}  api key set: ${RUNPOD_API_KEY:+yes}"
echo "self-terminate API check (expect 200): $(curl -s -o /dev/null -w %{http_code} https://rest.runpod.io/v1/pods/${RUNPOD_POD_ID} -H "Authorization: Bearer ${RUNPOD_API_KEY}")"
command -v ffmpeg >/dev/null || (apt-get update -qq && apt-get install -y -qq ffmpeg xz-utils >/dev/null)
pip install -q ultralytics opencv-python-headless pandas 2>&1 | tail -1
if ! python -c "import torch,sys; ok=torch.cuda.is_available(); print('torch', torch.__version__, 'cuda', ok); sys.exit(0 if ok else 1)"; then
  echo "GPU NOT USABLE on this host"; echo FAILED > out/STATUS; self_terminate "no CUDA"; sleep infinity
fi
B=${BRANCH:-neural-network}
for f in detect_all.py pitch_mask.py; do
  curl -sSfL "https://raw.githubusercontent.com/tomerzi/HBS-anlsys/$B/ball_nn/$f" -o code/$f
done
curl -sSfL --retry 5 -o in/ballnet_best.pt "$BALLNET_URL"
curl -sSfL --retry 5 -o in/ball_A_ours.pt "$YOLO_URL"
echo "downloading video..."; curl -sSfL --retry 5 -o in/game.mp4 "$VIDEO_URL"; ls -la in

ok=0
for attempt in 1 2 3; do        # detect_all.py resumes from out/progress.txt
  python -u code/detect_all.py --video in/game.mp4 --yolo in/ball_A_ours.pt --ballnet in/ballnet_best.pt \
       --out out --ranges "${RANGES:-90-2910,3690-6850}" --batch 8 --min-fps ${MIN_FPS:-8}
  rc=$?
  if [ $rc = 0 ]; then ok=1; break; fi
  if [ $rc = 2 ] || [ $rc = 3 ]; then echo "fatal rc=$rc (no GPU / too slow)"; break; fi
  echo "attempt $attempt failed (rc=$rc), resuming"; sleep 5
done
if [ $ok = 1 ]; then
  xz -T0 -9 -k out/cands.csv && ls -la out && echo DONE > out/STATUS
else
  echo FAILED > out/STATUS; self_terminate "detect_all failed"; sleep infinity
fi
date
sleep $(( ${KEEP_HOURS:-2} * 3600 )); self_terminate "KEEP_HOURS after finish"
sleep infinity
