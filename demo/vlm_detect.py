"""VLM player detection for the demo clip: Florence-2-large phrase grounding ("football player") on 6 overlapping tiles.
Run: HF_HUB_DISABLE_XET=1 python vlm_detect.py <clip.mp4> <every_nth_frame>  -> flo.pkl {frame: Nx5 boxes in 1280x720}
"""
import sys, pickle, time, cv2, numpy as np, torch
from transformers import AutoProcessor, Florence2ForConditionalGeneration
torch.set_num_threads(4)
MID = sys.argv[3] if len(sys.argv) > 3 else 'florence-community/Florence-2-large'
proc = AutoProcessor.from_pretrained(MID); model = Florence2ForConditionalGeneration.from_pretrained(MID, dtype=torch.float32).eval()
TASK = '<CAPTION_TO_PHRASE_GROUNDING>'; PROMPT = TASK + 'football player'
def tiles(W=1280, H=720, nx=3, ny=2, ov=0.25):
    tw, th = W / (nx - (nx - 1) * ov), H / (ny - (ny - 1) * ov)
    for j in range(ny):
        for i in range(nx):
            x0 = int(i * tw * (1 - ov)); y0 = int(j * th * (1 - ov))
            yield x0, y0, int(min(x0 + tw, W)), int(min(y0 + th, H))
def detect(f):
    out = []
    crops = [(x0, y0, f[y0:y1, x0:x1]) for x0, y0, x1, y1 in tiles()]
    ims = [cv2.cvtColor(c, cv2.COLOR_BGR2RGB) for _, _, c in crops]
    inp = proc(text=[PROMPT] * len(ims), images=ims, return_tensors='pt')
    with torch.no_grad():
        ids = model.generate(input_ids=inp['input_ids'], pixel_values=inp['pixel_values'], max_new_tokens=512, num_beams=1, do_sample=False)
    txt = proc.batch_decode(ids, skip_special_tokens=False)
    for (x0, y0, c), t in zip(crops, txt):
        r = proc.post_process_generation(t, task=TASK, image_size=(c.shape[1], c.shape[0]))[TASK]
        for b in r['bboxes']:
            x1, y1, x2, y2 = b
            if (x2 - x1) * (y2 - y1) > 0.25 * c.shape[0] * c.shape[1]: continue   # a whole-tile box, not a person
            out.append([x1 + x0, y1 + y0, x2 + x0, y2 + y0, 1.0])
    return np.array(out).reshape(-1, 5)
cap = cv2.VideoCapture(sys.argv[1]); step = int(sys.argv[2]); res = {}; k = 0; t0 = time.time()
while True:
    ok, f = cap.read()
    if not ok: break
    if k % step == 0:
        res[k] = detect(f); print(k, len(res[k]), f'{time.time() - t0:.0f}s', flush=True)
        if k % (step * 10) == 0: pickle.dump(res, open('flo.pkl', 'wb'))
    k += 1
pickle.dump(res, open('flo.pkl', 'wb')); print('done', len(res))
