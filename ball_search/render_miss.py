#!/usr/bin/env python3
"""Draw one stretch of the match with the hand label, the search model's track and tracker v2, at half speed.

  python ball_search/render_miss.py CLIP.mp4 CLIP_T0 FROM TO OUT.mp4
  e.g. python ball_search/render_miss.py claude_runpod/ball_physics_videos/physics1_long_ball_then_passes_0h07m27s_raw.mp4 447.447 451.0 460.0 out.mp4

CLIP_T0 = match time (s) of the clip's first frame; FROM / TO = match times to show.  Needs ball_search/tracks.json.
Blue ring = hand label, red ring = the model (thin = filled in), yellow square = tracker v2, grey = other candidates.
A yellow note at the bottom right marks the frames where the model and tracker v2 disagree.
"""
import bisect, json, os, subprocess, sys
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import track as K

FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
he = lambda s: s                                          # Pillow with libraqm lays out Hebrew right to left itself


def main():
    clip, t0, a, b, out = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
    S, T = C.load_truth(); tr = json.load(open(os.path.join(C.HERE, 'tracks.json')))
    idx = sorted((t, s['id'], i) for s in S if s['id'] in tr for i, t in enumerate(s['t'])); ts = [x[0] for x in idx]
    by = {s['id']: s for s in S}
    labels = {round(l['t'], 1): l for labs in T.values() for l in labs.values()}      # by time: stretches overlap
    cap = cv2.VideoCapture(clip); fps = cap.get(5); W, H = int(cap.get(3)), int(cap.get(4)); k = W / 1920.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round((a - t0) * fps)))
    tmp = out + '.avi'; vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*'MJPG'), fps / 2, (W, H))
    f1, f2 = ImageFont.truetype(FONT, 22), ImageFont.truetype(FONT, 30); trail_m, trail_l = [], []
    n = int(round((a - t0) * fps))
    while True:
        ok, img = cap.read(); t = t0 + n / fps; n += 1
        if not ok or t > b:
            break
        j = bisect.bisect_right(ts, t + 0.05) - 1                  # the last analysed frame at or before t; the later stretch on a tie
        if j < 0 or t - ts[j] > 0.15:
            vw.write(img); continue
        _, sid, i = idx[j]; s = by[sid]; lab = T.get(sid, {}).get(i) or labels.get(round(s['t'][i], 1)); p = tr[sid][i]; v2 = s['b2'][i]
        im = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)); d = ImageDraw.Draw(im)
        for c in s['c'][i]:
            d.ellipse([c[0] * k - 9, c[1] * k - 9, c[0] * k + 9, c[1] * k + 9], outline=(190, 190, 190), width=1)
            d.text((c[0] * k + 11, c[1] * k - 22), f'{c[2]:.2f}', font=ImageFont.truetype(FONT, 14), fill=(210, 210, 210))
        if v2:
            d.rectangle([v2[0] * k - 9, v2[1] * k - 9, v2[0] * k + 9, v2[1] * k + 9], outline=(255, 220, 40), width=3)
        if p:
            trail_m.append((p[0] * k, p[1] * k)); trail_m[:] = trail_m[-45:]
            if len(trail_m) > 1:
                d.line(trail_m, fill=(255, 60, 50), width=2)
            d.ellipse([p[0] * k - 22, p[1] * k - 22, p[0] * k + 22, p[1] * k + 22], outline=(255, 60, 50), width=4 if p[2] == 1 else 2)
        if lab and lab['ball']:
            trail_l.append((lab['x'] * k, lab['y'] * k)); trail_l[:] = trail_l[-45:]
            if len(trail_l) > 1:
                d.line(trail_l, fill=(70, 160, 255), width=2)
            d.ellipse([lab['x'] * k - 14, lab['y'] * k - 14, lab['x'] * k + 14, lab['y'] * k + 14], outline=(70, 160, 255), width=4)
        d.rectangle([0, 0, W, 44], fill=(0, 0, 0))
        x = W - 14
        for txt, col in (('התיוג שלך', (70, 160, 255)), ('המודל', (255, 60, 50)), ('2v', (255, 220, 40)), ('מועמדים אחרים של הגלאי', (190, 190, 190))):
            w = d.textlength(he(txt), font=f1); d.text((x - w, 9), he(txt), font=f1, fill=col); x -= w + 34
        good = lab is not None and K.right(p, lab)
        if lab is not None:
            msg = 'המודל על הכדור' if good else 'המודל לא על הכדור'
            d.text((14, 6), he(msg), font=f2, fill=(90, 220, 120) if good else (255, 80, 70))
        split = bool(p) != bool(v2) or (p and v2 and ((p[0] - v2[0]) ** 2 + (p[1] - v2[1]) ** 2) ** 0.5 > K.TRACK_HIT)
        if split:                                            # the model and tracker v2 point at different places
            msg = 'המודל ו-v2 חלוקים'; w = d.textlength(msg, font=f2)
            d.rectangle([W - w - 28, H - 48, W, H], fill=(0, 0, 0)); d.text((W - w - 14, H - 42), msg, font=f2, fill=(255, 220, 40))
        d.rectangle([0, H - 40, 330, H], fill=(0, 0, 0))
        d.text((12, H - 34), f'{int(t // 3600)}:{int(t % 3600 // 60):02d}:{t % 60:05.2f}  {sid}', font=f1, fill=(255, 255, 255))
        vw.write(cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR))
    vw.release()
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', tmp, '-c:v', 'libx264', '-crf', '23', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', out], check=True)
    os.remove(tmp)


if __name__ == '__main__':
    main()
