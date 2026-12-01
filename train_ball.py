#!/usr/bin/env python3
"""Train a one-class ball detector for this Veo camera and compare it with the generic COCO model.

Input: a YOLO dataset exported from Roboflow (folders train/ valid/ test/ with images/ + labels/, made from the
frames of make_ball_dataset.py, so whole goal-view stretches never cross splits).  Either a local folder or the
export zip URL (--url, the "YOLOv8" export link from Roboflow).

Output (in --out):
  best.pt                - the trained ball model (use: detect_match.py --ball-model best.pt)
  report.txt             - precision / recall / mAP50 on the test split, new model vs COCO yolo11m 'sports ball'
  test_vis/*.jpg         - test images: green = labelled ball, red = new model, blue = COCO model
"""
import argparse, glob, os, shutil, subprocess, zipfile
import cv2, numpy as np


def get_dataset(a):
    if a.data:
        return a.data
    d = os.path.join(a.work, 'ds'); os.makedirs(d, exist_ok=True)
    z = os.path.join(a.work, 'ds.zip')
    subprocess.run(['curl', '-fsSL', '-o', z, a.url], check=True)
    zipfile.ZipFile(z).extractall(d)
    return d


def write_yaml(root, path):
    with open(path, 'w') as f:
        f.write(f"path: {os.path.abspath(root)}\ntrain: train/images\nval: valid/images\ntest: test/images\nnames:\n  0: ball\n")


def load_gt(lbl, w, h):
    out = []
    if os.path.exists(lbl):
        for ln in open(lbl):
            p = ln.split()
            if len(p) >= 5:
                cx, cy, bw, bh = (float(v) for v in p[1:5])
                out.append(((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
    return out


def match(preds, gts, px=12):
    """Greedy centre match (balls are a few px: IoU is too strict).  Returns tp, fp, fn."""
    used = set(); tp = 0
    for p in sorted(preds, key=lambda b: -b[4]):
        c = ((p[0] + p[2]) / 2, (p[1] + p[3]) / 2)
        best = None
        for j, g in enumerate(gts):
            if j in used: continue
            d = np.hypot(c[0] - (g[0] + g[2]) / 2, c[1] - (g[1] + g[3]) / 2)
            if d <= max(px, (g[2] - g[0])) and (best is None or d < best[0]):
                best = (d, j)
        if best: used.add(best[1]); tp += 1
    return tp, len(preds) - tp, len(gts) - tp


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', help='local dataset folder'); ap.add_argument('--url', help='Roboflow YOLOv8 export zip URL')
    ap.add_argument('--work', default='work'); ap.add_argument('--out', default='ball_model')
    ap.add_argument('--model', default='yolo11s.pt'); ap.add_argument('--imgsz', type=int, default=1536)
    ap.add_argument('--epochs', type=int, default=150); ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--conf', type=float, default=0.25, help='threshold for the test report')
    a = ap.parse_args()
    os.makedirs(a.work, exist_ok=True); os.makedirs(os.path.join(a.out, 'test_vis'), exist_ok=True)
    root = get_dataset(a)
    yml = os.path.join(a.work, 'ball.yaml'); write_yaml(root, yml)
    for s in ('train', 'valid', 'test'):
        print(s, len(glob.glob(os.path.join(root, s, 'images', '*'))), 'images', flush=True)

    from ultralytics import YOLO
    m = YOLO(a.model)
    # small object, fixed camera style: keep scale jitter moderate, no vertical flip (sky is always up)
    m.train(data=yml, imgsz=a.imgsz, epochs=a.epochs, batch=a.batch, patience=40, project=os.path.abspath(a.work), name='train',
            exist_ok=True, mosaic=1.0, close_mosaic=15, scale=0.3, fliplr=0.5, flipud=0.0, degrees=0, hsv_v=0.4,
            cos_lr=True, plots=True, verbose=False)
    run = str(m.trainer.save_dir); best = os.path.join(run, 'weights', 'best.pt'); shutil.copy(best, os.path.join(a.out, 'best.pt'))
    for f in ('results.png', 'PR_curve.png', 'confusion_matrix.png'):
        p = os.path.join(run, f)
        if os.path.exists(p): shutil.copy(p, a.out)

    new, coco = YOLO(best), YOLO('yolo11m.pt')
    rep = [str(new.val(data=yml, split='test', imgsz=a.imgsz, verbose=False).results_dict)]
    tot = {'new': [0, 0, 0], 'coco': [0, 0, 0]}
    for ip in sorted(glob.glob(os.path.join(root, 'test', 'images', '*'))):
        img = cv2.imread(ip); h, w = img.shape[:2]
        gts = load_gt(os.path.join(root, 'test', 'labels', os.path.splitext(os.path.basename(ip))[0] + '.txt'), w, h)
        rn = new.predict(img, imgsz=a.imgsz, conf=a.conf, verbose=False)[0]
        pn = [(*b, c) for b, c in zip(rn.boxes.xyxy.cpu().numpy(), rn.boxes.conf.cpu().numpy())]
        rc = coco.predict(img, classes=[32], imgsz=1920, conf=a.conf, verbose=False)[0]
        pc = [(*b, c) for b, c in zip(rc.boxes.xyxy.cpu().numpy(), rc.boxes.conf.cpu().numpy())]
        for k, p in (('new', pn), ('coco', pc)):
            tot[k] = [x + y for x, y in zip(tot[k], match(p, gts))]
        for col, bs in (((0, 255, 0), gts), ((0, 0, 255), pn), ((255, 0, 0), pc)):
            for b in bs:
                x1, y1, x2, y2 = (int(v) for v in b[:4])
                cv2.rectangle(img, (x1 - 6, y1 - 6), (x2 + 6, y2 + 6), col, 2)
        cv2.imwrite(os.path.join(a.out, 'test_vis', os.path.basename(ip)), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    for k, (tp, fp, fn) in tot.items():
        rep.append(f"{k}: tp={tp} fp={fp} fn={fn}  precision={tp / max(1, tp + fp):.2f} recall={tp / max(1, tp + fn):.2f}")
    open(os.path.join(a.out, 'report.txt'), 'w').write('\n'.join(rep) + '\n')
    print('\n'.join(rep), flush=True)


if __name__ == '__main__':
    main()
