#!/usr/bin/env python3
"""Run the ball network on a list of video frames (e.g. the tracker's gaps), with a resumable cache.

  python ballnet/net_frames.py game.mp4 gap_frames.txt --out results/ballnet/gapnet/net.csv

Output csv: frame, x, y, score (1920x1080 px; heatmap peak of results/ballnet/run1/best.pt).
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate import run_frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('video'); ap.add_argument('frames')
    ap.add_argument('--weights', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'ballnet', 'run1', 'best.pt'))
    ap.add_argument('--out', default='results/ballnet/gapnet/net.csv')
    a = ap.parse_args()
    frames = sorted({int(l) for l in open(a.frames) if l.strip()})
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    pred = run_frames(a.video, a.weights, frames, cache=a.out)
    print(f'{len(pred)} frames in {a.out}')


if __name__ == '__main__':
    main()
