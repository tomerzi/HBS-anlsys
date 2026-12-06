#!/usr/bin/env python3
"""One ball-label table for all the videos, from the newest label file of each project.

  python claude_runpod/multi/build_dataset.py --hbs . --anlys /path/Anlys --fotevolley /path/fotevolley --out OUT

Writes OUT/ball_labels_all.csv: video_id, frame, t, x, y (ball centre, pixels of that video; empty = no ball),
ball (1/0), w, h (box size if known), trust, source, split, group.
  trust  human     a person clicked or corrected this frame
         reviewed  a detector/tracker found it and the frame went through the owner's review without a change
         none      no label for the ball's place (kept only where 'no ball in the frame' was decided)
  split  train / val.  Validation is whole recordings (Anlys), whole rallies (footvolley) or 10-minute blocks (HBS),
         never frames next to training frames, so the score says how the network does on play it has not seen.
and OUT/videos.csv: one row per video (file, size, fps, frames, labels, where the file comes from).
"""
import argparse, csv, collections, os, zlib

VIDEOS = [
    dict(video_id='hbs_match', file='game.mp4', w=1920, h=1080, fps=30000 / 1001, frames=210774,
         what='11-a-side match, Veo camera that pans, grass', drive_id='1GVNkCZ9PcfULxjqt-6hXITte8V3lAChI'),
    dict(video_id='anlys_actions', file='ANLYS_SELECTED_ACTIONS_LONG.mp4', w=1080, h=1920, fps=30.0, frames=10619,
         what='259 passing-drill actions x 41 frames, phone camera A (portrait), synthetic turf; 163 actions also '
              'seen by camera B (audio-synchronised)', drive_id='18uwBWlLLomzeGWIVkyRP-NSecDQpZxcq'),
    dict(video_id='fotevolley_final', file='main_camera_clean_v2.mp4', w=1920, h=1080, fps=25.0, frames=15586,
         what='footvolley final Graz 2022, broadcast main camera, sand', drive_id='(git LFS: tomerzi/fotevolley video/)'),
]


def is_val_hbs(t):
    return int(t // 600) % 5 == 4


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--hbs', required=True); ap.add_argument('--anlys', required=True)
    ap.add_argument('--fotevolley', required=True); ap.add_argument('--out', required=True)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); rows = []

    # --- HBS match: two hand-label files (single frames + sequences)
    fps = 30000 / 1001
    for r in csv.DictReader(open(os.path.join(a.hbs, 'results/ball_models/ball_truth_labels.csv'))):
        v = r.get('verdict')
        if v in (None, '', 'skip'):
            continue
        t = float(r['t']); has = v != 'none' and r.get('x') not in (None, '')
        rows.append(dict(video_id='hbs_match', frame=int(round(t * fps)), t=t, x=r['x'] if has else '', y=r['y'] if has else '',
                         ball=int(has), w='', h='', trust='human', source='ball_truth:' + v, group=f'block{int(t // 600)}',
                         split='val' if is_val_hbs(t) else 'train'))
    for r in csv.DictReader(open(os.path.join(a.hbs, 'results/ball_models/ball_seq_labels.csv'))):
        v = r['verdict']; t = float(r['t']); has = v in ('ok', 'point') and r['x'] != ''
        rows.append(dict(video_id='hbs_match', frame=int(r['frame']), t=t, x=r['x'] if has else '', y=r['y'] if has else '',
                         ball=int(has), w='', h='', trust='human', source=f'ball_seq_r{r["round"]}:{v}:{r["height"]}',
                         group=f'block{int(t // 600)}', split='val' if is_val_hbs(t) else 'train'))

    # --- Anlys drill: FINAL_MANUAL_MERGED (boxes in 406x720 tracking space -> 1080x1920 video pixels)
    S = 1080 / 406.0
    for r in csv.DictReader(open(os.path.join(a.anlys, 'all_ball_tracking_frames_FINAL_MANUAL_MERGED.csv'), encoding='utf-8-sig')):
        fr = int(r['long_video_frame']); has = r['ball_found'] == 'True' and r['cx'] != ''
        src = r['tracking_source']; rec = r['source_video']
        rows.append(dict(video_id='anlys_actions', frame=fr, t=fr / 30.0,
                         x=round(float(r['cx']) * S, 1) if has else '', y=round(float(r['cy']) * S, 1) if has else '',
                         ball=int(has), w=round(float(r['width']) * S, 1) if has and r['width'] else '', h=round(float(r['height']) * S, 1) if has and r['height'] else '',
                         trust='human' if src.startswith('manual') else ('reviewed' if has else 'none'),
                         source=f'{src}:action{r["action_number"]}:{r["coach_label"]}' + (':contact' if r['is_contact_frame'] == 'True' else ''),
                         group=rec, split='val' if zlib.crc32(rec.encode()) % 5 == 0 else 'train'))

    # --- Footvolley: ball_boxes_corrected3 (v2 frames) + rallies for the split
    ral = list(csv.DictReader(open(os.path.join(a.fotevolley, 'data/points/rallies_v2.csv'))))
    keys = list(ral[0]); sk = next(k for k in keys if 'start' in k and 'frame' in k); ek = next(k for k in keys if 'end' in k and 'frame' in k)
    spans = [(int(float(r[sk])), int(float(r[ek])), i + 1) for i, r in enumerate(ral)]

    def rally(fr):
        return next((n for s, e, n in spans if s <= fr <= e), 0)
    for r in csv.DictReader(open(os.path.join(a.fotevolley, 'data/boxes/ball_boxes_corrected3.csv'))):
        fr = int(r['frame']); src = r['source']; has = src != 'missing' and r['center_x'] != ''
        n = rally(fr)
        if not has and r['missing_reason'] not in ('off_screen', 'no_ball_in_frame'):
            continue                                    # 'no detection' is not a decision that there is no ball
        rows.append(dict(video_id='fotevolley_final', frame=fr, t=fr / 25.0, x=r['center_x'] if has else '', y=r['center_y'] if has else '',
                         ball=int(has), w=round(float(r['x2']) - float(r['x1']), 1) if has else '',
                         h=round(float(r['y2']) - float(r['y1']), 1) if has else '',
                         trust='human' if src == 'manual' else ('reviewed' if has else 'none'),
                         source=src + (':' + r['missing_reason'] if not has else ''), group=f'rally{n:02d}',
                         split='val' if n % 5 == 0 and n else 'train'))

    cols = ['video_id', 'frame', 't', 'x', 'y', 'ball', 'w', 'h', 'trust', 'source', 'split', 'group']
    with open(os.path.join(a.out, 'ball_labels_all.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader()
        for r in rows:
            r['t'] = round(r['t'], 3); w.writerow(r)
    cnt = collections.Counter((r['video_id'], r['split'], r['trust'], r['ball']) for r in rows)
    with open(os.path.join(a.out, 'videos.csv'), 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['video_id', 'file', 'width', 'height', 'fps', 'frames', 'labels', 'human', 'reviewed', 'no_ball', 'val', 'what', 'source'])
        for v in VIDEOS:
            R = [r for r in rows if r['video_id'] == v['video_id']]
            w.writerow([v['video_id'], v['file'], v['w'], v['h'], round(v['fps'], 3), v['frames'], len(R),
                        sum(r['trust'] == 'human' for r in R), sum(r['trust'] == 'reviewed' for r in R),
                        sum(not r['ball'] for r in R), sum(r['split'] == 'val' for r in R), v['what'], v['drive_id']])
    for k in sorted(cnt):
        print(k, cnt[k])
    print(len(rows), 'rows')


if __name__ == '__main__':
    main()
