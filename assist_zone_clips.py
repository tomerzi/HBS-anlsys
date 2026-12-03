#!/usr/bin/env python3
"""Cut the full match down to the ASSIST ZONE moments (+ a few seconds before and after), in original video times.

Two modes:
  --mode players   a red/green player inside an assist zone (= stage 2 of analyze_events.py; referee and
                   goalkeepers = 'other' are ignored).  >= MIN_PLAYER_FRAMES analysed frames.
  --mode actions   (default) a player AND the ball inside the same assist zone (the ball detected at his feet in
                   at least one frame), and what he did with it is a significant action: shot / cross / pass /
                   pass into box / kick (= stage 3+4 of analyze_events.py).  Attacking team only, unless
                   --all-teams.  Touches of one play < 3 s apart are one moment (analyze_events.moments).

Each moment is padded by --pre / --post seconds (never into half time / past the final whistle); padded windows
that overlap are merged.

Output (--out):
  assist_zone_<mode>.csv          one row per moment: clip_start/clip_end = the cut (with the padding),
                                  zone_start/zone_end = the moment itself, reel_start = where it starts in the reel
  clips_<mode>/NNN_<time>_....mp4 with --video: one clip per moment
  assist_zone_<mode>_reel.mp4     with --video: all clips one after the other

Example:
  python assist_zone_clips.py results/full_match/detections_players.pkl.gz --out results/full_match/assist_zone
  python assist_zone_clips.py results/full_match/detections_players.pkl.gz --out out --video game.mp4
"""
import argparse, collections, csv, math, os, shutil, subprocess

import numpy as np

import analyze_events as ae
from analyze_events import load, stretches, stretch_goal, team_of, MATCH_END, HALF_TIME, MIN_PLAYER_FRAMES
from assist_zone_events import make_zones, zone_of, project, fmt_t

PITCH = (-36.0, 34.8, -0.8, 60.0)   # same field limits as analyze_events.build
GAP_S = 1.0                          # same as stage 2: a player back in the zone within 1 s = same stretch
ACTIONS = ['shot', 'cross', 'pass into box', 'pass', 'kick']   # significant: passes, shots, crosses


def zone_stretches(frames):
    """Stage 2 of analyze_events.py (players only, no ball): stretches with a player inside an assist zone."""
    out = []
    for st in stretches([f for f in frames if f['t'] < MATCH_END]):
        g = stretch_goal(st)
        if g is None:
            continue
        zones = make_zones(g)
        votes = collections.defaultdict(lambda: [0.0, 0.0, 0])
        for f in st:
            for p in f['persons']:
                v = votes[p[4]]; v[0] += p[6]; v[1] += p[7]; v[2] += 1
        teams = {tid: team_of((r / max(n, 1), gr / max(n, 1))) for tid, (r, gr, n) in votes.items()}
        run = None
        for f in st:
            H = f['views'].get(g)
            if H is None or not f['persons']:
                continue
            w = project(H, [((p[0] + p[2]) / 2, p[3]) for p in f['persons']])
            inside = []
            for p, (u, d) in zip(f['persons'], w):
                tm = teams.get(p[4], 'other')
                if p[4] < 0 or tm == 'other' or not (PITCH[0] <= u <= PITCH[1] and PITCH[2] <= d <= PITCH[3]):
                    continue
                z = zone_of(float(u), float(d), zones)
                if z:
                    inside.append((z, tm))
            if not inside:
                continue
            if run and f['t'] - run['end'] <= GAP_S:
                run['end'] = f['t']; run['n'] += 1
            else:
                if run and run['n'] >= MIN_PLAYER_FRAMES:
                    out.append(run)
                run = dict(goal=g, start=f['t'], end=f['t'], n=1, zones=collections.Counter(),
                           teams=collections.Counter(), maxp=0)
            run['zones'].update(z for z, _ in inside)
            run['teams'].update(tm for _, tm in inside)
            run['maxp'] = max(run['maxp'], len(inside))
        if run and run['n'] >= MIN_PLAYER_FRAMES:
            out.append(run)
    return out


def player_motion(frames):
    """Median speed (m/s) of the red/green players between consecutive analysed frames: (times, speeds).
    Waiting for a throw-in / corner / free kick = everybody walks or stands (~1 m/s); live play is 2-5 m/s."""
    ts, vs = [], []
    for st in stretches([f for f in frames if f['t'] < MATCH_END]):
        g = stretch_goal(st)
        if g is None:
            continue
        fr = [x for x in ae.build(st, g) if x]
        for a, b in zip(fr, fr[1:]):
            dt = b['t'] - a['t']
            if not 0 < dt <= 0.3:
                continue
            pa = {p[0]: p for p in a['players']}
            v = [math.hypot(p[2] - pa[p[0]][2], p[3] - pa[p[0]][3]) / dt for p in b['players']
                 if p[0] in pa and p[1] != 'other']
            v = [x for x in v if x < 12]
            if len(v) >= 4:
                ts.append(b['t']); vs.append(float(np.median(v)))
    return np.array(ts), np.array(vs)


def motion_before(motion, t, s=4.0):
    ts, vs = motion
    m = vs[(ts >= t - s) & (ts <= t)]
    return float(m.mean()) if len(m) else 0.0


def action_moments(data, actions, all_teams=False, half_split=3300, team=None, min_motion=0.0, min_poss=0.0,
                   lead=1.5):
    """Stage 3+4 of analyze_events.py: possession in a zone with the player AND the ball inside, then a
    significant action.  team: only this team.  min_motion: drop set pieces / dead ball (the players' mean
    speed in the 4 s before the release below this, m/s).  min_poss: the player had the ball at least this long.
    A touch is shown from at most `lead` s before its release (not the whole time a player stands with the ball).
    Returns analyze_events.moments() of those actions."""
    data = dict(data, frames=[f for f in data['frames'] if f['t'] < MATCH_END])
    _, _, s4, _ = ae.analyze(data, half_split)
    sig = [e for e in s4 if e['action'] in actions and e['n_both'] > 0 and (e['attacking'] or all_teams)
           and (team is None or e['team'] == team) and e['end'] - e['start'] >= min_poss]
    if min_motion > 0:
        motion = player_motion(data['frames'])
        for e in sig:
            e['motion'] = round(motion_before(motion, e['end']), 2)
        n0 = len(sig)
        sig = [e for e in sig if e['motion'] >= min_motion]
        print(f'{n0 - len(sig)} of {n0} actions dropped as dead ball / set piece (players slower than {min_motion} m/s)')
    for e in sig:
        e['start'] = max(e['start'], e['end'] - lead)
    ms = ae.moments(sig)
    for m in ms:
        m['zones'] = {x['zone'] for x in m['parts']}
    return ms


def windows(items, pre, post, video_len):
    """Pad every item [start, end] and merge padded windows that overlap."""
    out = []
    for r in sorted(items, key=lambda r: r['start']):
        s0, s1 = max(0.0, r['start'] - pre), min(video_len, r['end'] + post, MATCH_END)
        if HALF_TIME[0] <= s0 < HALF_TIME[1]:     # never pad into half time
            s0 = HALF_TIME[1]
        if HALF_TIME[0] < s1 <= HALF_TIME[1]:
            s1 = HALF_TIME[0]
        m = out[-1] if out else None
        if m and s0 <= m['clip_end']:
            m['clip_end'] = max(m['clip_end'], s1); m['zone_end'] = max(m['zone_end'], r['end']); m['items'].append(r)
        else:
            out.append(dict(clip_start=s0, clip_end=s1, zone_start=r['start'], zone_end=r['end'], items=[r]))
    reel = 0.0
    for k, m in enumerate(out, 1):
        rs = m['items']
        m.update(n=k, reel_start=reel, seconds=m['clip_end'] - m['clip_start'],
                 half=1 if m['clip_start'] < HALF_TIME[0] else 2,
                 goal='+'.join(sorted({r['goal'] for r in rs})),
                 zones=' + '.join(sorted({z for r in rs for z in r['zones']})))
        reel += m['seconds']
    return out


def describe_players(m):
    rs = m['items']
    m.update(red_player_frames=sum(r['teams']['red'] for r in rs), green_player_frames=sum(r['teams']['green'] for r in rs),
             max_players_in_zone=max(r['maxp'] for r in rs), stretches=len(rs))
    m['clip'] = f"{m['n']:03d}_{fmt_t(m['clip_start'])[:-3].replace(':', '-')}_{m['goal']}.mp4"


def describe_actions(m):
    acts = [x for r in m['items'] for x in r['parts']]
    best = min((x['action'] for x in acts), key=ACTIONS.index)
    m.update(action=best, team='+'.join(sorted({r['team'] for r in m['items']})),
             actions=', '.join(f"{fmt_t(x['start'])[:-3]} {x['team']} {x['zone']} {x['action']}" for x in acts),
             ball_speed=max(x['ball_speed'] for x in acts),
             motion=min((x['motion'] for x in acts if 'motion' in x), default=''))
    m['clip'] = (f"{m['n']:03d}_{fmt_t(m['clip_start'])[:-3].replace(':', '-')}_{m['goal']}_{m['team']}_"
                 f"{best.replace(' ', '-')}.mp4")


COLS = {
    'players': ['red_player_frames', 'green_player_frames', 'max_players_in_zone', 'stretches'],
    'actions': ['team', 'action', 'actions', 'ball_speed', 'motion'],
}


def video_duration(video):
    r = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', video],
                       capture_output=True, text=True)
    try:
        return float(r.stdout.strip())
    except ValueError:
        return float('inf')


def cut(video, offset, m, path, crf):
    """Frame-accurate cut (re-encoded) of [clip_start, clip_end] in original-video time."""
    t0 = max(0.0, m['clip_start'] - offset)
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-ss', f'{t0:.3f}', '-i', video, '-t', f"{m['seconds']:.3f}",
                    '-map', '0:v:0', '-map', '0:a:0?', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', str(crf),
                    '-pix_fmt', 'yuv420p', '-r', '30000/1001', '-c:a', 'aac', '-ar', '48000', '-ac', '2', '-b:a', '128k',
                    '-movflags', '+faststart', path], check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('detections')
    ap.add_argument('--out', default='assist_zone_out')
    ap.add_argument('--mode', choices=['actions', 'players'], default='actions')
    ap.add_argument('--actions', default=','.join(ACTIONS), help=f'--mode actions: which actions (default: all of {ACTIONS})')
    ap.add_argument('--all-teams', action='store_true', help='--mode actions: also the defending team')
    ap.add_argument('--team', choices=['red', 'green'], help='--mode actions: only this team')
    ap.add_argument('--min-motion', type=float, default=0.0,
                    help='--mode actions: drop dead ball / set pieces: players slower than this (m/s) before the action; try 1.6')
    ap.add_argument('--min-poss', type=float, default=0.0, help='--mode actions: min seconds with the ball')
    ap.add_argument('--name', help='output name (default: the mode)')
    ap.add_argument('--pre', type=float, default=3.0, help='seconds kept before the moment')
    ap.add_argument('--post', type=float, default=3.0, help='seconds kept after the moment')
    ap.add_argument('--video', help='the full match video (original times): cut the clips from it')
    ap.add_argument('--video-offset', type=float, default=0, help='s: the video file starts at this original time')
    ap.add_argument('--no-reel', action='store_true', help='clips only, no joined reel')
    ap.add_argument('--crf', type=int, default=20, help='x264 quality (lower = better, bigger)')
    a = ap.parse_args()

    data = load(a.detections)
    video_len = data['frames'][-1]['t'] + 0.5
    if a.mode == 'players':
        items = zone_stretches(data['frames'])
        what = 'stretches with a player in an assist zone'
    else:
        acts = [x.strip() for x in a.actions.split(',') if x.strip()]
        bad = [x for x in acts if x not in ACTIONS]
        if bad:
            raise SystemExit(f'unknown action(s) {bad}; choose from {ACTIONS}')
        items = action_moments(data, acts, a.all_teams, team=a.team, min_motion=a.min_motion, min_poss=a.min_poss)
        what = f'plays with a player + the ball in an assist zone and a {"/".join(acts)}'
    ms = windows(items, a.pre, a.post, video_len)
    for m in ms:
        (describe_players if a.mode == 'players' else describe_actions)(m)

    os.makedirs(a.out, exist_ok=True)
    cols = ['n', 'clip_start', 'clip_end', 'clip_start_s', 'clip_end_s', 'seconds', 'zone_start', 'zone_end',
            'reel_start', 'half', 'goal', 'zones'] + COLS[a.mode] + ['clip']
    name = a.name or a.mode
    csv_path = os.path.join(a.out, f'assist_zone_{name}.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f); w.writerow(cols)
        for m in ms:
            row = dict(m, clip_start_s=round(m['clip_start'], 2), clip_end_s=round(m['clip_end'], 2),
                       seconds=round(m['seconds'], 1))
            for c in ('clip_start', 'clip_end', 'zone_start', 'zone_end', 'reel_start'):
                row[c] = fmt_t(m[c])
            w.writerow([row[c] for c in cols])
    total = sum(m['seconds'] for m in ms)
    print(f"{len(items)} {what} -> {len(ms)} clips (+{a.pre:g} s before / +{a.post:g} s after, overlaps merged): "
          f"{total / 60:.1f} min of video")
    if a.mode == 'actions':
        print('  by action:', dict(collections.Counter(m['action'] for m in ms)))
    print('->', csv_path)

    if not a.video:
        return
    if not shutil.which('ffmpeg'):
        raise SystemExit('ffmpeg not found (needed to cut the clips)')
    vend = video_duration(a.video) + a.video_offset
    cdir = os.path.join(a.out, f'clips_{name}'); os.makedirs(cdir, exist_ok=True)
    done = []
    for m in ms:
        if m['clip_start'] >= vend:
            print(f"  {m['n']:3d}/{len(ms)}  {fmt_t(m['clip_start'])[:-3]}  past the end of the video file - skipped")
            continue
        print(f"  {m['n']:3d}/{len(ms)}  {fmt_t(m['clip_start'])[:-3]} - {fmt_t(m['clip_end'])[:-3]}  {m['clip']}")
        cut(a.video, a.video_offset, m, os.path.join(cdir, m['clip']), a.crf)
        done.append(m)
    if done and not a.no_reel:
        lst = os.path.join(a.out, 'clips.txt')
        with open(lst, 'w') as f:
            for m in done:
                f.write(f"file '{os.path.abspath(os.path.join(cdir, m['clip']))}'\n")
        reel = os.path.join(a.out, f'assist_zone_{name}_reel.mp4')
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'concat', '-safe', '0', '-i', lst, '-c', 'copy',
                        '-movflags', '+faststart', reel], check=True)
        os.remove(lst)
        print('reel ->', reel)


if __name__ == '__main__':
    main()
