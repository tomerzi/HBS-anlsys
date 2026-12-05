#!/usr/bin/env python3
"""Funnel check pages: did each stage of the red team's assist-zone analysis say YES and NO in the right places?

  python make_funnel_check.py game.mp4 results/full_match/detections_ballA.pkl.gz --out tools/funnel_check

The green keeper's goal = the goal red attacks (B in the first half, A in the second).  Only played time
(ballnet/periods.py).  Four stages, each split into YES (what the analysis kept) and NO (what it dropped):
  1 goal in view      YES: the green keeper's goal is on screen   NO: the rest (other goal / no goal)
  2 red in zone       YES: a red player is in an assist zone       NO: rest of stage-1 YES time
  3 ball in zone      YES: a red player has the ball in a zone     NO: rest of stage-2 YES time
  4 action            YES: the interesting actions (the red clips) NO: stage-3 moments without one
Each segment becomes a card with a few frames (zones, red players, ball drawn as in the review clips); the person
flags only the wrong cards.  Pages are split to stay under --max-mb.  Writes <out>/cards.json and page_<k>.html.
"""
import argparse, base64, bisect, csv, json, math, os, sys
import cv2
import analyze_events as ae
from assist_zone_events import make_zones, zone_of, fmt_t
from review_stage import draw_frame, subtract
from ball_truth import load_truth, load_heights
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ballnet'))
from periods import PLAY, in_play

HALF_SPLIT = 3300
HERE = os.path.dirname(os.path.abspath(__file__))
TITLE = {1: 'השער של השוער הירוק בתמונה', 2: 'שחקן אדום ב-assist zone', 3: 'הכדור ב-assist zone אצל אדום',
         4: 'פעולה מעניינת (מסירה / מסירה לרחבה / הרמה / בעיטה)'}
Q = {(1, 'yes'): 'רואים את השער של השוער הירוק?', (1, 'no'): 'נכון שלא רואים את השער של השוער הירוק?',
     (2, 'yes'): 'יש שחקן אדום בתוך אחד האזורים?', (2, 'no'): 'נכון שאין שחקן אדום בתוך האזורים?',
     (3, 'yes'): 'הכדור בתוך אזור, אצל שחקן אדום?', (3, 'no'): 'נכון שהכדור לא באזור אצל אדום?',
     (4, 'yes'): 'זו פעולה מעניינת, והסוג נכון?', (4, 'no'): 'נכון שאין כאן פעולה מעניינת?'}


def green_goal(t):
    return 'B' if t < HALF_SPLIT else 'A'


def runs(ts, flag, gap=0.5, pad=0.1, min_len=0.0):
    """Times where flag(t) holds, merged across gaps <= gap s."""
    out = []
    for t in ts:
        if flag(t):
            if out and t - out[-1][1] <= gap:
                out[-1][1] = t
            else:
                out.append([t, t])
    return [[s - pad, e + pad] for s, e in out if e - s >= min_len]


def overlaps(s, e, iv):
    return any(a < e and b > s for a, b in iv)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('video'); ap.add_argument('detections'); ap.add_argument('--out', default='tools/funnel_check')
    ap.add_argument('--actions', default='results/review/red_assist_zone_actions_index.csv')
    ap.add_argument('--width', type=int, default=640); ap.add_argument('--quality', type=int, default=58)
    ap.add_argument('--max-mb', type=float, default=11.0); ap.add_argument('--every', type=float, default=4.0)
    a = ap.parse_args()
    ae.ANCHORS = load_truth() or None; ae.HEIGHTS = load_heights()
    data = ae.load(a.detections)
    data['frames'] = [f for f in data['frames'] if f['t'] < ae.MATCH_END]; frames = data['frames']
    built = {}
    for st in ae.stretches(frames):
        g = ae.stretch_goal(st)
        if g:
            for f, b in zip(st, ae.build(st, g)):
                if b:
                    built[f['t']] = (f, b, g)
    keys = sorted(built)
    snap = lambda t: (lambda j: keys[j] if j < len(keys) and abs(keys[j] - t) <= 0.06 else None)(bisect.bisect_left(keys, t - 0.06))
    vlen = frames[-1]['t'] + 1

    # stage 1: goal views of the green keeper's goal
    gv = [r for r in ae.goal_views(frames, vlen) if r['reel'] == 'YES']
    s1y = [[r['start_s'], r['end_s']] for r in gv if r['goal'] == green_goal(r['start_s']) and in_play((r['start_s'] + r['end_s']) / 2)]
    other = [[r['start_s'], r['end_s']] for r in gv if [r['start_s'], r['end_s']] not in s1y]
    s1n = [x[:2] for x in subtract([[s, e] for s, e in PLAY], [[s - 0.3, e + 0.3] for s, e in s1y])]
    # stage 2: a red player inside a zone of that goal
    inside = lambda t: (lambda f, b, g: g == green_goal(t) and any(
        p[1] == 'red' and zone_of(p[2], p[3], make_zones(g)) for p in b['players']))(*built[t])
    s1keys = [t for t in keys if overlaps(t, t + 1e-6, s1y)]
    s2y = runs(s1keys, inside, gap=1.0, min_len=0.2)
    s2n = [x[:2] for x in subtract([[s, e] for s, e in s1y], s2y) if x[1] - x[0] >= 1.0]
    # stage 3: a red player has the ball in a zone (the analysis' own stage 3, red attacking the green goal)
    s2_, s3_, s4_, _ = ae.analyze(data, HALF_SPLIT)
    s3y = []
    for r in sorted(s3_, key=lambda r: r['start']):
        if r['team'] == 'red' and r['goal'] == green_goal(r['start']) and in_play(r['start']):
            s, e = r['start'] - 1.0, r['end'] + 1.0
            if s3y and s <= s3y[-1][1]:
                s3y[-1][1] = max(s3y[-1][1], e)
            else:
                s3y.append([s, e])
    s3n = [x[:2] for x in subtract([[s, e] for s, e in s2y], s3y) if x[1] - x[0] >= 1.0]
    # stage 4: the interesting actions (red clips) vs stage-3 moments with none
    tsec = lambda s: sum(float(x) * m for x, m in zip(s.split(':'), (3600, 60, 1)))
    acts = [(tsec(r['start']), tsec(r['end']), r) for r in csv.DictReader(open(a.actions))]
    rej = [tsec(r['start']) for r in csv.DictReader(open('results/review/rejected_plays.csv')) if r['team'] == 'red']
    s4y = [[s - 1.0, e + 1.5, r] for s, e, r in acts]
    s4n = [[s, e] for s, e in s3y if not overlaps(s, e, [(x[0], x[1]) for x in s4y])]
    s4kind = {i: ('פעם סימנת "לא מעניין"' if any(s - 1 <= t <= e + 1 for t in rej) else '')
              for i, (s, e) in enumerate(s4n)}

    cards = []
    def add(stage, verdict, segs, note=lambda i, s, e: ''):
        for i, seg in enumerate(segs):
            s, e = seg[0], seg[1]
            cards.append(dict(id=f's{stage}{verdict[0]}{i + 1:03d}', stage=stage, verdict=verdict, n=i + 1, s=round(s, 2),
                              e=round(e, 2), time=fmt_t(max(0, s))[:-3] + '–' + fmt_t(e)[:-3], dur=round(e - s, 1),
                              note=note(i, s, e), q=Q[(stage, verdict)]))
    add(1, 'yes', s1y)
    add(1, 'no', s1n, lambda i, s, e: 'השער השני בתמונה' if overlaps(s, e, other) else 'אף שער לא זוהה')
    add(2, 'yes', s2y); add(2, 'no', s2n)
    add(3, 'yes', s3y); add(3, 'no', s3n)
    add(4, 'yes', s4y, lambda i, s, e: f"#{s4y[i][2]['n']} {s4y[i][2]['action']} · {s4y[i][2].get('ball_height', '')}")
    add(4, 'no', s4n, lambda i, s, e: s4kind[i])
    for c in cards:
        k = max(2, min(5, math.ceil(c['dur'] / a.every) + 1)) if c['stage'] != 1 or c['verdict'] == 'yes' else max(2, min(4, math.ceil(c['dur'] / 8) + 1))
        c['ts'] = [round(c['s'] + (c['e'] - c['s']) * (j + 0.5) / k, 2) for j in range(k)]
    print({f"{st}{v}": sum(1 for c in cards if c['stage'] == st and c['verdict'] == v) for st in (1, 2, 3, 4) for v in ('yes', 'no')}, flush=True)

    cap = cv2.VideoCapture(a.video); fps = cap.get(5)
    allts = sorted({t for c in cards for t in c['ts']}); imgs = {}
    for n, t in enumerate(allts):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps))); ok, img = cap.read()
        if not ok:
            continue
        imgs[t] = img
        if n % 300 == 0:
            print(f'  frames {n}/{len(allts)}', flush=True)
    for c in cards:
        c['src'] = []
        for t in c['ts']:
            if t not in imgs:
                continue
            k = snap(t); img = imgs[t].copy()
            if k is not None:
                img = draw_frame(img, built[k], {1: 1, 2: 2, 3: 3, 4: 3}[c['stage']])
            img = cv2.resize(img, (a.width, round(img.shape[0] * a.width / img.shape[1])), interpolation=cv2.INTER_AREA)
            c['src'].append('data:image/jpeg;base64,' + base64.b64encode(cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, a.quality])[1]).decode())

    os.makedirs(a.out, exist_ok=True)
    json.dump([{k: v for k, v in c.items() if k != 'src'} for c in cards], open(os.path.join(a.out, 'cards.json'), 'w'), ensure_ascii=False)
    tpl = open(os.path.join(HERE, 'tools', 'funnel_template.html')).read()
    pages, cur, size = [], [], 0
    for c in cards:                                     # a page never mixes stages; split when it gets too big
        cs = sum(len(x) for x in c['src'])
        if cur and (cur[-1]['stage'] != c['stage'] or size + cs > a.max_mb * 1e6):
            pages.append(cur); cur, size = [], 0
        cur.append(c); size += cs
    pages.append(cur)
    for p, group in enumerate(pages, 1):
        st = group[0]['stage']
        html = (tpl.replace('__PAGE__', str(p)).replace('__PAGES__', str(len(pages))).replace('__STAGE__', str(st))
                .replace('__TITLE__', TITLE[st]).replace('__CARDS__', json.dumps(group, ensure_ascii=False, separators=(',', ':')).replace('<', '\\u003c')))
        path = os.path.join(a.out, f'page_{p}.html'); open(path, 'w').write(html)
        print(f'{path}: stage {st}, {len(group)} cards ({sum(c["verdict"] == "yes" for c in group)} yes), {os.path.getsize(path) / 1e6:.1f} MB')


if __name__ == '__main__':
    main()
