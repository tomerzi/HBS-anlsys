#!/usr/bin/env python3
"""Review page of NEW candidate red actions in the assist zones (not among the approved plays).

  python make_red_candidates.py game.mp4 results/full_match/detections_ballA_fixed.pkl.gz \
      --ballnet results/ballnet/h2/net.csv --out tools/red_candidates

Two kinds of candidate, both at the green keeper's goal (B before the half split, A after):
  new        a red play the rebuilt analysis finds (fixed detections, all labels, confident network points as
             anchors) that does not overlap an approved play
  contested  a shot / cross / pass (into box) the analysis gave to a NON-red player while a red player was within
             --reach metres of the ball: in a duel the nearest foot is often the defender's
Each candidate is a card with frames from 1.5 s before to 2.5 s after (zones, players, ball drawn as in the review
clips).  The person answers: interesting red action or not.  Writes <out>/cards.json and page_<k>.html
(tools/funnel_template.html; answers land in the page's `funnel` collection).
"""
import argparse, base64, bisect, csv, json, math, os
import cv2
import analyze_events as ae
from assist_zone_events import fmt_t
from review_stage import draw_frame
from ball_truth import load_truth, load_heights, load_net_anchors
from review_actions import KEEP

HALF_SPLIT = 3300
HERE = os.path.dirname(os.path.abspath(__file__))
HE = {'shot': 'בעיטה', 'cross': 'הגבהה', 'pass into box': 'מסירה לרחבה', 'pass': 'מסירה', 'dribble into box': 'כדרור לרחבה'}
tsec = lambda s: sum(float(x) * m for x, m in zip(s.split(':'), (3600, 60, 1)))
green_goal = lambda t: 'B' if t < HALF_SPLIT else 'A'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('video'); ap.add_argument('detections'); ap.add_argument('--out', default='tools/red_candidates')
    ap.add_argument('--approved', default='results/review/red_assist_zone_actions_index.csv')
    ap.add_argument('--ballnet', nargs='*'); ap.add_argument('--ballnet-thr', type=float, default=0.9)
    ap.add_argument('--reach', type=float, default=2.0)
    ap.add_argument('--width', type=int, default=640); ap.add_argument('--quality', type=int, default=60)
    ap.add_argument('--max-mb', type=float, default=11.0)
    a = ap.parse_args()
    truth = load_truth()
    ae.ANCHORS = (load_net_anchors(a.ballnet, a.ballnet_thr, truth) if a.ballnet else truth) or None
    ae.HEIGHTS = load_heights()
    data = ae.load(a.detections)
    data['frames'] = [f for f in data['frames'] if f['t'] < ae.MATCH_END]
    built = {}
    for st in ae.stretches(data['frames']):
        g = ae.stretch_goal(st)
        if g:
            for f, b in zip(st, ae.build(st, g)):
                if b:
                    built[f['t']] = (f, b, g)
    keys = sorted(built)
    s2, s3, s4, _ = ae.analyze(data, HALF_SPLIT)
    approved = [(tsec(r['start']) - 3, tsec(r['end']) + 3) for r in csv.DictReader(open(a.approved))]
    rej = [tsec(r['start']) for r in csv.DictReader(open('results/review/rejected_plays.csv')) if r['team'] == 'red']
    hit = lambda s, e, iv: any(x < e and y > s for x, y in iv)

    cand = []
    sig = [e for e in s4 if e['action'] in ae.SIGNIFICANT and e['attacking']]
    for m in ae.moments(sig):
        if any(abs(m['start'] - b) < 0.5 for b in rej):       # the person already said: not interesting
            continue
        if m['action'] in KEEP and m['team'] == 'red' and not hit(m['start'], m['end'], approved):
            cand.append(dict(kind='new', s=m['start'], e=m['end'], action=m['action'], zone=m.get('zone', '')))
    for e in s4:
        if e['goal'] != green_goal(e['start']) or e['team'] == 'red' or e['action'] not in HE:
            continue
        best = None
        for t in keys[bisect.bisect_left(keys, e['start'] - 0.35):bisect.bisect_right(keys, e['start'] + 0.15)]:
            b = built[t][1]
            if not b['ball']:
                continue
            for p in b['players']:
                if p[1] == 'red':
                    d = math.hypot(p[2] - b['ball'][0], p[3] - b['ball'][1])
                    best = d if best is None or d < best else best
        if best is not None and best <= a.reach and not hit(e['start'], e['end'], approved):
            cand.append(dict(kind='contested', s=e['start'], e=e['end'], action=e['action'], zone=e.get('zone', ''), dist=round(best, 1)))
    cand.sort(key=lambda c: c['s'])
    merged = []
    for c in cand:                                    # one card per moment: candidates within 4 s join
        if merged and c['s'] - merged[-1]['e'] <= 4:
            m = merged[-1]; m['e'] = max(m['e'], c['e']); m['parts'].append(c)
        else:
            merged.append(dict(s=c['s'], e=c['e'], parts=[c]))
    cards = []
    for i, m in enumerate(merged, 1):
        s, e = m['s'] - 1.5, min(m['e'], m['s'] + 6) + 2.5
        note = ' · '.join(dict.fromkeys(
            ('חדש: ' if p['kind'] == 'new' else 'שויך לירוק, אדום צמוד: ') + HE.get(p['action'], p['action']) for p in m['parts']))
        if any(m['s'] - 1 <= t <= m['e'] + 1 for t in rej):
            note += ' · פעם סימנת "לא מעניין"'
        k = max(4, min(6, math.ceil((e - s) / 1.2)))
        cards.append(dict(id=f'rc{i:03d}', stage=4, verdict='yes', n=i, s=round(s, 2), e=round(e, 2),
                          time=fmt_t(max(0, s))[:-3] + '–' + fmt_t(e)[:-3], dur=round(e - s, 1), note=note,
                          q='זו פעולה מעניינת של האדומים באזור האסיסט?', zone=m['parts'][0]['zone'],
                          kinds=sorted({p['kind'] for p in m['parts']}), actions=[p['action'] for p in m['parts']],
                          ts=[round(s + (e - s) * (j + 0.5) / k, 2) for j in range(k)]))
    print(len(cand), 'candidates ->', len(cards), 'cards', flush=True)

    cap = cv2.VideoCapture(a.video); fps = cap.get(5)
    for c in cards:
        c['src'] = []
        for t in c['ts']:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps))); ok, img = cap.read()
            if not ok:
                continue
            j = bisect.bisect_left(keys, t - 0.06)
            if j < len(keys) and abs(keys[j] - t) <= 0.06:
                img = draw_frame(img, built[keys[j]], 3)
            img = cv2.resize(img, (a.width, round(img.shape[0] * a.width / img.shape[1])), interpolation=cv2.INTER_AREA)
            c['src'].append('data:image/jpeg;base64,' + base64.b64encode(cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, a.quality])[1]).decode())
    os.makedirs(a.out, exist_ok=True)
    json.dump([{k: v for k, v in c.items() if k != 'src'} for c in cards], open(os.path.join(a.out, 'cards.json'), 'w'), ensure_ascii=False)
    tpl = open(os.path.join(HERE, 'tools', 'funnel_template.html')).read()
    tpl = (tpl.replace('<title>Funnel check __PAGE__</title>', '<title>Red candidates __PAGE__</title>')
           .replace('שלב __STAGE__: __TITLE__', 'פעולות אדומות חדשות לבדיקה')
           .replace('<button class="main" id="rest">', '<button class="main" id="rest" hidden>')
           .replace('כן = מה שהניתוח השאיר בשלב הזה · לא = מה שהניתוח זרק.',
                    '✓ = פעולה אדומה מעניינת · ✗ = לא. "חדש" = הניתוח המתוקן מצא; "שויך לירוק" = בעיטה/מסירה שנרשמה על ירוק כשאדום צמוד לכדור.'))
    pages, cur, size = [], [], 0
    for c in cards:
        cs = sum(len(x) for x in c['src'])
        if cur and size + cs > a.max_mb * 1e6:
            pages.append(cur); cur, size = [], 0
        cur.append(c); size += cs
    pages.append(cur)
    for p, group in enumerate(pages, 1):
        html = (tpl.replace('__PAGE__', str(p)).replace('__PAGES__', str(len(pages))).replace('__STAGE__', '4').replace('__TITLE__', '')
                .replace('__CARDS__', json.dumps(group, ensure_ascii=False, separators=(',', ':')).replace('<', '\\u003c')))
        path = os.path.join(a.out, f'page_{p}.html'); open(path, 'w').write(html)
        print(f'{path}: {len(group)} cards, {os.path.getsize(path) / 1e6:.1f} MB')


if __name__ == '__main__':
    main()
