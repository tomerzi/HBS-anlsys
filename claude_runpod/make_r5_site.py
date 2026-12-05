#!/usr/bin/env python3
"""One labelling site for round 5: index.html (the tool with a segment picker) + seg_<n>.json per segment.

  python claude_runpod/make_r5_site.py tools/ball_seq_r5 --out /tmp/r5_site

Reads the per-segment pages written by make_suspect_pages.py (their embedded frames) and the suspect template, and
turns the template into a page that fetches one segment at a time, so 12 segments fit one artifact.  Answers go to
the artifact's database (collection "seq", one document per frame id) and to the phone (localStorage).
"""
import argparse, glob, json, os, re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('pages'); ap.add_argument('--out', required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    segs = []
    for p in sorted(glob.glob(os.path.join(a.pages, 'page_*.html')), key=lambda s: int(re.findall(r'\d+', os.path.basename(s))[0])):
        m = re.search(r'<script id="frames" type="application/json">(.*?)</script>', open(p).read(), re.S)
        fr = json.loads(m.group(1)); n = fr[0]['seq']
        open(os.path.join(a.out, f'seg_{n}.json'), 'w').write(json.dumps(fr, separators=(',', ':'), ensure_ascii=False))
        segs.append(dict(n=n, frames=len(fr), sus=sum(bool(f.get('sus')) for f in fr), time=fr[0]['time'][:7]))

    s = open(os.path.join(ROOT, 'claude_runpod', 'ball_seq_suspect_template.html')).read()
    rep = [
        ('<script id="frames" type="application/json">__FRAMES__</script>',
         '<script id="segs-data" type="application/json">' + json.dumps(segs).replace('<', '\\u003c') + '</script>'),
        ('<title>Ball check round 5 · segment __PAGE__</title>',
         '<!DOCTYPE html>\n<html lang="he" dir="rtl"><head><meta charset="utf-8">'
         '<meta name="viewport" content="width=device-width, initial-scale=1">\n<title>Ball check round 5</title>'),
        ("$('m-name').textContent = 'רצף ' + f.seq + '/' + nseq + ' · פריים '", "$('m-name').textContent = 'קטע ' + f.seq + ' · פריים '"),
        ('<h1>רצפים · סבב __ROUND__ · דף __PAGE__/__PAGES__</h1>', '<h1>בדיקת כדור · סבב 5</h1>'),
        ('<div class="meta">', '<div class="segs" id="segs"></div>\n  <div class="meta">'),
        (".strip .s-flag{background:var(--bad)}",
         ".strip .s-flag{background:var(--bad)}\n.segs{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:5px}"
         ".segs button{min-height:44px;border-radius:8px;border:1px solid var(--line);background:var(--panel);color:var(--ink);font:13px system-ui,sans-serif;padding:2px}"
         ".segs button.on{border-color:var(--you);background:#173451}.segs small{display:block;color:var(--mute);font-size:11px}"
         "@media(max-width:420px){.segs{grid-template-columns:repeat(4,minmax(0,1fr))}}"
         ".strip{overflow-x:auto;gap:1px}.strip button{flex:0 0 6px;height:26px}.strip button.cur{flex-basis:12px}"),
        ("const KEY = 'bs-r__ROUND__-p__PAGE__';", "let KEY = 'bs-r5-s1', SEG = 0, ALL = {}; const SEGS = JSON.parse($('segs-data').textContent);"),
    ]
    for x, y in rep:
        assert s.count(x) == 1, x
        s = s.replace(x, y)
    s = s.replace('__ROUND__', '5')
    i0 = s.index('async function start() {'); i1 = s.index('start().catch(')
    s = s[:i0] + START + s[i1:].replace("start().catch(e => { $('count').textContent = 'שגיאה בטעינה';",
                                          "start().catch(e => { $('count').textContent = 'שגיאה בטעינה';", 1)
    open(os.path.join(a.out, 'index.html'), 'w').write(s)
    print(f"{a.out}/index.html + {len(segs)} segments, {sum(x['frames'] for x in segs)} frames, {sum(x['sus'] for x in segs)} suspect")


START = r"""function segButtons() {
  $('segs').replaceChildren(...SEGS.map(g => { const b = document.createElement('button');
    b.className = g.n === SEG ? 'on' : ''; b.textContent = 'קטע ' + g.n;
    const sm = document.createElement('small'); sm.textContent = g.time + ' · ⚠' + g.sus; b.append(sm);
    b.onclick = () => { if (g.n !== SEG) { location.hash = 'seg-' + g.n; } }; return b; }));
}
async function loadSeg(n) {
  SEG = n; segButtons(); $('count').textContent = 'טוען קטע ' + n + '…';
  const r = await fetch('seg_' + n + '.json'); if (!r.ok) throw new Error('seg ' + n + ' ' + r.status);
  F = await r.json(); KEY = 'bs-r5-s' + n; A = lsGet(); H = {}; i = 0; moved = false;
  F.forEach(f => { if (ALL[f.id]) A[f.id] = ALL[f.id]; }); restoreHeights();
  show(Math.max(0, F.findIndex(f => !A[f.id])));
}
const segFromHash = () => { const m = /^#seg-(\d+)$/.exec(location.hash); const n = m ? +m[1] : 1; return SEGS.some(g => g.n === n) ? n : 1; };
async function start() {
  segButtons();
  addEventListener('hashchange', () => loadSeg(segFromHash()).catch(e => { $('diag').textContent = 'load error: ' + (e.message || e); }));
  await loadSeg(segFromHash());
  db = window.claude ? await window.claude.use('db').catch(() => null) : null; dbState = db ? 'db ok' : 'no db'; diag('start');
  if (!db) { $('status').className = 'status warn'; $('status').textContent = 'שמירה בשרת לא זמינה – התשובות נשמרות במכשיר; בסוף לחץ "שלח"'; return; }
  window.claude.use('user').then(u => u && u.id()).then(id => { me = id || null; }).catch(() => {});
  const timer = setTimeout(() => { $('status').textContent = 'טעינת התשובות השמורות מתעכבת…'; }, 10000);
  let first = true;
  db.collection('seq').onSnapshot(snap => {
    clearTimeout(timer); const inDb = new Set();
    snap.docs.forEach(d => { const v = d.data(); if (v && v.id) { ALL[v.id] = v; inDb.add(v.id); if (F.some(f => f.id === v.id)) A[v.id] = v; } });
    if (first) { first = false; restoreHeights(); const L = lsGet(); Object.values(L).filter(a => a && a.id && !inDb.has(a.id)).forEach(a => db.collection('seq').doc(a.id).set(a).catch(() => {}));
      if (!moved) show(Math.max(0, F.findIndex(f => !A[f.id]))); else { strip(); progress(); } }
    else { strip(); progress(); }
  }, e => { clearTimeout(timer); dbState = 'read error ' + (e.code || e.message); diag('read'); });
}
"""

if __name__ == '__main__':
    main()
