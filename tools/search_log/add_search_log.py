#!/usr/bin/env python3
"""Add the SEARCH LOG to the labelling pages: what the labeller looked at before answering.

  python tools/search_log/add_search_log.py            # patch the page templates in this repo (idempotent)
  python tools/search_log/add_search_log.py --edits    # print the edits as JSON (old_text -> new_text), for a live page

Why: the answers say where the ball WAS.  They do not say where the labeller LOOKED while the ball was hard to find
(zoom, moving the view, going back a frame, how long).  That search path is what the ball model should imitate.

What is written: collection "searchlog" in the page's database, apart from the answers (collection "seq" /
"ballmarks*"), in batches.  Frame pages (ball_seq*): one record per visit to a frame = frame id, time on the frame,
how it ended (answer / leave / hidden), the answer, and the events (open, z+, z-, pan, prev, next, pseq, nseq, strip,
key:*, h:*, need-h), each with ms since the frame opened and the view (cx, cy = centre in frame pixels, zw = width).
Video page (ball_review): one record per event (play, pause, brush0/1/2, back, fwd, seek, rate, open, next-change,
ver1/2, all-ok, clear, cands) with the stretch id, frame index, video time, speed and current brush.

Safety: every call is wrapped in try/catch, nothing here is awaited by the labelling code, a failed write is retried
later and then dropped, and no existing key, id or collection is touched.  Each old_text must occur exactly once.
"""
import json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

SEQ_LOG = r"""// SEARCH LOG: what the labeller looked at on each frame before answering (view centre, zoom, navigation, time).
// Apart from the answers (collection "searchlog"), written in batches; every step is wrapped, so a failure here can
// never block or change a label.  See tools/search_log/add_search_log.py.
const LOG = (() => {
  let cur = null, buf = [], busy = false, n = 0;
  const sid = Date.now().toString(36) + Math.random().toString(36).slice(2, 6);
  const safe = fn => (...a) => { try { return fn(...a); } catch (e) {} };
  const view3 = () => ({ cx: Math.round(cx), cy: Math.round(cy), zw: Math.round(zw) });
  const end = why => { if (!cur) return; cur.ms = Date.now() - cur.t0; cur.end = why; if (cur.ms > 150 || cur.ev.length > 1 || cur.ans) buf.push(cur); cur = null; if (buf.length >= 20) send(); };
  async function send() { if (busy || !db || !buf.length) return; busy = true; const part = buf.splice(0, 20), key = sid + '-' + String(n++).padStart(4, '0');
    try { await db.collection('searchlog').doc(key).set(Object.assign({ sid, page: KEY, at: Date.now(), visits: part }, me ? { by: me } : {})); }
    catch (e) { if (buf.length < 400) buf.unshift(...part); }
    busy = false; }
  const open = f => { if (!f || (cur && cur.id === f.id)) return; end('leave'); const s = suggest(i);
    cur = { id: f.id, seq: f.seq, k: f.k, t0: Date.now(), had: !!A[f.id], sug: s ? s.src : null, ev: [Object.assign({ e: 'open', ms: 0 }, view3())] }; };
  setInterval(safe(() => { send(); }), 15000);
  addEventListener('visibilitychange', safe(() => { if (document.hidden) { end('hidden'); send(); } else open(F[i]); }));
  addEventListener('pagehide', safe(() => { end('hidden'); send(); }));
  return {
    open: safe(open),
    ev: safe(type => { if (cur && cur.ev.length < 60) cur.ev.push(Object.assign({ e: String(type).slice(0, 20), ms: Date.now() - cur.t0 }, view3())); }),
    answer: safe(a => { if (!cur) return; cur.ans = { v: a.verdict, how: a.how || null, x: a.x == null ? null : a.x, y: a.y == null ? null : a.y, h: a.h || null }; end('answer'); }),
  };
})();

"""

SEQ = [
    ("async function save(a) {", SEQ_LOG + "async function save(a) {"),
    ("heightUI(); strip(); draw(); progress(); lsSet();", "heightUI(); strip(); draw(); progress(); lsSet(); LOG.open(f);"),
    ("save(a); flash = css(a.verdict === 'ok' ? '--ok' : '--you'); draw();",
     "save(a); LOG.answer(a); flash = css(a.verdict === 'ok' ? '--ok' : '--you'); draw();"),
    ("$('status').textContent = 'בחר גובה: קרקע / אוויר / לא בטוח'; return; }",
     "$('status').textContent = 'בחר גובה: קרקע / אוויר / לא בטוח'; LOG.ev('need-h'); return; }"),
    ("cy = (e.clientY - r.top) / r.height * f.h; draw(); });", "cy = (e.clientY - r.top) / r.height * f.h; draw(); LOG.ev('pan'); });"),
    ("$('zin').onclick = () => { zw = Math.max(100, zw / 1.5); draw(); };", "$('zin').onclick = () => { zw = Math.max(100, zw / 1.5); draw(); LOG.ev('z+'); };"),
    ("$('zout').onclick = () => { zw = Math.min(F[i].w, zw * 1.5); draw(); };", "$('zout').onclick = () => { zw = Math.min(F[i].w, zw * 1.5); draw(); LOG.ev('z-'); };"),
    ("$('prev').onclick = () => { moved = true; show(i - 1); };", "$('prev').onclick = () => { moved = true; LOG.ev('prev'); show(i - 1); };"),
    ("$('next').onclick = () => { moved = true; show(i + 1); };", "$('next').onclick = () => { moved = true; LOG.ev('next'); show(i + 1); };"),
    ("$('pseq').onclick = () => { moved = true; const s", "$('pseq').onclick = () => { moved = true; LOG.ev('pseq'); const s"),
    ("$('nseq').onclick = () => { moved = true; const n", "$('nseq').onclick = () => { moved = true; LOG.ev('nseq'); const n"),
    ("b.onclick = () => { moved = true; show(m); }; return b; }));", "b.onclick = () => { moved = true; LOG.ev('strip'); show(m); }; return b; }));"),
    ("addEventListener('keydown', e => { if (e.key === 'ArrowLeft')",
     "addEventListener('keydown', e => { if (/^(Arrow|Enter$|[123]$)/.test(e.key)) LOG.ev('key:' + e.key); if (e.key === 'ArrowLeft')"),
    ("const f = F[i]; H[f.seq] = b.dataset.h; const a = A[f.id];", "const f = F[i]; H[f.seq] = b.dataset.h; LOG.ev('h:' + b.dataset.h); const a = A[f.id];"),
]

VIDEO_LOG = r"""// SEARCH LOG: how the reviewer moved through the video (play, pause, steps back, speed, brush).  Apart from the marks
// (collection "searchlog"), written in batches; every step is wrapped, so a failure here can never change a mark.
// See tools/search_log/add_search_log.py.
const LOG = (() => {
  let buf = [], busy = false, n = 0;
  const sid = Date.now().toString(36) + Math.random().toString(36).slice(2, 6);
  const safe = fn => (...a) => { try { return fn(...a); } catch (e) {} };
  async function send() { if (busy || !db || !buf.length) return; busy = true; const part = buf.splice(0, 100), key = sid + '-' + String(n++).padStart(4, '0');
    try { await db.doc('searchlog/' + key).set({ sid, at: Date.now(), events: part }); }
    catch (e) { if (buf.length < 1000) buf.unshift(...part); }
    busy = false; }
  setInterval(safe(() => { send(); }), 15000);
  addEventListener('visibilitychange', safe(() => { if (document.hidden) send(); }));
  addEventListener('pagehide', safe(() => { send(); }));
  return { ev: safe(type => { if (buf.length >= 1000) return;
    buf.push({ e: String(type).slice(0, 20), at: Date.now(), st: cur >= 0 && S[cur] ? S[cur].id : null, i: idx, t: v.src ? Math.round(now() * 100) / 100 : null, r: v.playbackRate, b: brush, ver, p: v.paused ? 1 : 0 });
    if (buf.length >= 100) send(); }) };
})();
function paint(a, i0, i1, val) {"""

VIDEO = [
    ("function paint(a, i0, i1, val) {", VIDEO_LOG),
    ("function setBrush(b) {\n", "function setBrush(b) {\n  LOG.ev('brush' + b);\n"),
    ("const toggle = () => { if (!v.src || cur < 0) return; if (v.paused) {", "const toggle = () => { if (!v.src || cur < 0) return; LOG.ev(v.paused ? 'play' : 'pause'); if (v.paused) {"),
    ("$('bBack').onclick = () => { if (cur >= 0) { v.pause(); seekIdx(idx - 1, false); } };", "$('bBack').onclick = () => { if (cur >= 0) { v.pause(); seekIdx(idx - 1, false); LOG.ev('back'); } };"),
    ("$('bFwd').onclick = () => { if (cur >= 0) { v.pause(); seekIdx(idx + 1, true); afterEdit(); } };", "$('bFwd').onclick = () => { if (cur >= 0) { v.pause(); seekIdx(idx + 1, true); afterEdit(); LOG.ev('fwd'); } };"),
    ("v.pause(); seekIdx(Math.floor((e.clientX - r.left) / r.width * S[cur].t.length), false); };", "v.pause(); seekIdx(Math.floor((e.clientX - r.left) / r.width * S[cur].t.length), false); LOG.ev('seek'); };"),
    ("b.onclick = () => { v.playbackRate = +b.dataset.r;", "b.onclick = () => { v.playbackRate = +b.dataset.r; LOG.ev('rate');"),
    ("renderList(); seekIdx(0, false); if (play && v.src) v.play().catch(() => {});", "renderList(); seekIdx(0, false); if (play && v.src) v.play().catch(() => {}); LOG.ev('open');"),
    ("function nextChange() { if (cur < 0) return; v.pause();", "function nextChange() { if (cur < 0) return; v.pause(); LOG.ev('next-change');"),
    ("function setVer(k) { if (cur >= 0) flush(); v.pause(); ver = k;", "function setVer(k) { if (cur >= 0) flush(); v.pause(); ver = k; LOG.ev('ver' + k);"),
    ("marks[S[cur].id].fill(1); afterEdit();", "marks[S[cur].id].fill(1); afterEdit(); LOG.ev('all-ok');"),
    ("marks[S[cur].id].fill(0); afterEdit();", "marks[S[cur].id].fill(0); afterEdit(); LOG.ev('clear');"),
    ("$('cands').onchange = () => {", "$('cands').onchange = () => { LOG.ev('cands');"),
]

FILES = [('tools/ball_seq_template.html', SEQ), ('claude_runpod/ball_seq_suspect_template.html', SEQ), ('ball_review/page/index.html', VIDEO)]


def patch(text, edits):
    for old, new in edits:
        assert text.count(old) == 1, f'expected exactly one: {old[:60]!r} (found {text.count(old)})'
        text = text.replace(old, new)
    return text


if __name__ == '__main__':
    if '--edits' in sys.argv:
        print(json.dumps({'seq': [dict(old_text=o, new_text=n) for o, n in SEQ], 'video': [dict(old_text=o, new_text=n) for o, n in VIDEO]}, ensure_ascii=False, indent=1))
        sys.exit()
    for path, edits in FILES:
        p = os.path.join(ROOT, path); s = open(p, encoding='utf8').read()
        if 'const LOG = (() => {' in s:
            print('already has the search log:', path); continue
        open(p, 'w', encoding='utf8').write(patch(s, edits)); print('patched', path)
