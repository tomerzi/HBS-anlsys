#!/usr/bin/env python3
"""Short video report for the analyst: slides (zones, method, numbers) + the approved red Assist Zone actions,
each with a title card and a caption bar.

  python make_report_video.py --clips review/red_assist_zone_actions --out review/assist_zone_report_video.mp4

Hebrew is drawn with Pillow's raqm layout (direction='rtl').  Output: 1280x720 H.264, yuv420p, faststart,
no audio - plays on a phone.
"""
import argparse, csv, glob, os, subprocess, tempfile
from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1280, 720, 30
FONT = '/usr/share/fonts/truetype/freefont/FreeSans.ttf'
BOLD = '/usr/share/fonts/truetype/freefont/FreeSansBold.ttf'
BG, INK, QUIET, ACC, RED = (18, 22, 28), (240, 242, 245), (160, 168, 178), (66, 133, 244), (220, 60, 60)
HE = {'shot': 'בעיטה', 'cross': 'הגבהה', 'pass into box': 'מסירה לרחבה', 'pass': 'מסירה'}
ZN = {'near': 'אזור קרוב', 'far': 'אזור רחוק'}
HT = {'ground': 'כדור על הקרקע', 'air': 'כדור באוויר'}


def f(size, bold=False):
    return ImageFont.truetype(BOLD if bold else FONT, size)


def text(d, xy, s, size, fill=INK, bold=False, anchor='ma'):
    d.text(xy, s, font=f(size, bold), fill=fill, anchor=anchor, direction='rtl', features=['-kern'])


def slide(lines, path, title=None, draw=None):
    im = Image.new('RGB', (W, H), BG); d = ImageDraw.Draw(im)
    y = 70
    if title:
        text(d, (W // 2, y), title, 46, bold=True); y += 90
    for s, size, col in lines:
        text(d, (W - 110, y), s, size, col, anchor='ra'); y += int(size * 1.7)
    if draw:
        draw(d)
    im.save(path)


def zones_slide(path):
    im = Image.new('RGB', (W, H), BG); d = ImageDraw.Draw(im)
    text(d, (W // 2, 40), 'ה-Assist Zone: שני אזורים ליד שער היריבה', 40, bold=True)
    s, cx, y0 = 12, W // 2, 150
    X = lambda u: cx + u * s; D = lambda m: y0 + m * s
    line = (120, 128, 138)
    d.line([(X(-34), D(0)), (X(34), D(0))], fill=line, width=3)
    d.line([(X(-34), D(0)), (X(-34), D(26))], fill=line, width=3); d.line([(X(34), D(0)), (X(34), D(26))], fill=line, width=3)
    d.rectangle([X(-20.16), D(0), X(20.16), D(16.5)], outline=line, width=2)
    d.rectangle([X(-9.16), D(0), X(9.16), D(5.5)], outline=line, width=2)
    d.rectangle([X(-3.66), D(0) - 18, X(3.66), D(0)], outline=INK, width=3)
    for u0, u1, name, n in ((-29, -9.16, ZN['far'], 'שבע פעולות מתוך 18'), (9.16, 29, ZN['near'], 'אחת-עשרה פעולות מתוך 18')):
        ov = Image.new('RGBA', (W, H)); od = ImageDraw.Draw(ov)
        od.rectangle([X(u0), D(0), X(u1), D(21.5)], fill=ACC + (60,), outline=ACC + (255,), width=4)
        im.paste(Image.alpha_composite(im.convert('RGBA'), ov).convert('RGB')); d = ImageDraw.Draw(im)
        text(d, ((X(u0) + X(u1)) / 2, D(8)), name, 30, bold=True)
        text(d, ((X(u0) + X(u1)) / 2, D(8) + 44), n, 22, QUIET)
    text(d, (cx, D(0) - 52), 'השער שהאדומים תוקפים', 22, QUIET)
    text(d, (X(30.5), D(21.5) + 14), 'עומק 21.5 מטר · מקצה רחבת ה-5 עד 5 מטר מקו הצד', 24, QUIET, anchor='ra')
    text(d, (cx, H - 60), 'אותם אזורים בשני השערים: שער B במחצית הראשונה, שער A בשנייה', 22, QUIET)
    im.save(path)


def caption(row, path):
    im = Image.new('RGBA', (W, 64), (0, 0, 0, 170)); d = ImageDraw.Draw(im)
    zone = ZN['near'] if row['zone'].endswith('near') else ZN['far']
    s = f"פעולה {row['n']} מתוך 18 · {row['start'][:7]} · {HE.get(row['action'], row['action'])} · {zone} · {HT.get(row['ball_height'], '')}"
    text(d, (W - 24, 14), s, 30, anchor='ra')
    im.save(path)


def card(row, path):
    im = Image.new('RGB', (W, H), BG); d = ImageDraw.Draw(im)
    zone = ZN['near'] if row['zone'].endswith('near') else ZN['far']
    half = 'מחצית ראשונה' if row['goal'] == 'B' else 'מחצית שנייה'
    text(d, (W // 2, 230), f"פעולה {row['n']}", 64, ACC, bold=True)
    text(d, (W // 2, 340), HE.get(row['action'], row['action']), 56, bold=True)
    text(d, (W // 2, 430), f"{zone} · {HT.get(row['ball_height'], '')}", 32, QUIET)
    text(d, (W // 2, 480), f"{half} · זמן בסרטון {row['start'][:7]}", 32, QUIET)
    im.save(path)


def still(png, sec, out):
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-loop', '1', '-t', str(sec), '-i', png, '-r', str(FPS),
                    '-vf', f'scale={W}:{H},format=yuv420p', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '24', out], check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--clips', default='review/red_assist_zone_actions')
    ap.add_argument('--index', default='results/review/red_assist_zone_actions_index.csv')
    ap.add_argument('--out', default='review/assist_zone_report_video.mp4')
    ap.add_argument('--crf', type=int, default=28)
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.index)))
    tmp = tempfile.mkdtemp(prefix='repvid-')
    parts = []

    def add_still(name, sec, make):
        png, mp4 = os.path.join(tmp, name + '.png'), os.path.join(tmp, name + '.mp4')
        make(png); still(png, sec, mp4); parts.append(mp4)

    acts = {}
    for r in rows:
        acts[r['action']] = acts.get(r['action'], 0) + 1
    add_still('s1', 4, lambda p: slide([('מה עשינו: איתור אוטומטי של פעולות התקפה של האדומים', 30, INK),
                                        ('ב-Assist Zone, מתוך סרטון Veo של המשחק המלא', 30, INK)], p,
                                       title='ניתוח Assist Zone – הפועל באר שבע'))
    add_still('s2', 7, zones_slide)
    add_still('s3', 8, lambda p: slide([
        ('1. זמן משחק בלבד, והשער של השוער הירוק בתמונה', 28, INK),
        ('2. מיפוי התמונה למגרש במטרים, גם כשהמצלמה זזה', 28, INK),
        ('3. זיהוי שחקנים ושיוך לקבוצה לפי צבע החולצה', 28, INK),
        ('4. מעקב אחרי הכדור: tracker, רשת שאומנה על המשחק, ותיוג ידני', 28, INK),
        ('5. סיווג הפעולה: מסירה, מסירה לרחבה, הגבהה, בעיטה', 28, INK),
        ('6. כל שלב נבדק ידנית; פעולות לא מעניינות הוצאו', 28, INK)], p, title='איך זה עובד'))
    add_still('s4', 6, lambda p: slide([
        (f"{len(rows)} פעולות מאושרות", 40, ACC),
        (f"בעיטות {acts.get('shot', 0)} · מסירות {acts.get('pass', 0)} · מסירות לרחבה {acts.get('pass into box', 0)} · הגבהות {acts.get('cross', 0)}", 30, INK),
        (f"מחצית ראשונה {sum(r['goal'] == 'B' for r in rows)} · מחצית שנייה {sum(r['goal'] == 'A' for r in rows)}", 30, INK),
        ('בקליפים: האזורים בצהוב, השחקנים מסומנים, הכדור בעיגול ירוק', 26, QUIET)], p, title='התוצאה'))
    clips = sorted(glob.glob(os.path.join(a.clips, '0[0-9][0-9]_*.mp4')))
    assert len(clips) == len(rows), (len(clips), len(rows))
    for r, c in zip(rows, clips):
        add_still(f"c{int(r['n']):02d}", 1.5, lambda p, r=r: card(r, p))
        cap = os.path.join(tmp, f"cap{int(r['n']):02d}.png"); caption(r, cap)
        out = os.path.join(tmp, f"v{int(r['n']):02d}.mp4")
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', c, '-i', cap, '-filter_complex',
                        f'[0:v]scale={W}:{H},fps={FPS}[v];[v][1:v]overlay=0:0,format=yuv420p', '-an',
                        '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '24', out], check=True)
        parts.append(out); print('clip', r['n'], flush=True)
    add_still('s9', 7, lambda p: slide([
        ('15 פעולות נוספות ממתינות לבדיקה ידנית', 32, INK),
        ('רובן במחצית השנייה; חלקן בעיטות שנרשמו על מגן ירוק במאבק צמוד', 28, QUIET),
        ('שלושה שערים אפשריים: 1:20:39 · 1:24:27 · 1:32:49', 28, QUIET),
        ('השלב הבא: שילוב רשת הכדור על כל המשחק ובנייה מחדש של הרשימה', 28, QUIET)], p, title='מה הלאה'))
    lst = os.path.join(tmp, 'list.txt')
    open(lst, 'w').write(''.join(f"file '{p}'\n" for p in parts))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'concat', '-safe', '0', '-i', lst, '-c:v', 'libx264',
                    '-profile:v', 'main', '-preset', 'medium', '-crf', str(a.crf), '-pix_fmt', 'yuv420p',
                    '-movflags', '+faststart', '-an', a.out], check=True)
    print('wrote', a.out, round(os.path.getsize(a.out) / 1e6, 1), 'MB')


if __name__ == '__main__':
    main()
