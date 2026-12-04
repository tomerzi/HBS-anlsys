# HBS-anlsys

## הורדת סרטון באיכות הגבוהה ביותר

### התקנה
```bash
pip install -r requirements.txt
```
נדרש גם **ffmpeg** (מיזוג וידאו+אודיו והגדלה):
- Windows: `winget install ffmpeg`
- macOS: `brew install ffmpeg`
- Linux: `sudo apt install ffmpeg`

מומלץ גם **deno** (yt-dlp משתמש בו כדי לקבל את כל הפורמטים מיוטיוב): https://deno.com

### שימוש
```bash
# הורדה באיכות המקורית הגבוהה ביותר (עד 4K/8K, HDR, 60fps אם קיים) — ללא קידוד מחדש
python download_video.py "https://youtu.be/11EuFBSSIfk"

# הורדה + הגדלה פי 2 עם ffmpeg (Lanczos + חידוד + הפחתת רעש)
python download_video.py "https://youtu.be/11EuFBSSIfk" --upscale 2

# הורדה + הגדלה פי 4 עם בינה מלאכותית (Real-ESRGAN) — התוצאה הטובה ביותר
python download_video.py "https://youtu.be/11EuFBSSIfk" --upscale 4 --ai

# אם יוטיוב מבקש "Sign in to confirm you're not a bot"
python download_video.py "https://youtu.be/11EuFBSSIfk" --cookies-from-browser chrome
```

הקבצים נשמרים בתיקייה `videos/`.

ל-`--ai` צריך להוריד את `realesrgan-ncnn-vulkan` מ-https://github.com/xinntao/Real-ESRGAN/releases ולהוסיף אותו ל-PATH (עובד עם כל כרטיס מסך שתומך ב-Vulkan).

> שים לב: GitHub חוסם קבצים מעל 100MB. כדי להעלות סרטון גדול לריפו צריך Git LFS:
> `git lfs install && git lfs track "videos/*" && git add .gitattributes`

## זיהוי כניסות ל-ASSIST ZONE (`assist_zone_events.py`)

מזהה את הרגע שבו שחקן נכנס לאחד מאזורי ה-Assist (מקצה רחבת ה-5 ועד 5 מ' מקו האורך, 21.5 מ' לעומק) — גם כשהמצלמה של Veo זזה.

- **עקיבת מצלמה**: מצלמת Veo קבועה ורק "מסתובבת" דיגיטלית, לכן כל פריים מתמפה לפריים הכיול (`calib/`) — optical flow בין פריימים + עיגון מחדש כל שנייה לבנק פריימי-מפתח שגדל אוטומטית.
- **שחקנים**: YOLO + ByteTrack, קבוצה לפי צבע חולצה (`TEAMS` בראש הקובץ).
- **פלט** (`--out`): `events.csv` (זמן, אזור, קבוצה, מיקום במטרים), תמונה לכל כניסה ב-`events/`, תמונות בדיקת כיול ב-`calib_check/`, ואופציונלית `annotated.mp4` (`--video-out`).
- אזורים: `A-near`/`A-far` ליד השער שבפריים הכיול (near = הצד של המצלמה). `B-near`/`B-far` בשער השני (כיול נפרד: `calib/refB_frame.png`).

### Kaggle (GPU)
```python
!git clone -q -b claude/gifted-hypatia-1zxelx https://github.com/tomerzi/HBS-anlsys
!pip install -q ultralytics lap
!python HBS-anlsys/assist_zone_events.py /kaggle/working/game.mp4 --out /kaggle/working/assist_out
```

## שחקן עם כדור ב-ASSIST ZONE (`assist_ball_events.py`)
1. **שלב 1 (מהיר, בלי GPU):** עוקב אחרי המצלמה ושומר רק את הקטעים שבהם רואים אזור Assist של שער A או B → `segments.csv`.
2. **שלב 2:** בקטעים האלה מזהה שחקנים וכדור (כדורים מחוץ למגרש נזרקים). אירוע = הכדור בתוך האזור ושחקן במרחק ≤1.8 מ' ממנו → `events.csv`, תמונה ב-`events/`, קליפ מצויר ב-`clips/` (2 שניות לפני עד 3 אחרי).
```python
!python HBS-anlsys/assist_ball_events.py /kaggle/working/clip_10_12.mp4 --out /kaggle/working/ball_10_12
```

## רשימת הזמנים שהניתוח עובד עליהם (`results/full_match/goal_view_times.csv`)
YES = כל קטע שהמצלמה על שער (כולל השניות שבהן השער יוצא מהתמונה, `keep_s`), NO = שאר הסרטון, excluded = הפסקה ואחרי שריקת הסיום (1:54:40).
זמנים מקוריים של הסרטון. נכתב מחדש בכל הרצה של `analyze_events.py`, ושלבים 2–4 עובדים רק על YES.
YES: 137 קטעים, 73.4 דק' | NO: 139 קטעים, 28.2 דק' | excluded: 15.6 דק'.

## סטטוס בדיקה בעין (`review_stage.py`, סרטונים ×4, מספר קטע לכל קליפ)
| שלב | רשימת הקטעים שנבדקו | סטטוס |
|---|---|---|
| שער בתמונה | `results/review/goal_in_view_index.csv` (YES 137 / NO 106) | אושר |
| שחקנים באזור אסיסט | `results/review/players_in_assist_zone_index.csv` (YES 161 / NO 268) | אושר, אחרי פיצול קטעים שעוברים משער לשער |
| כדור באזור אסיסט | `results/review/ball_in_assist_zone_index.csv` (YES 203 / NO 262) | נצפה; הוחלט להשאיר רק פעולות מעניינות (השורה הבאה) |
| פעולות באזור אסיסט: מסירה, מסירה לרחבה, הרמה, בעיטה | `results/review/assist_zone_actions_index.csv` (74 קטעים) | בבדיקה — לסמן `correct`/`note` לכל קטע |

הרשימות נכתבות בלי וידאו עם `python review_stage.py game.mp4 results/full_match/detections_players.pkl.gz --stage 2 --out results/review --index-only`.

### מאיפה ממשיכים
- זיהוי הכדור (מודל A, כל המשחק): `results/full_match/detections_ballA.pkl.gz` — כל השלבים מכאן והלאה עובדים עליו.
- קטעי הפעולות: `python review_actions.py game.mp4 results/full_match/detections_ballA.pkl.gz --out review/assist_zone_actions`
  כותב קובץ לכל קטע בשם `מספר_זמן-בסרטון_פעולה_שער_קבוצה.mp4` (למשל `023_0h41m12s_shot_goalA_red.mp4`), סרטון אחד של
  הכול (`assist_zone_actions_all.mp4`) ואת רשימת הקטעים. אפשר לעצור ולהמשיך מכל מספר קטע.

## תוצאות: קטעי השערים במשחק (`results/goal_views_full_match.csv`)
(הסריקה הראשונה, 3 פריימים לשנייה. שימשה לבניית דאטה-סט הכדור; הניתוח עצמו עובד לפי `goal_view_times.csv`.)
סריקה מלאה עם `find_goal_views.py` (כיול ישיר של שני השערים): 134 קטעים — שער A 41.4 דק', שער B 23.7 דק'.
קטעים שסומנו `halftime (warm-up)` הם חימום במחצית (בערך 0:48:30–1:01:30) ולא משחק.

### בדיקת הכדור בטלפון (`tools/ball_check/`)
`python make_ball_check.py game.mp4 results/full_match/detections_ballA.pkl.gz --out ball_check` מכין 279 פריימים
(שחרור הכדור בכל פעולה + 0.5 שנ' אחרי, וקפיצות של ה‑tracker) בשם `NNN_זמן_פעולה_clipNNN`, ו‑`tools/ball_check/index.html`
מציג כל פריים עם הכדור שה‑tracker בחר (ירוק) ומאפשר לסמן את הכדור האמיתי. התשובות נשמרות במסד הנתונים של הדף (אוסף `answers`,
מסמך לכל פריים לפי מספרו), כך שאפשר לעצור ולהמשיך מכל פריים.

### סבב תיוג 2 – הפעולות של האדומים (`tools/ball_check_red/`)
- תיוגי סבב 1 (279 פריימים): `results/ball_models/ball_truth_labels.csv` (`python ball_truth.py <answers dir>`). הם האמת לכדור
  המשחק – לא נשלחים ל‑Roboflow. ה‑tracker עובר בכוח דרך כל פריים מתויג (`analyze_events.ANCHORS`).
- כיוונון ה‑tracker על התיוגים: `python tune_ball_track.py results/full_match/detections_ballA.pkl.gz`
  (בלי עוגנים: 92 → 157 מתוך 214 – סינון "כדור עומד" כובה, כדורים באוויר עד 15 מ' מחוץ לקווים נשמרים).
- קליפי האדומים עם מספר פריים: `python review_actions.py game.mp4 results/full_match/detections_ballA.pkl.gz --team red --speed 2 --out review/red_assist_zone_actions`
  → `results/review/red_assist_zone_actions_index.csv` (32 קטעים, פריים התחלה/סוף).
- סבב 2: `python make_ball_check.py game.mp4 results/full_match/detections_ballA.pkl.gz --out ball_check_red --clips results/review/red_assist_zone_actions_index.csv`
  → 294 פריימים בתוך הקטעים של האדומים (כל 0.33 שנ', בלי פריימים שה‑tracker בטוח בהם).
