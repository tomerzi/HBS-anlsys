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
YES: 115 קטעים, 73.5 דק' | NO: 117 קטעים, 28.1 דק' | excluded: 15.6 דק'.

## תוצאות: קטעי השערים במשחק (`results/goal_views_full_match.csv`)
(הסריקה הראשונה, 3 פריימים לשנייה. שימשה לבניית דאטה-סט הכדור; הניתוח עצמו עובד לפי `goal_view_times.csv`.)
סריקה מלאה עם `find_goal_views.py` (כיול ישיר של שני השערים): 134 קטעים — שער A 41.4 דק', שער B 23.7 דק'.
קטעים שסומנו `halftime (warm-up)` הם חימום במחצית (בערך 0:48:30–1:01:30) ולא משחק.

## רק רגעי ה-ASSIST ZONE: זמנים וסרטונים (`assist_zone_clips.py`)
משאיר מהמשחק רק את הרגעים באזורי ה-Assist, עם 3 שניות לפני ו-3 אחרי (`--pre`/`--post`). חלונות שנוגעים זה בזה מאוחדים. כל הזמנים הם זמני הסרטון המקורי.
- `--mode actions` (ברירת מחדל): **גם שחקן וגם הכדור בתוך אותו אזור** (הכדור זוהה ליד הרגליים שלו לפחות בפריים אחד), ואחרי זה **פעולה משמעותית**: בעיטה לשער (shot), הרמה (cross), מסירה לרחבה (pass into box), מסירה (pass), בעיטה חזקה (kick). רק הקבוצה התוקפת (`--all-teams` מוסיף את המגינה). בחירת פעולות: `--actions shot,cross`.
  → `results/full_match/assist_zone/assist_zone_actions.csv`: 72 קטעים, 12.5 דק'.
- `--mode players`: כל רגע שיש שחקן באזור (= שלב 2). → `assist_zone_players.csv`: 109 קטעים, 62.9 דק'.

עמודות: `clip_start`/`clip_end` = החיתוך (כולל השניות לפני/אחרי), `zone_start`/`zone_end` = הרגע עצמו, `reel_start` = איפה הקטע מתחיל בסרטון המאוחד, `actions` = כל הנגיעות בקטע עם הזמן שלהן, `clip` = שם קובץ הקליפ.

סרטונים: עם `--video` נחתך קליפ לכל קטע (`clips_actions/`) וגם סרטון אחד מאוחד (`assist_zone_actions_reel.mp4`). צריך ffmpeg.
```bash
python assist_zone_clips.py results/full_match/detections_players.pkl.gz --out out --video game.mp4
python assist_zone_clips.py results/full_match/detections_players.pkl.gz --out out --video game.mp4 --mode players
```
אם קובץ הסרטון מתחיל באמצע המשחק: `--video-offset <שניות>`.

## סרטון עם סימונים (`draw_assist_clips.py`)
מקבל קובץ קטעים (CSV עם `clip_start`/`clip_end` בזמני הסרטון המקורי) ומצייר על כל קליפ: אזורי ה-Assist (צהוב = יש שחקן בפנים), מלבן לכל שחקן בצבע הקבוצה (עבה = בתוך האזור), הכדור והמסלול שלו בשנייה האחרונה, ומלבן צהוב סביב השחקן שמחזיק בכדור. למעלה: מספר הקטע, הפעולה והזמן בסרטון המקורי.
```bash
python draw_assist_clips.py results/full_match/detections_players.pkl.gz results/full_match/assist_zone/red_interesting_actions.csv game.mp4 --out red_drawn --title RED
```
`results/full_match/assist_zone/red_interesting_actions.csv`: 29 הפעולות המעניינות של האדומים (בעיטה לשער, הרמה, מסירה לרחבה), והסרטון המסומן `red_interesting_actions_drawn_720p.mp4` (4.6 דק').

### האדומים, גרסה 2: כדור ממודל A, בלי מצבים נייחים
- `results/full_match/detections_ballA_red_attacks.pkl.gz`: הזיהויים עם הכדור של מודל A (`models/ball_A_ours.pt`) בקטעים שבהם האדומים תוקפים (שער B במחצית 1, שער A במחצית 2). שאר הפריימים בלי שינוי. נוצר עם:
  `python redo_balls.py game.mp4 results/full_match/detections_players.pkl.gz --model A=ball_A_ours_openvino_model --only B1,A2` (מודל שהומר ל-OpenVINO, פי 3 מהר יותר על מעבד, בלי GPU).
- סינון של מצבים נייחים (`--min-motion 1.6`): כשמחכים לחוץ, קרן או בעיטה חופשית השחקנים כמעט עומדים (חציון מהירות בערך 1 מ'/ש', לעומת 2–5 במשחק חי). פעולה שלפניה 4 שניות של תנועה איטית נזרקת. כל קליפ מתחיל לכל היותר 1.5 שניות לפני הבעיטה.
  `python assist_zone_clips.py results/full_match/detections_ballA_red_attacks.pkl.gz --team red --actions "shot,cross,pass into box" --min-motion 1.6 --name red`
- אחרי מעבר ידני על כל הקליפים הוסרו עוד 2 (`red_review.csv`: מה נשאר ומה הוסר ולמה).
- התוצאה: `red_interesting_actions.csv` עם 17 קטעים (2 דקות), והסרטון המסומן `red_interesting_actions_drawn_720p.mp4`.

### מבט טקטי (`tactics.py`, ב-`draw_assist_clips.py`)
ליד כל קליפ יש פאנל של חצי המגרש במבט מלמעלה: כל שחקן שהמצלמה רואה (אדום/ירוק, אפור = שוער/שופט), הכדור והמסלול שלו, מי שמחזיק בכדור (טבעת צהובה) ואזורי ה-Assist. החלק של המגרש שמחוץ לתמונה מוצלל, כי שחקנים שם לא נראים. כיוון התצוגה כמו במצלמה: צד המצלמה למטה, שער B משמאל ושער A מימין. `--no-tactics` מבטל את הפאנל.
- `red_interesting_actions_tactics_720p.mp4`: הסרטון עם הפאנל.
- `red_tactics_stills/`: תמונה של כל פעולה ברגע הבעיטה. `red_tactics_sheet.jpg`: כל 17 המצבים בדף אחד.
- `red_tactics_at_kick.csv`: ספירות ברגע הבעיטה: כמה אדומים/ירוקים נראים, ברחבה, באזורים, וקרובים לשער יותר מהכדור.

## Frames where the ball model was wrong (`ball_hard_frames.py`)

Compares model A's raw detections with the offline-tracked ball (which sees the whole stretch) and exports the
frames worth correcting and adding to the ball training set:
`missed` (tracked ball, no detection near it), `low_conf` (found, conf < 0.25), `false_pos` (conf >= 0.3 'ball'
> 80 px from the tracked ball, e.g. shoes / heads / grass; real spare balls off the pitch or standing still are
not counted), `no_ball` (nothing during live play).  Frames of one kind are >= 0.5 s apart.

    python ball_hard_frames.py detections_A.pkl.gz game.mp4 --moments red_interesting_actions.csv --out ball_hard_red

Output: `images/` (full frames), `labels/` (YOLO, pre-filled with the tracked ball - check / fix by hand),
`review/` crops, `hard_frames.csv`, `sheet_<kind>.jpg`.  For the 17 red clips: 286 frames
(114 missed, 103 false_pos, 58 low_conf, 11 no_ball) - CSV + sheets in
`results/full_match/assist_zone/ball_hard_frames_red/` (the images themselves are not in git).

For retraining, a Roboflow-ready set from every stretch model A ran on (red attacks, B1 + A2), live play only:

    python ball_hard_frames.py detections_A.pkl.gz game.mp4 --all --gap 1.0 --min-motion 1.6 \
        --quota missed=250,false_pos=150,low_conf=150,no_ball=50 --splits --out ball_hard_all

600 frames (of 7,056 candidates, 3,834 in live play), picked evenly over the match; `train/ valid/ test/`
(419 / 105 / 76) by 2-minute blocks so near-identical frames never cross splits.  Labels are pre-filled only where
the model really detected the ball (low_conf, false_pos); `missed` / `no_ball` labels are empty - the tracker's
guess there is often metres off.  CSV + sheets: `results/full_match/assist_zone/ball_hard_frames_all/`.
