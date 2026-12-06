# ניתוח בעזרת Claude ו-Runpod: רשתות נוירונים

ענף: `claude-runpod-neural-net`, שנוצר מ-`claude/gifted-hypatia-1zxelx`.
המטרה: לשפר את זיהוי **הכדור** ואת זיהוי **השחקנים** במשחק (`game.mp4`), ולהריץ את מה שצריך GPU על Runpod.

## עיקרון: קודם מודדים, אחר כך משפרים
כל שינוי נמדד מול תיוגים שתויגו ביד ושהמודל לא ראה באימון. אם המספר לא השתפר, השינוי לא נכנס.

## מצב נוכחי של הכדור (`ball_error_breakdown.py`, רץ על CPU, עלות $0)
983 פריימים מתויגים עם כדור. הצלחה = הכדור שנבחר נמצא במרחק של פחות מ-18 פיקסלים מהתיוג.

| תוצאה | פריימים | % |
|---|---|---|
| הצלחה | 813 | 82.7 |
| הגלאי לא מצא כדור | 81 | 8.2 |
| הגלאי מצא, ה-tracker בחר תיבה אחרת | 89 | 9.1 |

כדור על הקרקע: 94% הצלחה (447/478). **כדור באוויר: 56% הצלחה (44/78).** בממוצע יש 2.79 תיבות "כדור" בכל פריים.

## השלבים: קלט ופלט

| # | שלב | קלט | פלט | איפה |
|---|---|---|---|---|
| 1 | Smoke test ל-TrackNet | `game.mp4` ו-60 דוגמאות | בדיקה שהצינור עובד, ומדידת מהירות אמיתית (צעדים לשנייה) | GPU |
| 2 | אימון TrackNet-lite | `game.mp4`, `ball_truth_labels.csv`, `ball_seq_labels.csv`, `pseudo.csv` | `best.pt`, `report.txt` (מודל מול tracker), `curves.png`, `val_vis/` | GPU |
| 3 | TrackNet על כל דקות המשחק | `game.mp4`, `best.pt` | `ball_tracknet.csv`: מיקום ו-score לכל פריים | GPU |
| 4 | חיבור ל-tracker ומדידה | `ball_tracknet.csv` ו-`detections_ballA` | טבלת הטעויות למעלה, לפני ואחרי | CPU |
| 5 | סט בדיקה לשחקנים | כ-100 פריימים עם תיבות מסומנות מראש | תיוגים ידניים מתוקנים (עבודת המשתמש) | ידני |
| 6 | השוואת גלאי שחקנים | 100 הפריימים המתויגים | precision ו-recall ל-`yolo11m`, `yolo11x`, SAHI ומודל כדורגל | GPU |
| 7 | שיוך קבוצות | תיבות השחקנים | SigLIP, UMAP, KMeans מול שיטת הצבע הנוכחית | GPU |
| 8 | הרצה מחדש של השחקנים | `game.mp4`, הגלאי הנבחר | `detections_players.pkl.gz` חדש | GPU |

## זמנים ומחירים (הערכה, תתעדכן אחרי שלב 1)
המחירים מקטלוג Runpod מ-5.12.2026, ל-Community cloud אם יש, אחרת ל-Secure.
כל ריצה כוללת כ-25 דקות של הכנה שלא תלויות ב-GPU: הורדת 2.45GB, התקנת תלויות וקריאת כ-18,000 פריימים מהווידאו (על ה-CPU).

**אימון TrackNet** (שלב 2, 30 epochs):

| GPU | זיכרון | $/שעה | זמן אימון | סה"כ זמן | עלות |
|---|---|---|---|---|---|
| RTX 2000 Ada | 16GB | 0.24 (Secure) | 2.5–4 ש' | ~3.5 ש' | ~$0.85 |
| L4 | 24GB | 0.44 | 2–3 ש' | ~3 ש' | ~$1.30 |
| A40 | 48GB | 0.35 | 1–1.5 ש' | ~1.6 ש' | ~$0.55 |
| **RTX 4090** | 24GB | **0.34** | **30–50 דק'** | **~1.1 ש'** | **~$0.40** |
| L40S | 48GB | 0.79 | 30–50 דק' | ~1.1 ש' | ~$0.90 |
| A100 SXM | 80GB | 1.39 | 30–45 דק' | ~1.05 ש' | ~$1.45 |
| H100 SXM | 80GB | 2.69 | 20–35 דק' | ~0.9 ש' | ~$2.40 |

**למה לא H100?** הרשת קטנה (כ-2 מיליון פרמטרים), וחלק גדול מהזמן הולך על קריאת הווידאו ב-CPU. GPU פי 8 יקר יותר חוסך רק דקות.

**כל התוכנית ב-RTX 4090:**

| שלב | זמן | עלות |
|---|---|---|
| 1 Smoke | ~20 דק' | ~$0.12 |
| 2 אימון | ~1.1 ש' | ~$0.40 |
| 3 TrackNet על כל המשחק (כ-54,000 פריימים ב-10fps) | ~40 דק' | ~$0.25 |
| 6–7 השוואות שחקנים וקבוצות | ~30 דק' | ~$0.20 |
| 8 הרצה מחדש של השחקנים | ~40–90 דק' (תלוי בגודל המודל) | ~$0.25–0.50 |
| **סה"כ** | **~4–5 ש' GPU** | **~$1.20–1.50** |

היתרה: $15. Pod ב-Community cloud נמחק עם הנתונים כשהיתרה מגיעה ל-$0, ולכן כל תוצאה יורדת ל-git מיד בסוף כל שלב.

## החלטה (5.12.2026): אימון רק על תיוגים שאושרו ידנית
**הסיבה:** בדיקה של הכלל שיוצר את התיוגים האוטומטיים (pseudo-labels), על הפריימים המתויגים ביד, נתנה 84% נכונים, 11% כדור במקום אחר ו-5% "כדור" כשאין כדור. כלומר בערך אחד מכל שישה תיוגים אוטומטיים עלול להיות שגוי.

**הנתונים:**
- `ball_truth_labels.csv`: verdict מסוג ok, cand, point או none. פריימים מסוג skip לא נכנסים.
- `ball_seq_labels.csv`: verdict מסוג ok, point, none או out.
- רק מזמן משחק, לפי `ballnet/periods.py`.

| | עם כדור | "אין כדור" | סה"כ |
|---|---|---|---|
| אימון | 790 | 70 | 860 |
| בדיקה (כל בלוק חמישי של 10 דק') | 193 | 12 | 205 |

**ההרצה:** `python ballnet/train.py --video game.mp4 --out run_human --pseudo ''`

**סיכון:** 860 דוגמאות זה מעט, ויש חשש ל-overfitting, כלומר שינון במקום למידה. ההגנות:
- augmentation בחיתוכים אקראיים.
- שמירה של `best.pt` לפי ציון הבדיקה בלבד.
- הגרף `curves.png` מראה מתי הבדיקה מפסיקה להשתפר בזמן שהאימון ממשיך.

**זמן חדש (הערכה):** בערך פי 7 פחות דוגמאות, ולכן אימון של 30 epochs לוקח דקות ספורות ב-H100. רוב הזמן הוא הכנה וקריאת כ-3,200 פריימים.

## סבב תיוג 5: 12 קטעים שנבחרו ביד, עם סימון פריימים חשודים
- הדף: https://claude.ai/artifact/MQwTJEcCXMYCSECxrzFsHt, artifact בשם "Ball check round 5". לבחור קטע, לאשר או ללחוץ על הכדור, ולסמן גובה (קרקע, אוויר או לא בטוח).
- `r5_segments.csv`: 12 הקטעים, 1,732 פריימים ב-10 פריימים לשנייה.
- `make_suspect_pages.py`: מסמן פריים כחשוד כשאחד מהבאים מתקיים: אין כדור, ה-tracker השלים מיקום בלי זיהוי, הייתה קפיצה של יותר מ-80 פיקסלים, יש מועמד מתחרה, הביטחון נמוך מ-0.3, או שהכדור מחוץ לקווים.
  - **כיול על 1,065 התיוגים הקיימים:** החשודים תופסים 237 מתוך 249 הטעויות (95%).
  - בפריימים שלא סומנו כחשודים רק 3% טעויות.
  - 38% מהחשודים הם טעות אמיתית.
- `make_r5_site.py`: בונה דף אחד עם בורר קטעים, וקובץ `seg_<n>.json` לכל קטע.
- **קליטת התשובות:** לייצא את האוסף `seq` ממסד הנתונים של הדף, ואז להריץ `python ballnet/import_seq_labels.py tools/ball_seq_r5/frames.json <answers.json>`. התשובות נכנסות כסבב 5 לקובץ `ball_seq_labels.csv`.

### התיוגים שנקלטו (5.12.2026): קטעים 1–2
- 279 פריימים נכנסו לסבב 5 בקובץ `ball_seq_labels.csv`: 208 אישורים (ok) ו-71 תיקונים (point).
- ה-tracker טעה ב-6% מהפריימים שבהם הכדור על הקרקע, וב-**40%** מהפריימים שבהם הכדור באוויר.
- שני הקטעים נשמרו בשם "2 סרטוני הבנת פיזיקת הכדור", בתיקייה [`ball_physics_videos/`](ball_physics_videos/README.md).

## אפיון מלא (5.12.2026)
- הדף: [`spec/index.html`](spec/index.html), גם כ-artifact בכתובת https://claude.ai/artifact/SrkijoZuEYAxemDK7yuMAf.
- מה יש בו:
  - איסוף המידע.
  - הצינור: מה נכנס ומה יוצא בכל שלב.
  - מודל נתונים עם קשרים 1:1, 1:N ו-N:M.
  - שלוש רמות של גרפים: גרף לכל פריים, גרף מרחב-זמן אחד לכל משחק, וגרף מסירות.
  - המודלים: CNN, RNN, LSTM, GNN, Transformer, XGBoost ו-PCA.
  - הפונקציה שנוצרת: הרכבה של CNN, מצלמה, פיזיקה, גרף, GNN ו-Transformer.
  - חיפוש וקטורי וטבלאות BI במבנה כוכב.
- **בדיקת smoke על CPU עברה:** `train.py --smoke --pseudo ''` רץ מקצה לקצה ב-2 דקות. סט האימון גדל ל-1,089 דוגמאות אחרי קליטת קטעים 1–2, וסט הבדיקה נשאר 205.

## פיזיקת הכדור על CPU (5.12.2026): `claude_runpod/physics/`
- `camera.py`: מצלמה מלאה (K, R, t) לכל פריים, מתוך ה-homography.
  - מרכז המצלמה יצא כמעט קבוע בכל הפריימים, בשני הקטעים: גובה 11.1 מטר, ובערך 26 מטר מעבר לקו האורך. זו בדיקת שפיות טובה, כי מצלמת Veo עומדת במקום.
- `ball_physics_fit.py`: מחלק את מסלול הכדור לחלקים בין נגיעות, בעזרת תכנות דינמי. לכל חלק מתאים אחד משני מודלים:
  - **גלגול:** הכדור על הדשא.
  - **מעוף:** כוח משיכה של 9.81 מטר לשנייה בריבוע.
  - **מגבלות פיזיקליות:** מהירות, האטה, גובה, ואין קפיצה במיקום בזמן נגיעה.
- `render_height.py`: וידאו שבו מצויר קו מהכדור עד הדשא שמתחתיו. אורך הקו הוא הגובה.

**תוצאות, מול סימוני הקרקע והאוויר שלך (אוויר = מרכז הכדור מעל 0.61 מטר):**

| קטע | התאמה | הערה |
|---|---|---|
| 1 | 120/147 (82%) | |
| 2 | 57/80 (71%) | שיא בגובה 6.9 מטר, ואחריו קפיצה מהדשא |

הפיזיקה טועה בעיקר בכדורים נמוכים (פחות ממטר), כי ב-10 פריימים לשנייה יש מעט נקודות בכל מעוף. הצעד הבא הוא לעבוד בכל 30 הפריימים לשנייה.

## Multi-video ball network: first GPU run (Runpod RTX 5090, 2026-12-06)

Kaggle's free GPU queue never started the job (stuck "queued" >1 h, also for a CPU-only copy), so the run went to
Runpod: 1x RTX 5090 community ($0.69/h), image runpod/pytorch cu128 torch 2.8; videos pulled straight from Drive
(game.mp4, ANLYS_SELECTED_ACTIONS_LONG.mp4) and git LFS (fotevolley); pod deleted right after the results were
copied (total about 1 h 05 min, $0.73).  Trained on all labels (human + reviewed); `python ballnet/train_multi.py
--labels claude_runpod/multi/ball_labels_all.csv --videos /workspace/v --epochs 30` (110 s per epoch).

Results in `claude_runpod/multi/runpod_run/` (best.pt, report.txt, log.csv, val_pred.csv, val_vis/, run.log).
Held-out validation (frames / recordings / rallies the network never trained on), threshold 0.10:

| video | hit rate | notes |
|---|---|---|
| hbs_match (hand labels) | 81.6 % (245) | old tracker 82.7 % on its own set; median error 2 px |
| anlys_actions | 43.9 % (777) | human 34 %, reviewed 48 % |
| fotevolley_final | 61.7 % (750) | reviewed 63 %, median error 3 px, 84 % within 60 px |

What the error images show:
* **Footvolley:** the "human" 0 % are 22 frames of one dead-ball moment (frames 4955-5018, ball held by a seated
  player, same hand position every frame); most other misses are 20-60 px off along the ball's path or a low score.
  The per-epoch numbers during training (15-19 %) used threshold 0.5 and so counted low-confidence hits as "no ball".
* **Anlys:** the portrait video is a landscape picture with black bars; at 544x960 the field is a thin strip and the
  ball is ~4 px.  Most misses point at **another real ball** (spare balls on the pitch) with high confidence.
  Next fix: crop the black bars before resizing (~3.5x more pixels on the ball) and use the 41-frame action context.
* `fotevolley_errors_ep28.jpg` / `fv_err.csv`: 12 random misses from 314 footvolley val frames (epoch-28 model).

### Anlys follow-up (CPU, same day)
* The original IMG_38xx.mp4 files (Drive, 17 files) are frame-identical to ANLYS_SELECTED_ACTIONS_LONG.mp4 (1080x1920,
  no rescale) -> no resolution gain from them; they are useful later for the video around the 41-frame actions.
  Correction: the ball in Anlys is ~35 px in the video (~18 px at network size), not "4 px" as first written.
* Anlys validation by recording: IMG_3814 98 %, IMG_3818 99 %, IMG_3819 96 %, IMG_3822 96 %,
  **VIDEO-2026-04-27-19-04-22 8 %** (the far, wide camera; whole recording held out).
* `candidates_physics.py` (top-5 peaks + Viterbi continuity per action) on 19-04-22: strongest peak 24.0 %,
  continuity path 18.8 %, ball among the 5 candidates only 45.6 % -> the network mostly does not *see* the ball
  there (ball at the feet, partly hidden, ~8-10 px at network size), so choosing among candidates cannot fix it yet.
  Next: native-resolution crops (no 960 downscale), 5 input frames, more data from that camera.

## v2 run (native resolution, 5 frames, crop 640x480) on Runpod L40 -- results LOST
Pod q04er4a6tctrpo (L40 community $0.69/h), 2026-12-06 10:00-13:44 UTC, cost $2.93 (incl. a first 25-min attempt
stopped because per-epoch validation took 11 min -> fixed: validation via DataLoader workers, --eval-every 5).
Epoch time 3 min, validation 3.5 min.  Scores logged (threshold 0.1, held-out):

| epoch | hbs_match | anlys_actions | fotevolley_final | mean |
|---|---|---|---|---|
| 5  | 80.8 | 31.0 | 53.6 | 55.1 |
| 10 | 74.7 | 40.4 | 60.1 | 58.4 |
| 15 | 76.7 | 52.5 | 59.3 | 62.9 |
| 20 | 79.6 | 44.1 | 59.2 | 61.0 |
(v1 final report, same threshold: 81.6 / 43.9 / 61.7, mean 62.4)

The pod's own safety stop (40 min after the end) fired before the results were copied; a stopped pod's container
disk is wiped, and /workspace was not a persistent volume, so best.pt and the final report are gone.
**Next runs:** /workspace on a persistent volume (mounts.persistent), the safety action is `stop` (volume kept),
and results are copied out right after each validation.
