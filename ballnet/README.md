# ballnet: רשת שמוצאת את הכדור בסרטון

**קלט:** סרטון (`game.mp4`, 1920x1080). **פלט:** לכל פריים, מיקום הכדור בפיקסלים (`x`, `y`) וציון ביטחון (`score`).
ציון מתחת ל-0.5 פירושו "אין כדור משחק בפריים".

## הרשת (`model.py`)
U-Net קטנה בסגנון TrackNet. היא מקבלת שלושה פריימים (t-2, t, t+2) מוקטנים ל-960x544,
ומציירת מפת חום: לכל פיקסל, ההסתברות שמרכז הכדור נמצא שם. מיקום הכדור הוא שיא המפה.
שלושת הפריימים נותנים לרשת לראות תנועה, וכך להבדיל בין כדור המשחק לכדורים רזרביים שעומדים בצד.

## על מה אומנה (`data.py`, `train.py`)
- **תיוגי אדם:** `results/ball_models/ball_truth_labels.csv` (סבבי המשפך) ו-`ball_seq_labels.csv`
  (תיוג רצפים). כל תיוג נספר פי 3.
- **תוויות-פסאודו:** `results/ballnet/pseudo.csv`, פריימים שבהם ה-tracker בטוח.
- **חלוקה לפי זמן:** בלוקים של 10 דקות שבהם `(t // 600) % 5 == 4` נשמרים לבדיקה ולא נכנסים לאימון.
- **האימון רץ על GPU ב-Kaggle.** `results/ballnet/run1/` מכיל את המשקולות (`best.pt`), את הדוח
  (`report.txt`) ואת עקומות הלמידה.
- `--review` מוסיף לאימון גם את `ball_review/ball_review_labels.csv`, תיוגי "נכון / לא נכון"
  מהענף main. ריצת `run1` **לא** ראתה אותם, ולכן הם מבחן נקי.

## כל התיוגים במקום אחד (`labels.py`)
`load_labels()` מאחד את שלושת המקורות לרשימה אחת. לכל שורה יש סוג:
- `ball`: הכדור נמצא ב-(x, y).
- `none`: אין כדור משחק בפריים.
- `not_here`: ה-tracker סימן כאן והאדם אמר "לא נכון", כלומר הכדור **לא** ב-(x, y).

## הרצה
```bash
# מיקום הכדור לכל פריים בסרטון כולו (או קטע עם --start/--end), וסרטון בדיקה עם העיגולים
python ballnet/predict.py game.mp4 --weights results/ballnet/run1/best.pt --out pred.csv --video-out check.mp4

# השוואה לכל הפריימים שתויגו או אושרו ביד: results/ballnet/eval/report.md + pred.csv
python ballnet/evaluate.py game.mp4 --weights results/ballnet/run1/best.pt --out results/ballnet/eval

# אימון מחדש עם תיוגי ball_review (צריך GPU)
python ballnet/train.py --video game.mp4 --out run2 --review
```
"פגיעה" היא ניבוי בציון 0.5 ומעלה, במרחק של עד 18 פיקסלים מהתיוג בתמונה של 1920x1080.
