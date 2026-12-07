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

## בדיקת זיהוי הכדור (`ball_review/`)
תיוג ידני של "הכדור נכון / לא נכון" על המסלול של ה-tracker, ב-65 הקטעים שבהם יש אדום באזור ה-Assist,
יחד עם tracker חדש שעוקב בתמונה ולא על הדשא (`track_px.py`). הנתונים, התוצאות ומה שעוד לא ידוע:
[`ball_review/README.md`](ball_review/README.md).
