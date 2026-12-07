"""Builds ball_nn/colab_combine.ipynb.   Run:  python ball_nn/build_colab.py"""
import json
import os

CELLS = []
md = lambda s: CELLS.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
code = lambda s: CELLS.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                               "source": s.strip("\n")})

md("""
# כדור: YOLO A מול ballnet מול שילוב מול שילוב + מעקב (Colab)

**לפני ההרצה, פעם אחת:**
1. **Runtime → Change runtime type → T4 GPU**
2. **מפתח Kaggle** (בשביל להוריד את משקלות המודלים): ב-kaggle.com → Settings → API → *Create New Token*.
   ב-Colab: אייקון המפתח 🔑 בצד שמאל (Secrets) → להוסיף:
   - `KAGGLE_USERNAME` = `tomerzi331`
   - `KAGGLE_KEY` = המפתח מהקובץ `kaggle.json`
   ולסמן *Notebook access*.
   (אחרי ההרצה הראשונה המשקלות נשמרים ב-Drive ב-`ball_weights/`, ואז המפתח כבר לא נדרש.)

**מה נקרא מה-Drive:** `HBS anlsys/game.mp4`, `ball_forecast_pilot/ball_truth_labels.csv`, `ball_forecast_pilot/ball_seq_labels.csv`
""")

code("""
from google.colab import drive
drive.mount('/content/drive')
D = '/content/drive/MyDrive'
import os
for p in [f'{D}/HBS anlsys/game.mp4', f'{D}/ball_forecast_pilot/ball_truth_labels.csv', f'{D}/ball_forecast_pilot/ball_seq_labels.csv']:
    print('OK     ' if os.path.exists(p) else 'MISSING', p)
""")

md("## 1. משקלות המודלים (מ-Drive אם כבר שם, אחרת מ-Kaggle)")

code("""
import os, glob, shutil, subprocess
WDIR = f'{D}/ball_weights'
os.makedirs(WDIR, exist_ok=True)
NEED = {  # שם הקובץ ב-Drive : (מחברת Kaggle, הנתיב בתוך הפלט שלה)
    'ball_A_ours.pt':     ('tomerzi331/notebookb6d5f197cb', 'HBS-anlsys/models/ball_A_ours.pt'),
    'ballnet_best.pt':    ('tomerzi331/ballnet-train',      'run/best.pt'),
}
missing = [n for n in NEED if not os.path.exists(f'{WDIR}/{n}')]
if missing:
    from google.colab import userdata
    for k in ('KAGGLE_USERNAME', 'KAGGLE_KEY'):
        try:
            os.environ[k] = userdata.get(k)
        except Exception:
            raise SystemExit(f'חסר {k} ב-Secrets (אייקון המפתח בצד שמאל) - ראה הוראות למעלה')
    subprocess.run('pip install -q -U kaggle', shell=True, check=True)
    for n in missing:
        kernel, inner = NEED[n]
        tmp = f'/content/dl_{n}'
        subprocess.run(['kaggle', 'kernels', 'output', kernel, '-p', tmp, '--file-pattern', inner], check=True)
        src = glob.glob(f'{tmp}/**/{os.path.basename(inner)}', recursive=True)
        assert src, f'לא הורד {inner} מ-{kernel}'
        shutil.copy(src[0], f'{WDIR}/{n}')
        print('downloaded ->', f'{WDIR}/{n}')
for n in NEED:
    print(n, os.path.getsize(f'{WDIR}/{n}') // 1024, 'KB')
""")

md("## 2. הגדרות והרצה")

code("""
# ----- הגדרות (אפשר לשנות) -----
START = "40:00"          # 40:00-42:00: הכי הרבה תיוגים, וה-ballnet לא ראה את הבלוק הזה באימון
DUR = 120                # שניות. בדיקה מהירה: 10
VIDEO = f'{D}/HBS anlsys/game.mp4'
TRUTH = f'{D}/ball_forecast_pilot/ball_truth_labels.csv'
SEQ = f'{D}/ball_forecast_pilot/ball_seq_labels.csv'
YOLO_W = f'{WDIR}/ball_A_ours.pt'
BALLNET_W = f'{WDIR}/ballnet_best.pt'
SEARCH_ROOTS = []        # הכל מוגדר במפורש למעלה
OUT = '/content/combine'
SAVE_VIDEO = True

!wget -q -O /content/kaggle_combine.py https://raw.githubusercontent.com/tomerzi/HBS-anlsys/neural-network/ball_nn/kaggle_combine.py
%run -i /content/kaggle_combine.py
""")

md("## 3. צפייה בתוצאה ושמירה ל-Drive")

code("""
import shutil, time
from IPython.display import HTML
from base64 import b64encode
mp4 = f'{OUT}/overlay.mp4'
if os.path.exists(mp4) and os.path.getsize(mp4) < 80e6:
    display(HTML(f'<video width=960 controls src="data:video/mp4;base64,{b64encode(open(mp4, "rb").read()).decode()}"></video>'))
dst = f'{D}/ball_combine_results/{START.replace(":", "-")}_{time.strftime("%Y%m%d_%H%M")}'
shutil.copytree(OUT, dst)
print('saved to Drive:', dst)
""")

nb = {"cells": CELLS, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
out = os.path.join(os.path.dirname(__file__), "colab_combine.ipynb")
json.dump(nb, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("wrote", out)
