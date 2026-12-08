"""Match summary for Hapoel Be'er Sheva (red) from the data already in results/.

Combines the automatic stage-4 ball actions (all touches in the Assist Zones),
the approved red action list and the goal-view times into one Markdown summary.
No new detection is run.

    python match_summary.py            # writes results/review/match_summary.md
"""
import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent / "results"
HEB = {"shot": "בעיטה", "pass": "מסירה", "pass into box": "מסירה לרחבה", "cross": "הגבהה",
       "kick": "נגיעה/הרחקה", "kept": "שמירת כדור", "lost": "איבוד", "dribble into box": "כדרור לרחבה"}


def sec(t):
    h, m, s = str(t).split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def half_of(goal_view):
    """Second half starts at the first goal-view row marked half 2."""
    return goal_view.loc[goal_view.half == 2, "start_s"].min()


def table(df, cols):
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df[cols].itertuples(index=False)]
    return "\n".join(lines)


def numbers_section():
    """Players near goal at each approved action (from zone_numbers.py), if it was run."""
    p = ROOT / "review" / "red_actions_zone_numbers.csv"
    if not p.exists():
        return []
    z = pd.read_csv(p)
    z["פעולה"] = z.action.map(lambda x: HEB.get(x, x))
    z["אדומים/ירוקים ליד השער"] = z.red_area.astype(str) + " / " + z.green_area.astype(str)
    z["אדומים/ירוקים באזור הפעולה"] = z.red_zone.astype(str) + " / " + z.green_zone.astype(str)
    outnum = int((z.red_area < z.green_area).sum())
    return [
        "## כמה שחקנים היו ליד השער ברגע הפעולה (אוטומטי, הערכה)",
        "ליד השער = שני האזורים והרחבה ביניהם (עד 21.5 מ' מקו השער). השוער נספר עם הירוקים.",
        f"- בממוצע {z.red_area.mean():.1f} אדומים מול {z.green_area.mean():.1f} ירוקים;"
        f" ב-{outnum} מתוך {len(z)} פעולות האדומים היו בנחיתות מספרית.",
        "- שחקן שמוסתר או צמוד ליריב עלול לא להיספר או להיספר בקבוצה הלא נכונה.",
        "",
        table(z, ["n", "start", "פעולה", "zone", "אדומים/ירוקים ליד השער", "אדומים/ירוקים באזור הפעולה"]),
        "",
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "review" / "match_summary.md"))
    a = ap.parse_args()

    gv = pd.read_csv(ROOT / "full_match" / "goal_view_times.csv")
    h2 = half_of(gv)
    act = pd.read_csv(ROOT / "full_match" / "stage4_actions.csv")
    act["t"] = act.start.map(sec)
    act["half"] = (act.t >= h2).astype(int) + 1
    appr = pd.read_csv(ROOT / "review" / "red_assist_zone_actions_index.csv")
    appr["t"] = appr.start.map(sec)
    appr["half"] = (appr.t >= h2).astype(int) + 1
    cand = pd.read_csv(ROOT / "review" / "red_assist_zone_contested_candidates.csv")
    rej = pd.read_csv(ROOT / "review" / "rejected_plays.csv")

    # Red attacks B in the first half and A in the second; "attacking" already encodes that.
    ra = act[(act.team == "red") & act.attacking]
    ga = act[(act.team == "green") & act.attacking]
    rows = []
    for h in (1, 2):
        r, g = ra[ra.half == h], ga[ga.half == h]
        rows.append({"מחצית": h,
                     "נגיעות אדומות באזור (אוטומטי)": len(r),
                     "מהן נשמר הכדור": int((r.next_team == "red").sum()),
                     "פעולות מאושרות": int((appr.half == h).sum()),
                     "נגיעות ירוקות באזור שלנו": len(g),
                     "שניות שער בתמונה": round(gv[(gv.half == h) & (gv.reel == "YES")].seconds.sum())})
    per_half = pd.DataFrame(rows)

    by_type = (ra.action.value_counts().rename_axis("a").reset_index(name="אוטומטי")
               .merge(appr.action.value_counts().rename_axis("a").reset_index(name="מאושר"), how="left", on="a")
               .fillna(0))
    by_type["פעולה"] = by_type.a.map(lambda x: HEB.get(x, x))
    by_type["מאושר"] = by_type["מאושר"].astype(int)

    appr["side"] = appr.zone.str.split("-").str[1].map({"near": "קרוב", "far": "רחוק"})
    by_zone = appr.groupby(["side", "ball_height"]).size().unstack(fill_value=0).reset_index()
    by_zone.columns = ["אזור"] + [{"air": "באוויר", "ground": "קרקע"}.get(c, c) for c in by_zone.columns[1:]]

    appr["q"] = (appr.t // 900).astype(int)
    by_q = appr.groupby("q").size().reset_index(name="פעולות")
    by_q["רבע שעה"] = by_q.q.map(lambda q: f"{q * 15}-{q * 15 + 15}'")

    keep = ra[ra.action.isin(["pass into box", "cross", "shot"])].groupby("action").apply(lambda d: f"{(d.next_team == 'red').mean():.0%}", include_groups=False)
    keep = keep.rename_axis("a").reset_index(name="שמירת כדור")
    keep["פעולה"] = keep.a.map(lambda x: HEB.get(x, x))

    md = [
        "# סיכום משחק – הפועל באר שבע (אדום), Assist Zone",
        "",
        "מקורות: נגיעות אוטומטיות בכדור (stage4) לכל המשחק, 18 הפעולות שאושרו ידנית, זמני שער-בתמונה.",
        f"תחילת מחצית שנייה בווידאו: {int(h2 // 3600)}:{int(h2 % 3600 // 60):02d}:{int(h2 % 60):02d}.",
        "",
        "## לפי מחצית", table(per_half, list(per_half.columns)), "",
        "## סוגי פעולות של האדומים באזור", table(by_type, ["פעולה", "אוטומטי", "מאושר"]), "",
        "## אחרי מסירה לרחבה / הגבהה / בעיטה: הכדור נשאר אצל האדומים (אוטומטי)", table(keep, ["פעולה", "שמירת כדור"]), "",
        "## פעולות מאושרות לפי אזור וגובה כדור", table(by_zone, list(by_zone.columns)), "",
        "## פעולות מאושרות לפי רבע שעה (זמן וידאו)", table(by_q, ["רבע שעה", "פעולות"]), "",
        *numbers_section(),
        "## מצב הבדיקה",
        f"- {len(appr)} פעולות מאושרות, {len(cand)} מועמדות שנויות במחלוקת, {len(rej)} נפסלו.",
        "- הספירה האוטומטית כוללת נגיעות קטנות ושגיאות שיוך בדו-קרבים; המאושרות הן הנתון האמין.",
        "",
    ]
    Path(a.out).write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
