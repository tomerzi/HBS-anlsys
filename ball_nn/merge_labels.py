"""
Merge the two manual ball-label files into one table: frame -> (x, y).

Inputs (both exported from Drive: ball_forecast_pilot/):
  ball_truth_labels.csv  - single frames picked by event (pass / shot / cross / ...)
                           verdict: ok | point | cand | none | skip
  ball_seq_labels.csv    - short sequences (every 3rd frame) with ground/air height
                           verdict: ok | point | skip

Output CSV columns:
  frame, t, x, y, visible, quality, height, source, ref
    visible = 1  -> ball labeled at (x, y)
    visible = 0  -> labeler said there is no ball in the frame (verdict 'none')
    quality      -> 'ok' (precise box center) or 'point' (approximate click)
  'skip' and 'cand' rows are dropped (unknown / not confirmed).

Usage:
  python ball_nn/merge_labels.py --truth path/ball_truth_labels.csv \
      --seq path/ball_seq_labels.csv --out labels_merged.csv
"""
import argparse
import csv


def _f(v):
    v = (v or "").strip()
    return float(v) if v else None


def read_truth(path):
    out = []
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            r = {k.replace("\\_", "_").strip(): (v or "").strip() for k, v in r.items()}
            verdict = r["verdict"]
            if verdict in ("ok", "point") and _f(r["x"]) is not None:
                out.append(dict(frame=int(float(r["frame"])), t=_f(r["t"]), x=_f(r["x"]), y=_f(r["y"]),
                                visible=1, quality=verdict, height="", source="truth", ref=r["id"]))
            elif verdict == "none":
                out.append(dict(frame=int(float(r["frame"])), t=_f(r["t"]), x="", y="",
                                visible=0, quality="ok", height="", source="truth", ref=r["id"]))
    return out


def read_seq(path):
    out = []
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            r = {k.strip(): (v or "").strip() for k, v in r.items()}
            if r["verdict"] in ("ok", "point") and _f(r["x"]) is not None:
                out.append(dict(frame=int(float(r["frame"])), t=_f(r["t"]), x=_f(r["x"]), y=_f(r["y"]),
                                visible=1, quality=r["verdict"], height=r.get("height", ""),
                                source=f"seq{int(r['seq']):02d}", ref=r["id"]))
    return out


def merge(truth_rows, seq_rows):
    """Sequence labels win on duplicate frames (they were labeled later, with context)."""
    by_frame = {r["frame"]: r for r in truth_rows}
    by_frame.update({r["frame"]: r for r in seq_rows})
    return [by_frame[f] for f in sorted(by_frame)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--truth", required=True)
    ap.add_argument("--seq", required=True)
    ap.add_argument("--out", default="labels_merged.csv")
    a = ap.parse_args()

    rows = merge(read_truth(a.truth), read_seq(a.seq))
    cols = ["frame", "t", "x", "y", "visible", "quality", "height", "source", "ref"]
    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    vis = sum(r["visible"] for r in rows)
    print(f"{len(rows)} frames -> {a.out}  (ball visible: {vis}, no ball: {len(rows) - vis})")


if __name__ == "__main__":
    main()
