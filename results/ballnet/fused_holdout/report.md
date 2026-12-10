# Fused ball tracker (held-out labels only)

59219 analysed frames in play (10 fps), 954 hand-labelled anchor frames.

States: detected 34003, out 10165, predicted 7359, lost 5134, held 1676, label 882

Implausible steps (> 150 px in 0.1 s after camera compensation, no hand label involved): 5

| labels | method | ball frames hit | no-ball frames right |
|---|---|---|---|
| ball_review (never anchored) | fused tracker | 539/555 (97%) | 7/38 (18%) |
| ball_review (never anchored) | YOLO best box | 432/555 (78%) | 11/38 (29%) |
| ball_review (never anchored) | ball network run1 | 459/555 (83%) | 7/38 (18%) |
| validation blocks | fused tracker | 223/233 (96%) | 12/12 (100%) |
| validation blocks | YOLO best box | 177/233 (76%) | 12/12 (100%) |
| validation blocks | ball network run1 | 205/233 (88%) | 11/12 (92%) |

Ball frames by tracker state: detected/hit 691, detected/wrong 3, held/hit 2, lost/miss 2, out/miss 1, predicted/hit 69, predicted/wrong 20
