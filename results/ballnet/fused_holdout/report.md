# Fused ball tracker (held-out labels only)

44111 analysed frames in play (10 fps), 954 hand-labelled anchor frames.

States: detected 23993, out 9104, predicted 5173, lost 3882, held 1077, label 882

Implausible steps (> 150 px in 0.1 s after camera compensation, no hand label involved): 10

| labels | method | ball frames hit | no-ball frames right |
|---|---|---|---|
| ball_review (never anchored) | fused tracker | 526/555 (95%) | 8/38 (21%) |
| ball_review (never anchored) | YOLO best box | 432/555 (78%) | 11/38 (29%) |
| ball_review (never anchored) | ball network run1 | 459/555 (83%) | 7/38 (18%) |
| validation blocks | fused tracker | 219/233 (94%) | 12/12 (100%) |
| validation blocks | YOLO best box | 177/233 (76%) | 12/12 (100%) |
| validation blocks | ball network run1 | 205/233 (88%) | 11/12 (92%) |

Ball frames by tracker state: detected/hit 670, detected/wrong 1, held/hit 2, lost/miss 3, out/miss 14, predicted/hit 73, predicted/wrong 25
